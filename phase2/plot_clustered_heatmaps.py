#!/usr/bin/env python3
"""Diagnostic 1, clustered (Choo, Dec 8): which patterns emerge across leads? Exploratory.

Values (as in diag1q): v = sign(s) x max(0, 2q - 1) per track, where q is the
quantile against the 518 null SNPs in that track. 0 = at or below a typical
ordinary variant; 0.9 = the null's 95th percentile; 1 = above every null SNP;
sign = direction of the risk allele (red opens, blue closes).

Figure 1  diag1c_clustered_tracks.png  (the Step 1 heatmap, clustered)
  rows: all 173 leads + 40 random null SNPs (same sample as diag1q, seed 2026);
  columns: the 198 DNase tracks. Rows and columns both clustered (Ward linkage,
  Euclidean distance on v; optimal leaf order). Left: normalised; right: raw
  score s in the same order. Side bars: lead status (brain-specific /
  brain-leaning / other lead / null SNP) and cluster (tree cut at the number of
  clusters with the best silhouette, 2-8). A tissue strip marks each track's tissue group.
  Clustering on the full profile groups variants mainly by overall size and
  direction; the second figure looks at tissue pattern instead.

Figure 2  diag1c_clustered_patterns.png  (tissue patterns)
  rows: leads unusually large in at least one tissue (category mean quantile
  above the null's 95th percentile), plus every brain-leaning lead; columns:
  the 17 tissue categories with >= 3 tracks. Clustered on the SHAPE of each
  lead's profile (which tissues), ignoring overall size and direction:
  correlation distance on the category means of |v|, average linkage, both
  rows and columns. Colour shows the signed category mean of v, so direction
  stays visible. Side bars: status, overall size, number of tissues above the null.

Usage (from the repo root)
  python3 phase2/plot_clustered_heatmaps.py
  Options: --norm-dir results/profiles/matched_quantile_shared_global --n-null 40 --seed 2026
           --outdir results/figures/diagnostics
Figure 3  diag1c_clustered_selected_tracks.png  (the Figure 2 leads, every track)
  the same leads as Figure 2 across all 198 tracks, clustered as in Figure 1
  (Ward on v, rows and columns); normalised and raw panels; side bars: status,
  the Figure 2 tissue pattern, and the cluster here; every lead labelled.

Outputs: diag1c_clustered_tracks.png, diag1c_clustered_patterns.png, diag1c_clustered_selected_tracks.png,
         diag1c_clusters.tsv, diag1c.log.txt
Requires: numpy, scipy, scikit-learn, matplotlib; diag_quantile_common.py and tissue_profiles.py in the same folder.
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage, optimal_leaf_ordering
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_quantile_common as dq  # noqa: E402

INK, MUTED = "#191919", "#666666"
GROUP_COL = {"brain (CNS)": "#257de0", "other neural": "#8fb9ea", "immune / blood": "#d6336c",
             "other body": "#7a7a7a", "stem-cell lines / eye anterior": "#d9d9d9"}
STATUS_COL = {"brain-specific": "#0b3d91", "brain-leaning": "#5aa0ef", "other lead": "#e6e6e6", "null SNP": "#f4a259"}


def tissue_group(c):
    if c == "CNS":
        return "brain (CNS)"
    if c in dq.tp.NEURAL_CATS:
        return "other neural"
    if c == "immune_blood":
        return "immune / blood"
    if c in dq.tp.NOT_BODY:
        return "stem-cell lines / eye anterior"
    return "other body"


def ordered_tree(X, method, metric):
    d = pdist(X, metric=metric)
    Z = linkage(d, method=method) if method != "ward" else linkage(X, "ward")
    return optimal_leaf_ordering(Z, d if method != "ward" else pdist(X))


def best_k(X, Z, lo=2, hi=8):
    from sklearn.metrics import silhouette_score
    scores = {k: silhouette_score(X, fcluster(Z, k, "maxclust")) for k in range(lo, hi + 1)}
    k = max(scores, key=scores.get)
    return k, scores


def main():
    ap = argparse.ArgumentParser(description="Hierarchically clustered heatmaps of normalised scores.")
    ap.add_argument("--norm-dir", default="results/profiles/matched_quantile_shared_global")
    ap.add_argument("--n-null", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--outdir", default="results/figures/diagnostics")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    D = dq.load(args.norm_dir)
    M = dq.measures(D)
    a = M["after"]
    keys, lead, tcat, cats, summ = D["keys"], D["lead"], D["tcat"], D["cats"], D["summ"]
    V = D["SIGN"] * np.maximum(0, 2 * D["Q"] - 1)
    gene = [summ[k].get("nearest_gene", "") for k in keys]
    li, ni = np.where(lead)[0], np.where(~lead)[0]

    def status(i):
        if not lead[i]:
            return "null SNP"
        return "brain-specific" if a["specific"][i] else ("brain-leaning" if a["leaning"][i] else "other lead")

    def label(i):
        g = gene[i]
        return f"{keys[i][1]} {g[:12]}" if g and not g.startswith("ENSG") else keys[i][1]

    lines = [f"plot_clustered_heatmaps.py  {datetime.now().isoformat(timespec='seconds')}  (exploratory)",
             f"Run: {args.norm_dir}"]

    # ---------------- Figure 1: track level, leads + null sample
    nsamp = np.sort(rng.choice(ni, min(args.n_null, len(ni)), replace=False))   # same draw as diag1q
    rows = np.concatenate([li, nsamp])
    X = V[rows]
    Zr = ordered_tree(X, "ward", "euclidean")
    Zc = ordered_tree(X.T, "ward", "euclidean")
    k1, sil1 = best_k(X, Zr)
    cl = fcluster(Zr, k1, "maxclust")
    ro = dendrogram(Zr, no_plot=True)["leaves"]
    co = dendrogram(Zc, no_plot=True)["leaves"]
    # renumber clusters top to bottom
    first = {}
    for pos, r in enumerate(ro):
        first.setdefault(cl[r], len(first) + 1)
    cl = np.array([first[c] for c in cl])

    lines += ["", "Figure 1: 173 leads + %d null SNPs x 198 tracks, Ward clustering on v" % len(nsamp),
              "   silhouette by number of clusters: " + ", ".join(f"{k} {s:.2f}" for k, s in sil1.items()),
              f"   -> {k1} clusters (best silhouette; weak structure if < 0.25)"]
    tg = fcluster(Zc, 2, "maxclust")
    for g in (1, 2):
        js = np.where(tg == g)[0]
        cnt = {}
        for j in js:
            cnt[tcat[j]] = cnt.get(tcat[j], 0) + 1
        lines.append(f"   track group {g} (top split of the track tree, {len(js)} tracks): " +
                     ", ".join(f"{c} {n}/{int((tcat == c).sum())}" for c, n in sorted(cnt.items(), key=lambda x: -x[1])))
    pc_all = list(cats)
    trows = []
    for c in range(1, k1 + 1):
        m = rows[cl == c]
        nl, nn = int(lead[m].sum()), int((~lead[m]).sum())
        A = np.array([np.abs(V[m][:, tcat == t]).mean() for t in pc_all])
        top = [pc_all[j] for j in np.argsort(-A)[:3]]
        st = [status(i) for i in m]
        lines.append(f"   cluster {c}: {nl} leads + {nn} null SNPs ({100 * nn / len(m):.0f}% null; "
                     f"{100 * len(nsamp) / len(rows):.0f}% overall); mean |v| {np.abs(V[m]).mean():.2f}, "
                     f"mean signed v {V[m].mean():+.2f}; largest in {', '.join(top)}; "
                     f"brain-specific {st.count('brain-specific')}, brain-leaning {st.count('brain-leaning')}")
    for pos, r in enumerate(ro):
        i = rows[r]
        trows.append({"figure": "tracks", "order": pos + 1, "rsid": keys[i][1], "set": keys[i][0],
                      "nearest_gene": gene[i], "status": status(i), "cluster": int(cl[r]),
                      "mean_abs_v": float(np.abs(V[i]).mean()), "mean_signed_v": float(V[i].mean())})

    # ---------------- Figure 2: tissue patterns among leads with something unusual
    pc = [c for c in cats if (tcat == c).sum() >= 3]
    Cq = dq.cat_means(D["Q"], tcat, pc)
    thr = np.percentile(Cq[~lead], 95, axis=0)
    n_above = (Cq > thr).sum(1)
    sel = np.array([i for i in li if n_above[i] >= 1 or a["leaning"][i]])
    Cabs = np.column_stack([np.abs(V[sel][:, tcat == c]).mean(1) for c in pc])
    Csig = np.column_stack([V[sel][:, tcat == c].mean(1) for c in pc])
    Zr2 = ordered_tree(Cabs, "average", "correlation")
    Zc2 = ordered_tree(Cabs.T, "average", "correlation")
    Xc = Cabs - Cabs.mean(1, keepdims=True)                 # centred, unit length: Euclidean ~ correlation distance
    k2, sil2 = best_k(Xc / np.linalg.norm(Xc, axis=1, keepdims=True), Zr2)
    cl2 = fcluster(Zr2, k2, "maxclust")
    ro2 = dendrogram(Zr2, no_plot=True)["leaves"]
    co2 = dendrogram(Zc2, no_plot=True)["leaves"]
    first = {}
    for r in ro2:
        first.setdefault(cl2[r], len(first) + 1)
    cl2 = np.array([first[c] for c in cl2])
    lines += ["", f"Figure 2: {len(sel)} leads (unusually large in >= 1 tissue: {int((n_above[li] >= 1).sum())}; "
              f"plus brain-leaning leads not already included) x {len(pc)} tissues; shape clustering "
              "(correlation distance on category |v|, average linkage)",
              "   silhouette by number of clusters: " + ", ".join(f"{k} {s:.2f}" for k, s in sil2.items()),
              f"   -> {k2} clusters",
              "   column order (from the tissue tree; see the figure for which tissues join first): " +
              ", ".join(pc[j] for j in co2)]
    for c in range(1, k2 + 1):
        m = np.where(cl2 == c)[0]
        prof = Cabs[m].mean(0)
        rel = prof / prof.mean()
        top = [f"{pc[j]} {rel[j]:.1f}x" for j in np.argsort(-rel)[:3]]
        names = ", ".join(label(sel[j]) + ("*" if a["specific"][sel[j]] else ("+" if a["leaning"][sel[j]] else ""))
                          for j in m)
        lines.append(f"   pattern {c} ({len(m)} leads): highest relative to own average: {'; '.join(top)}")
        lines.append(f"      {names}")
    lines.append("   (* brain-specific, + brain-leaning)")
    for pos, r in enumerate(ro2):
        i = sel[r]
        trows.append({"figure": "patterns", "order": pos + 1, "rsid": keys[i][1], "set": keys[i][0],
                      "nearest_gene": gene[i], "status": status(i), "cluster": int(cl2[r]),
                      "mean_abs_v": float(np.abs(V[i]).mean()), "mean_signed_v": float(V[i].mean())})
    with open(out / "diag1c_clusters.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(trows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in trows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    # ---------------- drawing
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})

    def strip(ax, colors, vertical=True):
        arr = np.array([matplotlib.colors.to_rgb(c) for c in colors])
        ax.imshow(arr[:, None, :] if vertical else arr[None, :, :], aspect="auto", interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_visible(False)

    def bands(ax, labels_in_order, horizontal=True):
        for j in range(1, len(labels_in_order)):
            if labels_in_order[j] != labels_in_order[j - 1]:
                (ax.axhline if horizontal else ax.axvline)(j - 0.5, color=INK, lw=1.0)

    # Figure 1
    Xo = V[rows][ro][:, co]
    So = D["S"][rows][ro][:, co]
    slim = float(np.percentile(np.abs(D["S"][rows]), 99))
    fig = plt.figure(figsize=(18, 13))
    gs = fig.add_gridspec(3, 7, width_ratios=[1.2, 0.18, 0.18, 6, 0.25, 6, 1.6], height_ratios=[1.0, 0.18, 9],
                          wspace=0.03, hspace=0.02, left=0.03, right=0.99, top=0.9, bottom=0.1)
    axd = fig.add_subplot(gs[2, 0])
    dendrogram(Zr, ax=axd, orientation="left", no_labels=True, color_threshold=0, above_threshold_color=MUTED)
    axd.invert_yaxis()
    axd.axis("off")
    for col_i, (gsx, Mx, lim, title, cbl) in enumerate((
            (3, Xo, 1.0, "NORMALISED (quantile), clustered",
             "sign(s) x max(0, 2q - 1): 0 = typical or below; 0.9 = null 95th pct; 1 = above every null SNP"),
            (5, So, slim, "RAW score s, same row and column order",
             f"s, log2 fold change (red = risk allele opens; clipped at +-{slim:.2g})"))):
        axt = fig.add_subplot(gs[0, gsx])
        dendrogram(Zc, ax=axt, no_labels=True, color_threshold=0, above_threshold_color=MUTED)
        axt.axis("off")
        axt.set_title(title, loc="left", fontsize=10)
        axs = fig.add_subplot(gs[1, gsx])
        strip(axs, [GROUP_COL[tissue_group(tcat[j])] for j in co], vertical=False)
        ax = fig.add_subplot(gs[2, gsx])
        im = ax.imshow(Mx, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), interpolation="nearest")
        bands(ax, list(cl[ro]))
        ax.set_xticks([])
        ax.set_yticks([])
        cax = fig.add_axes([0.08 + 0.43 * col_i + 0.03, 0.055, 0.3, 0.012])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_label(cbl, fontsize=7)
    strip(fig.add_subplot(gs[2, 1]), [STATUS_COL[status(rows[r])] for r in ro])
    cl_cols = ["#4c4c4c", "#bdbdbd"]
    axc = fig.add_subplot(gs[2, 2])
    strip(axc, [cl_cols[(c - 1) % 2] for c in cl[ro]])
    axl = fig.add_subplot(gs[2, 6])
    axl.set_ylim(len(ro) - 0.5, -0.5)
    axl.axis("off")
    last, shift = -10, 0
    for pos, r in enumerate(ro):
        if status(rows[r]) in ("brain-specific", "brain-leaning"):
            shift = (1 - shift) if pos - last < 3 else 0        # stagger labels of neighbouring rows
            axl.text(0.02 + 0.45 * shift, pos, label(rows[r]), fontsize=6, va="center",
                     fontweight="bold" if status(rows[r]) == "brain-specific" else "normal")
            last = pos
    i0 = 0
    for c in range(1, k1 + 1):
        n_ = int((cl[ro] == c).sum())
        axl.text(0.98, i0 + n_ / 2, f"cluster {c}\n(n = {n_})", fontsize=7, va="center", ha="right", color=MUTED)
        i0 += n_
    fig.legend(handles=[Patch(color=c, label=k) for k, c in STATUS_COL.items()] +
               [Patch(color=c, label=k) for k, c in GROUP_COL.items()],
               loc="upper left", bbox_to_anchor=(0.01, 0.985), ncol=9, frameon=False, fontsize=7.5,
               title="row bar: status   |   column strip: tissue group", title_fontsize=7.5)
    fig.suptitle("Step 1 heatmap, hierarchically clustered (exploratory): 173 leads + 40 null SNPs x 198 DNase "
                 f"tracks; second bar and lines = {k1} clusters", x=0.5, y=0.995, fontsize=11)
    fig.savefig(out / "diag1c_clustered_tracks.png", dpi=160)
    plt.close(fig)

    # Figure 2
    Co = Csig[ro2][:, co2]
    h = max(7, 0.17 * len(sel) + 3)
    fig = plt.figure(figsize=(13.5, h))
    gs = fig.add_gridspec(2, 6, width_ratios=[1.4, 0.22, 0.6, 0.6, 6, 2.4], height_ratios=[1.1, 0.0001 + 0.17 * len(sel)],
                          wspace=0.04, hspace=0.02, left=0.02, right=0.99, top=0.86, bottom=0.17)
    axd = fig.add_subplot(gs[1, 0])
    dendrogram(Zr2, ax=axd, orientation="left", no_labels=True, color_threshold=0, above_threshold_color=MUTED)
    axd.invert_yaxis()
    axd.axis("off")
    axt = fig.add_subplot(gs[0, 4])
    dendrogram(Zc2, ax=axt, no_labels=True, color_threshold=0, above_threshold_color=MUTED)
    axt.axis("off")
    strip(fig.add_subplot(gs[1, 1]), [STATUS_COL[status(sel[r])] for r in ro2])
    for gsx, vals, cmap, title in ((2, np.abs(V[sel]).mean(1)[ro2], "Greys", "overall\nsize"),
                                   (3, n_above[sel][ro2], "Purples", "tissues\n> null")):
        ax_ = fig.add_subplot(gs[1, gsx])
        ax_.imshow(vals[:, None], aspect="auto", cmap=cmap, interpolation="nearest")
        for pos, v_ in enumerate(vals):
            ax_.text(0, pos, f"{v_:.2f}" if gsx == 2 else str(int(v_)), ha="center", va="center", fontsize=5.5,
                     color="white" if v_ > (vals.max() * 0.6) else INK)
        ax_.set_xticks([])
        ax_.set_yticks([])
        ax_.set_title(title, fontsize=7)
    ax = fig.add_subplot(gs[1, 4])
    lim = float(np.percentile(np.abs(Csig), 99))
    im = ax.imshow(Co, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), interpolation="nearest")
    bands(ax, list(cl2[ro2]))
    ax.set_xticks(range(len(co2)), [pc[j].replace("_", " ") for j in co2], rotation=55, ha="right", fontsize=7.5)
    for t_ in ax.get_xticklabels():
        if t_.get_text() == "CNS":
            t_.set_color(GROUP_COL["brain (CNS)"])
            t_.set_fontweight("bold")
    ax.set_yticks([])
    axl = fig.add_subplot(gs[1, 5])
    axl.set_ylim(len(ro2) - 0.5, -0.5)
    axl.axis("off")
    for pos, r in enumerate(ro2):
        st = status(sel[r])
        axl.text(0.02, pos, label(sel[r]), fontsize=6.5, va="center",
                 fontweight="bold" if st == "brain-specific" else "normal",
                 color=INK if st != "other lead" else MUTED)
    i0 = 0
    for c in range(1, k2 + 1):
        n_ = int((cl2[ro2] == c).sum())
        axl.text(0.98, i0 + n_ / 2, f"pattern {c}", fontsize=7, va="center", ha="right", color=MUTED)
        i0 += n_
    cax = fig.add_axes([0.35, 0.04, 0.35, 0.015])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("tissue average of sign(s) x max(0, 2q - 1)  (red = risk allele opens, blue = closes)", fontsize=7)
    fig.legend(handles=[Patch(color=c, label=k) for k, c in STATUS_COL.items() if k != "null SNP"],
               loc="upper left", bbox_to_anchor=(0.01, 0.95), ncol=1, frameon=False, fontsize=7.5)
    fig.suptitle(f"Tissue patterns among the {len(sel)} leads with an unusually large effect in at least one tissue "
                 "(plus all brain-leaning leads)\nclustered by WHICH tissues (shape), not by overall size or "
                 f"direction; lines = {k2} patterns (exploratory)", x=0.5, y=0.985, fontsize=10.5)
    fig.savefig(out / "diag1c_clustered_patterns.png", dpi=170)
    plt.close(fig)

    # Figure 3: the same leads as Figure 2, every track, clustered like Figure 1 (Ward on v)
    X3 = V[sel]
    Zr3 = ordered_tree(X3, "ward", "euclidean")
    Zc3 = ordered_tree(X3.T, "ward", "euclidean")
    k3, sil3 = best_k(X3, Zr3)
    cl3 = fcluster(Zr3, k3, "maxclust")
    ro3 = dendrogram(Zr3, no_plot=True)["leaves"]
    co3 = dendrogram(Zc3, no_plot=True)["leaves"]
    first = {}
    for r in ro3:
        first.setdefault(cl3[r], len(first) + 1)
    cl3 = np.array([first[c] for c in cl3])
    lines += ["", f"Figure 3: the same {len(sel)} leads x 198 tracks, Ward clustering on v (as Figure 1)",
              "   silhouette by number of clusters: " + ", ".join(f"{k} {s:.2f}" for k, s in sil3.items()),
              f"   -> {k3} clusters"]
    for c in range(1, k3 + 1):
        m = np.where(cl3 == c)[0]
        A = np.array([np.abs(X3[m][:, tcat == t]).mean() for t in pc_all])
        lines.append(f"   cluster {c} ({len(m)} leads): mean |v| {np.abs(X3[m]).mean():.2f}, mean signed v "
                     f"{X3[m].mean():+.2f}; largest in {', '.join(pc_all[j] for j in np.argsort(-A)[:3])}; "
                     f"tissue patterns (Figure 2) {', '.join(f'{p}: {int((cl2[m] == p).sum())}' for p in range(1, k2 + 1))}")
        lines.append("      " + ", ".join(label(sel[j]) + ("*" if a["specific"][sel[j]] else ("+" if a["leaning"][sel[j]] else ""))
                                       for j in m))
    with open(out / "diag1c_clusters.tsv", "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(trows[0]), delimiter="\t", lineterminator="\n")
        for pos, r in enumerate(ro3):
            i = sel[r]
            w.writerow({"figure": "tracks_selected", "order": pos + 1, "rsid": keys[i][1], "set": keys[i][0],
                        "nearest_gene": gene[i], "status": status(i), "cluster": int(cl3[r]),
                        "mean_abs_v": f"{np.abs(V[i]).mean():.4f}", "mean_signed_v": f"{V[i].mean():.4f}"})

    PAT_COL = ["#6a3d9a", "#ff7f00", "#33a02c", "#b15928", "#a6cee3", "#fb9a99", "#cab2d6", "#ffff99"]
    Xo = X3[ro3][:, co3]
    So = D["S"][sel][ro3][:, co3]
    slim = float(np.percentile(np.abs(D["S"][sel]), 99))
    fig = plt.figure(figsize=(18, max(9, 0.2 * len(sel) + 4)))
    gs = fig.add_gridspec(3, 8, width_ratios=[1.2, 0.18, 0.18, 0.18, 6, 0.25, 6, 1.9], height_ratios=[1.0, 0.18, 9],
                          wspace=0.03, hspace=0.02, left=0.03, right=0.99, top=0.88, bottom=0.12)
    axd = fig.add_subplot(gs[2, 0])
    dendrogram(Zr3, ax=axd, orientation="left", no_labels=True, color_threshold=0, above_threshold_color=MUTED)
    axd.invert_yaxis()
    axd.axis("off")
    for col_i, (gsx, Mx, lim, title, cbl) in enumerate((
            (4, Xo, 1.0, "NORMALISED (quantile), clustered",
             "sign(s) x max(0, 2q - 1): 0 = typical or below; 0.9 = null 95th pct; 1 = above every null SNP"),
            (6, So, slim, "RAW score s, same row and column order",
             f"s, log2 fold change (red = risk allele opens; clipped at +-{slim:.2g})"))):
        axt = fig.add_subplot(gs[0, gsx])
        dendrogram(Zc3, ax=axt, no_labels=True, color_threshold=0, above_threshold_color=MUTED)
        axt.axis("off")
        axt.set_title(title, loc="left", fontsize=10)
        strip(fig.add_subplot(gs[1, gsx]), [GROUP_COL[tissue_group(tcat[j])] for j in co3], vertical=False)
        ax = fig.add_subplot(gs[2, gsx])
        im = ax.imshow(Mx, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), interpolation="nearest")
        bands(ax, list(cl3[ro3]))
        ax.set_xticks([])
        ax.set_yticks([])
        cax = fig.add_axes([0.1 + 0.43 * col_i + 0.03, 0.06, 0.3, 0.014])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_label(cbl, fontsize=7)
    strip(fig.add_subplot(gs[2, 1]), [STATUS_COL[status(sel[r])] for r in ro3])
    strip(fig.add_subplot(gs[2, 2]), [PAT_COL[(cl2[r] - 1) % len(PAT_COL)] for r in ro3])
    strip(fig.add_subplot(gs[2, 3]), [cl_cols[(c - 1) % 2] for c in cl3[ro3]])
    axl = fig.add_subplot(gs[2, 7])
    axl.set_ylim(len(ro3) - 0.5, -0.5)
    axl.axis("off")
    for pos, r in enumerate(ro3):
        st = status(sel[r])
        axl.text(0.02, pos, label(sel[r]), fontsize=6.5, va="center",
                 fontweight="bold" if st == "brain-specific" else "normal", color=INK if st != "other lead" else MUTED)
    fig.legend(handles=[Patch(color=c, label=k) for k, c in STATUS_COL.items() if k != "null SNP"] +
               [Patch(color=PAT_COL[p - 1], label=f"tissue pattern {p} (Figure 2)") for p in range(1, k2 + 1)] +
               [Patch(color=c, label=k) for k, c in GROUP_COL.items()],
               loc="upper left", bbox_to_anchor=(0.01, 0.985), ncol=5, frameon=False, fontsize=7.5,
               title="row bars: status | tissue pattern | cluster      column strip: tissue group", title_fontsize=7.5)
    fig.suptitle(f"The {len(sel)} leads from the tissue-pattern figure, every track, hierarchically clustered "
                 f"(as the full heatmap); lines = {k3} clusters (exploratory)", x=0.5, y=0.995, fontsize=11)
    fig.savefig(out / "diag1c_clustered_selected_tracks.png", dpi=160)
    plt.close(fig)

    lines += ["", f"Written to {out}/: diag1c_clustered_tracks.png, diag1c_clustered_patterns.png, "
              "diag1c_clustered_selected_tracks.png, diag1c_clusters.tsv"]
    (out / "diag1c.log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
