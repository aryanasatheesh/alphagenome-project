#!/usr/bin/env python3
"""Breadth vs size, coloured by top tissue (Dec 8, 2026; exploratory).

Separates two properties of each variant's normalised profile:
  how BROAD it is, and WHICH tissue carries it.
Per variant, from the 17 tissue categories with >= 3 tracks:
  u_t   = how unusual the variant is in tissue t: its mean quantile over that tissue's
          tracks, ranked against the null SNPs' means for the same tissue (null
          leave-one-out), then max(0, 2p - 1): 0 = typical or below; 0.9 = the
          null's 95th percentile; 1 = above every null SNP. Ranking at the tissue
          level puts tissues with 3 tracks and 16 tracks on the same scale (raw
          tissue means of few tracks vary more, so they would win "top tissue"
          more often). Direction ignored.
  peak  = max over tissues of u_t: how unusual the variant is in its most-affected
          tissue (x axis). peak > 0.9 = at least one tissue above the null's 95th percentile.
  tau   = tissue-specificity index (Yanai et al. 2005), as used for gene
          expression atlases: sum_t (1 - u_t / peak) / (17 - 1).
          0 = the same in every tissue; 1 = only one tissue (y axis).
          tau = 17/16 x (1 - mean/peak), so it measures spread around the peak and is
          not tied to the peak itself. (Plotting tau against the MEAN instead would be:
          the mean is bounded by the peak, so every point would sit near a falling line.)
  top tissue = the category with the largest u_t, grouped (colour)
Null SNPs are drawn in grey for comparison. Small effects give noisy tau (one
barely-non-zero tissue looks "specific"), exactly as for lowly expressed genes;
the null cloud shows how much of that is noise. Variants with u_t = 0 everywhere
have no tau and are left out (counted in the log).

Usage (from the repo root)
  python3 phase2/plot_specificity_scatter.py
  Options: --norm-dir results/profiles/matched_quantile_shared_global --outdir results/figures/diagnostics
Outputs: diag1s_specificity_scatter.png, diag1s_specificity.tsv, diag1s.log.txt
Requires: numpy, matplotlib; diag_quantile_common.py and tissue_profiles.py in the same folder.
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_quantile_common as dq  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
GROUPS = [("brain (CNS)", "#257de0"), ("other neural", "#8fb9ea"), ("immune / blood", "#d6336c"),
          ("liver / digestive", "#f4a259"), ("other body", "#555555"), ("stem-cell lines", "#9b59b6")]


def group_of(c):
    if c == "CNS":
        return "brain (CNS)"
    if c in dq.tp.NEURAL_CATS:
        return "other neural"
    if c == "immune_blood":
        return "immune / blood"
    if c in ("liver", "digestive"):
        return "liver / digestive"
    if c == "stem_cell_derived_other":
        return "stem-cell lines"
    return "other body"


def main():
    ap = argparse.ArgumentParser(description="Breadth (tau) vs size, coloured by top tissue.")
    ap.add_argument("--norm-dir", default="results/profiles/matched_quantile_shared_global")
    ap.add_argument("--n-perm", type=int, default=10000)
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
    pc = [c for c in cats if (tcat == c).sum() >= 3]
    # each tissue's average is judged against the null SNPs' averages for that same tissue (null leave-one-out),
    # so tissues with 3 tracks and with 16 tracks are on the same scale
    Craw = dq.cat_means(D["Q"], tcat, pc)
    P = np.column_stack([dq.null_pct(Craw[:, j], lead) / 100 for j in range(len(pc))])
    U = np.maximum(0, 2 * P - 1)
    size = U.mean(1)
    mx = U.max(1)
    ok = mx > 0
    tau = np.full(len(keys), np.nan)
    tau[ok] = (1 - U[ok] / mx[ok, None]).sum(1) / (len(pc) - 1)
    top = np.array([group_of(pc[j]) for j in U.argmax(1)])
    gene = [summ[k].get("nearest_gene", "") for k in keys]

    def status(i):
        if not lead[i]:
            return "null"
        return "brain-specific" if a["specific"][i] else ("brain-leaning" if a["leaning"][i] else "other lead")

    lines = [f"plot_specificity_scatter.py  {datetime.now().isoformat(timespec='seconds')}  (exploratory)",
             f"Run: {args.norm_dir}; {len(pc)} tissues; tau = Yanai index on tissue-level null percentiles",
             f"Left out (no effect above a typical variant in any tissue): leads {int((~ok & lead).sum())}, "
             f"null {int((~ok & ~lead).sum())}"]
    peak = mx
    big = ok & (peak > 0.9)
    lines.append(f"Comparisons use variants with peak > 0.9 (above the null's 95th percentile in >= 1 tissue), where "
                 f"tau is not noise: leads {int((big & lead).sum())}, null {int((big & ~lead).sum())}")

    # tau, leads vs null (median difference, permutation)
    x, isl = tau[big], lead[big]
    obs = np.median(x[isl]) - np.median(x[~isl])
    perm = np.array([(lambda m: np.median(x[m]) - np.median(x[~m]))(rng.permutation(isl)) for _ in range(args.n_perm)])
    p = (np.sum(np.abs(perm) >= abs(obs)) + 1) / (args.n_perm + 1)
    lines.append(f"Median tau: leads {np.median(x[isl]):.2f}, null {np.median(x[~isl]):.2f} "
                 f"(difference {obs:+.2f}, two-sided permutation p {p:.3f})")
    # which tissue tops the selective ones
    sel_thr = float(np.percentile(tau[big & ~lead], 50))
    lines.append(f"Selective = tau above the null's median ({sel_thr:.2f}) among those variants. "
                 "Share by top tissue group, leads vs null:")
    for g, _ in GROUPS:
        sl = big & lead & (tau > sel_thr)
        sn = big & ~lead & (tau > sel_thr)
        lines.append(f"   {g:<18} leads {int((top[sl] == g).sum()):>2}/{int(sl.sum())} "
                     f"({100 * np.mean(top[sl] == g):4.0f}%)   null {int((top[sn] == g).sum()):>3}/{int(sn.sum())} "
                     f"({100 * np.mean(top[sn] == g):4.0f}%)")
    lines.append("All leads by top tissue group (any size), leads vs null share:")
    for g, _ in GROUPS:
        lines.append(f"   {g:<18} leads {100 * np.mean(top[lead & ok] == g):4.0f}%   null {100 * np.mean(top[~lead & ok] == g):4.0f}%")

    with open(out / "diag1s_specificity.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["rsid", "set", "nearest_gene", "status", "mean_size", "peak", "tau", "top_tissue", "top_group"])
        for i in np.argsort(-peak):
            w.writerow([keys[i][1], keys[i][0], gene[i], status(i), f"{size[i]:.4f}", f"{peak[i]:.4f}",
                        "" if np.isnan(tau[i]) else f"{tau[i]:.4f}", pc[int(U[i].argmax())] if ok[i] else "", top[i] if ok[i] else ""])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6})
    fig = plt.figure(figsize=(12.5, 8.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[5, 1.1], wspace=0.04, left=0.07, right=0.98, top=0.86, bottom=0.09)
    ax = fig.add_subplot(gs[0])
    axm = fig.add_subplot(gs[1], sharey=ax)
    n_ = ok & ~lead
    ax.scatter(peak[n_], tau[n_], s=10, color="#c9c9c9", lw=0, zorder=1)
    for g, c in GROUPS:
        m = ok & lead & (top == g)
        ax.scatter(peak[m], tau[m], s=30, color=c, edgecolor="white", lw=0.5, zorder=3)
    ring = ok & lead & (a["leaning"])
    ax.scatter(peak[ring], tau[ring], s=95, facecolor="none", edgecolor=INK, lw=0.8, zorder=4)
    ax.axvline(0.9, color=MUTED, ls=":", lw=0.9)
    ax.text(0.9, 1.03, "above the null's 95th\nin >= 1 tissue  ", fontsize=7, color=MUTED, va="bottom", ha="right")
    named = {"rs2600490", "rs2710323", "rs1427633", "rs4779050"}
    placed = []
    for i in sorted(np.where(ok & lead)[0], key=lambda i: -tau[i]):
        if a["leaning"][i] or keys[i][1] in named:
            g = gene[i] if gene[i] and not gene[i].startswith("ENSG") else ""
            right = peak[i] > 0.93                     # near the right edge: label on the left
            clash = any(abs(peak[i] - px) < 0.05 and abs(tau[i] - ty) < 0.02 for px, ty in placed)
            placed.append((peak[i], tau[i]))
            dy = -9 if clash else 3                    # stagger labels of points that sit together
            ax.annotate(f"{keys[i][1]} {g[:10]}".strip(), (peak[i], tau[i]), fontsize=6.3, color=INK,
                        xytext=(-5, dy) if right else (4, dy), textcoords="offset points",
                        ha="right" if right else "left",
                        fontweight="bold" if a["specific"][i] else "normal")
    ax.set_xlabel("peak: how unusual the variant is in its most-affected tissue\n"
                  "(tissue average ranked against the null for that tissue; 0.9 = the null's 95th percentile)")
    ax.set_ylabel("tissue specificity τ  (0 = same in every tissue, 1 = one tissue only)")
    ax.set_ylim(-0.02, 1.08)
    ax.set_xlim(left=-0.01)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, mec="white", label=f"lead, top tissue: {g}")
                       for g, c in GROUPS] +
              [Line2D([], [], marker="o", ls="", color="#c9c9c9", label="null SNP"),
               Line2D([], [], marker="o", ls="", mfc="none", mec=INK, markersize=9, label="brain-leaning lead (bold = brain-specific)")],
              frameon=False, fontsize=7.5, loc="lower left")
    bins = np.linspace(0, 1, 21)
    axm.hist(tau[big & ~lead], bins=bins, orientation="horizontal", density=True, color="#c9c9c9", label="null")
    axm.hist(tau[big & lead], bins=bins, orientation="horizontal", density=True, histtype="step", color=INK, lw=1.4,
             label="leads")
    axm.set_xticks([])
    axm.tick_params(axis="y", labelleft=False)
    axm.set_title(f"τ, peak > 0.9\nleads vs null: p {p:.2f}", fontsize=8, loc="left")
    axm.legend(frameon=False, fontsize=7, loc="upper right")
    axm.grid(False)
    fig.suptitle("Two separate properties: how BROAD a variant's effect is (τ, y) and WHICH tissue carries it (colour)\n"
                 "x = strength in its top tissue; null SNPs in grey. Left of the dotted line no tissue is unusual, so τ is "
                 "mostly noise (exploratory)", x=0.01, ha="left", fontsize=10.5)
    fig.savefig(out / "diag1s_specificity_scatter.png", dpi=180)
    plt.close(fig)
    lines += ["", f"Written to {out}/: diag1s_specificity_scatter.png, diag1s_specificity.tsv"]
    (out / "diag1s.log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
