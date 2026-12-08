#!/usr/bin/env python3
"""Step 4a sanity check (Choo, Dec 4): every track, before and after normalisation, for a few variants.

For each variant in sanity_common.VARIANTS, one row with two panels; x = the 198
main DNase tracks, grouped by tissue (brain first):
  left:  raw ISM score s per track (risk-oriented log2 fold change; above 0 = the
         risk allele opens chromatin)
  right: quantile per track (share of the 518 null SNPs with a smaller |s| in that
         track; 0.5 = typical, 0.95 = the null's 95th percentile)
Rings mark the four tracks drawn in the signal plots (plot_sanity_signal.py):
brain largest / median effect, body largest / median effect.
Question it answers: is the effect carried by a whole tissue's tracks, by one odd
track, or is it large everywhere?

Usage (from the repo root)
  python3 phase2/plot_sanity_tracks.py
  Options: --norm-dir results/profiles/matched_quantile_shared_global
           --outdir results/figures/diagnostics
Output: diag4a_tracks_per_variant.png, diag4a.log.txt
Requires: numpy, matplotlib; diag_quantile_common.py, sanity_common.py, tissue_profiles.py
in the same folder.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_quantile_common as dq  # noqa: E402
import sanity_common as sc  # noqa: E402

BLUE, NEURAL, BODY, OTHER, INK, MUTED, GRID = "#257de0", "#8fb9ea", "#7a7a7a", "#c9c9c9", "#191919", "#666666", "#e6e6e6"


def main():
    ap = argparse.ArgumentParser(description="Every track before and after normalisation, for a few variants.")
    ap.add_argument("--norm-dir", default="results/profiles/matched_quantile_shared_global")
    ap.add_argument("--outdir", default="results/figures/diagnostics")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    D = dq.load(args.norm_dir)
    M = dq.measures(D)
    keys, tcat, cats, tracks, names, summ = D["keys"], D["tcat"], D["cats"], D["tracks"], D["names"], D["summ"]
    idx = {k[1]: i for i, k in enumerate(keys)}
    missing = [v for v, _, _ in sc.VARIANTS if v not in idx]
    if missing:
        sys.exit(f"Not in {args.norm_dir}: {missing}")
    tinfo = {t: (names[j], tcat[j]) for j, t in enumerate(tracks)}

    # x positions: categories in order with a gap between them
    order, xs, x, centers = [], [], 0.0, []
    for c in cats:
        js = [j for j in range(len(tracks)) if tcat[j] == c]
        centers.append((x + (len(js) - 1) / 2, c, len(js)))
        for j in js:
            order.append(j)
            xs.append(x)
            x += 1
        x += 2.5
    xs = np.array(xs)
    col = np.array([BLUE if tcat[j] == "CNS" else NEURAL if tcat[j] in dq.tp.NEURAL_CATS
                    else OTHER if tcat[j] in dq.tp.NOT_BODY else BODY for j in order])
    pc = [c for c in cats if (tcat == c).sum() >= 3]
    Cq = dq.cat_means(D["Q"], tcat, pc)
    thr = np.percentile(Cq[~D["lead"]], 95, axis=0)

    lines = [f"plot_sanity_tracks.py  {datetime.now().isoformat(timespec='seconds')}", f"Run: {args.norm_dir}", ""]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6})
    n = len(sc.VARIANTS)
    fig, axes = plt.subplots(n, 2, figsize=(16, 2.35 * n + 1.6), gridspec_kw={"width_ratios": [1, 1]})
    for row, (rs, kind, role) in enumerate(sc.VARIANTS):
        i = idx[rs]
        s_row, q_row = D["S"][i, order], D["Q"][i, order]
        picks = sc.pick_tracks({tracks[j]: D["A"][i, j] for j in range(len(tracks))}, tinfo)
        pick_x = [xs[order.index(tracks.index(t))] for _, t in picks]
        gene = summ[keys[i]].get("nearest_gene", "")
        a = M["after"]
        n_above = int((Cq[i] > thr).sum())
        head = (f"{rs} {gene[:14]} ({kind}): {role}\nbrain size pct {a['brain_pct'][i]:.0f}, tilt pct "
                f"{a['tilt_pct'][i]:.0f}, above the null in {n_above}/{len(pc)} tissues")
        lines.append(head.replace("\n", "; "))
        for lab, t in picks:
            j = tracks.index(t)
            lines.append(f"   {lab:<22} track {t:>3} {tinfo[t][1]:<26} {tinfo[t][0][:45]:<46} s {D['S'][i, j]:+.4f}  "
                         f"q {D['Q'][i, j]:.3f}")
        for ax, y, yl in ((axes[row, 0], s_row, "raw s (risk-oriented)"), (axes[row, 1], q_row, "quantile vs null")):
            ax.scatter(xs, y, s=9, c=col, lw=0, zorder=2)
            for px in pick_x:
                j = int(np.where(xs == px)[0][0])
                ax.scatter([px], [y[j]], s=60, facecolor="none", edgecolor=INK, lw=0.9, zorder=3)
            ax.set_ylabel(yl, fontsize=7.5)
            ax.set_xlim(-2, xs.max() + 2)
            ax.grid(axis="x", visible=False)
            for xc, c, k in centers:
                ax.axvline(xc + k / 2 + 1.25, color=GRID, lw=0.8, zorder=0)
            last = row == n - 1
            ax.set_xticks([xc for xc, _, k in centers if k >= 3],
                          [c.replace("_", " ")[:14] for _, c, k in centers if k >= 3] if last else [],
                          rotation=60, ha="right", fontsize=7)
        axes[row, 0].axhline(0, color=MUTED, lw=0.8)
        axes[row, 1].axhline(0.95, color=INK, lw=0.9)
        axes[row, 1].axhline(0.5, color=MUTED, lw=0.8, ls="--")
        axes[row, 1].set_ylim(-0.02, 1.02)
        axes[row, 0].set_title(head, loc="left", fontsize=8.5)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="brain (CNS)"),
                               Line2D([], [], marker="o", ls="", color=NEURAL, label="other neural"),
                               Line2D([], [], marker="o", ls="", color=BODY, label="body"),
                               Line2D([], [], marker="o", ls="", color=OTHER, label="other (stem-cell lines, eye anterior)"),
                               Line2D([], [], marker="o", ls="", mfc="none", mec=INK, label="shown in the signal plots"),
                               Line2D([], [], color=INK, lw=0.9, label="null's 95th percentile"),
                               Line2D([], [], color=MUTED, lw=0.8, ls="--", label="null median")],
                      frameon=False, fontsize=7.5, ncol=4, loc="upper right", bbox_to_anchor=(0.99, 0.995))
    fig.suptitle("Sanity check: every track for 7 variants, raw score (left) and normalised (right)\n"
                 "Is the effect carried by a whole tissue, one odd track, or everything?",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))
    fig.savefig(out / "diag4a_tracks_per_variant.png", dpi=170)
    plt.close(fig)
    lines += ["", f"Written: {out}/diag4a_tracks_per_variant.png"]
    (out / "diag4a.log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
