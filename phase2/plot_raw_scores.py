#!/usr/bin/env python3
"""Raw ISM score distributions, before any normalisation (Choo: "plot the initial values").

Two panels (main-analysis DNase tracks):
  left:  each SNP's typical effect (mean |score| over tracks), per set, on a
         log scale. Shows the heavy tail of ordinary variants and how large
         trait-associated variants are by comparison.
  right: how loud each track is for ordinary variants: the null SNPs' typical
         |score| per track (10% trimmed mean, the estimator chosen by
         null_ruler_analysis.py), one dot per track, grouped by tissue
         category and sorted by the category median. If tracks or categories
         differ systematically, raw scores can't be compared across tissues.

Sets: --set NAME=SCORES_TSV (repeatable, drawn in that order). The first set is
treated as the null for the right panel. Defaults: null (500 random + D4_M4
pool), random controls, T1D leads, SCZ pilots; add the 173 SCZ leads with
--set "SCZ leads (173)=results/ism/scz_leads173_allfolds_ism_scores.tsv".
A set given as A+B combines two files.

Usage (from the repo root)
  python3 phase2/plot_raw_scores.py
Output: results/figures/raw_scores/fig3_raw_score_distributions.png (+ .log.txt)

Requires: numpy, matplotlib.
"""

import argparse
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

COLS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # categorical slots 1-5, fixed order
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
DEFAULT_SETS = [
    ("Null (518)", "results/ism/null_scz_common_n500_ism_scores.tsv+results/ism/pool_scz_tss_D4_M4_n20_ism_scores.tsv"),
    ("Random controls (10)", "results/ism/control_allfolds_ism_scores.tsv"),
    ("T1D leads (20)", "results/ism/t1d_control20_allfolds_ism_scores.tsv"),
    ("SCZ pilots (10)", "results/ism/pilot_allfolds_ism_scores.tsv"),
]


def read_tracks(path, modality):
    tr = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["output_type"].upper() == modality and r["main_analysis"] == "True" and r["tissue_category"]:
                tr.append((int(r["track_index"]), r["tissue_category"]))
    return sorted(tr)


def read_matrix(paths, modality, tid):
    pos = {t: j for j, t in enumerate(tid)}
    vals = {}
    for p in paths.split("+"):
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["modality"].upper() != modality:
                    continue
                j = pos.get(int(r["track_index"]))
                if j is not None:
                    vals.setdefault(r["rsid"], np.full(len(tid), np.nan))[j] = abs(float(r["variant_effect_score"]))
    M = np.vstack([v for v in vals.values() if not np.isnan(v).any()])
    return M


def trimmed_mean(A, frac=0.10):
    s = np.sort(A, axis=0)
    k = int(np.floor(frac * A.shape[0]))
    return s[k:A.shape[0] - k].mean(0)


def main():
    ap = argparse.ArgumentParser(description="Raw score distributions before normalisation.")
    ap.add_argument("--set", action="append", metavar="NAME=SCORES", help="repeatable; first = null")
    ap.add_argument("--categories", default="phase2/metadata/track_categories.tsv")
    ap.add_argument("--modality", default="DNASE")
    ap.add_argument("--outdir", default="results/figures/raw_scores")
    args = ap.parse_args()
    sets = [tuple(s.split("=", 1)) for s in args.set] if args.set else DEFAULT_SETS
    if len(sets) > len(COLS):
        raise SystemExit(f"At most {len(COLS)} sets")
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    tracks = read_tracks(args.categories, args.modality.upper())
    tid = [t for t, _ in tracks]
    cat = np.array([c for _, c in tracks])
    data = [(n, read_matrix(p, args.modality.upper(), tid)) for n, p in sets]

    lines = [f"plot_raw_scores.py  {datetime.now().isoformat(timespec='seconds')}",
             f"{len(tid)} main-analysis {args.modality.upper()} tracks"]
    lines.append(f"{'set':<24}{'SNPs':>6}{'median':>9}{'90th':>9}{'max':>9}   (per-SNP mean |score|)")
    for n, M in data:
        s = M.mean(1)
        lines.append(f"{n:<24}{len(s):>6}{np.median(s):>9.4f}{np.percentile(s, 90):>9.4f}{s.max():>9.4f}")

    null = data[0][1]
    loud = trimmed_mean(null)
    rel = loud / np.median(loud)
    by = defaultdict(list)
    for c, v in zip(cat, rel):
        by[c].append(v)
    order = sorted(by, key=lambda c: np.median(by[c]))
    lines.append("")
    lines.append(f"Track loudness for the null ({data[0][0]}), relative to the median track "
                 f"(10% trimmed mean |score|): range {rel.min():.2f} to {rel.max():.2f} "
                 f"({rel.max() / rel.min():.1f}-fold)")
    for c in order[::-1]:
        v = by[c]
        lines.append(f"  {c:<28} {len(v):>3} tracks  median {np.median(v):.2f}  range {min(v):.2f}-{max(v):.2f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6})
    fig, ax = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={"width_ratios": [1, 1.25]})
    rng = np.random.default_rng(1)
    for k, (n, M) in enumerate(data):
        s = M.mean(1)
        y = len(data) - 1 - k
        ax[0].scatter(s, y + rng.uniform(-0.25, 0.25, len(s)), s=10 if len(s) > 50 else 22,
                      color=COLS[k], alpha=0.55 if len(s) > 50 else 0.9, lw=0)
        ax[0].plot([np.median(s)] * 2, [y - 0.35, y + 0.35], color=INK, lw=2)
    ax[0].set_xscale("log")
    ax[0].set_yticks(range(len(data)), [n for n, _ in data][::-1])
    ax[0].set_xlabel("SNP's typical effect: mean |score| over tracks (log scale)")
    ax[0].set_title("Typical effect per SNP (black bar = median)", loc="left", fontsize=11)
    ax[0].grid(axis="y", visible=False)

    for i, c in enumerate(order):
        v = np.array(by[c])
        col = COLS[0] if c == "CNS" else "#9a9a9a"
        ax[1].scatter(v, i + rng.uniform(-0.2, 0.2, len(v)), s=14, color=col, alpha=0.8, lw=0)
        ax[1].plot([np.median(v)] * 2, [i - 0.35, i + 0.35], color=INK, lw=2)
    ax[1].axvline(1, color=MUTED, lw=0.8, ls="--")
    ax[1].set_yticks(range(len(order)), [f"{c} ({len(by[c])})" for c in order])
    ax[1].set_xlabel("Track loudness for ordinary variants (typical |score| ÷ median track)")
    ax[1].set_title("Track loudness, ordinary variants (dot = track; CNS blue)",
                    loc="left", fontsize=11)
    ax[1].grid(axis="y", visible=False)
    fig.suptitle("Raw scores before normalisation: effects are heavy-tailed, and tracks differ in loudness",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    f = out / "fig3_raw_score_distributions.png"
    fig.savefig(f, dpi=180)
    plt.close(fig)
    lines.append(f"Written: {f}")
    (out / "fig3_raw_score_distributions.log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
