#!/usr/bin/env python3
"""Plot the two matching features for leads vs random non-associated variants.

Step 2 of the plan after the Nov 25 meeting (Choo asked for a histogram of the
distances and for the MAF distribution before choosing a MAF floor). Draws:

  fig1_distance_distributions.png
    left:  % of variants inside a protein-coding gene (gene-body distance = 0),
           per set. Shows the tie that breaks quantiles of gene-body distance.
    right: distribution of distance to the nearest protein-coding TSS, on a
           log scale, per set, with the genome-wide quintile edges (dashed).
  fig2_maf_distributions.png
    left:  distribution of European MAF (1000 Genomes), per set, with the
           proposed floor (dotted).
    right: estimated number of eligible non-associated variants genome-wide in
           each MAF x TSS-distance cell, for edges set from the random variants
           at or above the floor.
  matching_distributions.log.txt
    every number behind the figures (table view of both plots).

Sets
  SCZ leads, T1D leads (the *.features.tsv tables), and the random sample of
  non-associated PGC3 variants (pool_candidates_..._features.tsv), using only
  candidates with a 1000 Genomes match (the ones a pool can draw from).

Decisions (also in the log)
  - Densities, not counts, on the histograms: the sets differ in size (173, 79,
    ~20,000), and the question is the shape of each distribution.
  - TSS distance on a log10 scale: it spans 1 bp to several Mb, and both the
    leads' and the random variants' distributions are roughly symmetric on the
    log scale. Distances below 100 bp are drawn in the first bin (counted in
    the log), so no variant drops off the plot.
  - Genome-wide edges: quintiles of the random variants with MAF >= floor
    (the proposal under discussion). The same edges are drawn on both figures.
  - Genome-wide counts per cell = sampled candidates in the cell x
    (eligible variants / variants sampled), read from the sampling log. This
    treats the 20,000 as a simple random sample of the eligible variants,
    which is how they were drawn.

Usage (from the repo root; defaults are the current files)
  python3 phase2/plot_matching_distributions.py
  Options: --scz PATH --t1d PATH --candidates PATH --sampling-log PATH
           --floor 0.05 --n-bins 5 --outdir results/figures/matching

Requires: numpy, matplotlib.
"""

import argparse
import csv
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

D = "phase1/data/"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"     # categorical slots 1-3 (validated)
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def read_features(path, matched_only=False):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if matched_only:
        rows = [r for r in rows if r.get("eur_maf_status") == "matched"]
    body = np.array([int(r["pc_body_dist_bp"]) for r in rows if r["pc_body_dist_bp"] != ""])
    tss = np.array([abs(int(r["pc_tss_dist_bp"])) for r in rows if r["pc_tss_dist_bp"] != ""])
    maf = np.array([float(r["eur_maf"]) for r in rows if r.get("eur_maf", "") != ""])
    both = [(float(r["eur_maf"]), abs(int(r["pc_tss_dist_bp"]))) for r in rows
            if r.get("eur_maf", "") != "" and r["pc_tss_dist_bp"] != ""]
    return {"n": len(rows), "body": body, "tss": tss, "maf": maf,
            "maf_tss": np.array(both) if both else np.empty((0, 2))}


def eligible_and_sampled(log_path):
    text = Path(log_path).read_text()
    m = re.search(r"Eligible:\s*([\d,]+);\s*sampled\s*([\d,]+)", text)
    if not m:
        sys.exit(f"Could not find 'Eligible: N; sampled M' in {log_path}")
    return int(m.group(1).replace(",", "")), int(m.group(2).replace(",", ""))


def main():
    ap = argparse.ArgumentParser(description="Distributions of the matching features.")
    ap.add_argument("--scz", default=D + "scz_pgc3_lead_snps_hg38.features.tsv")
    ap.add_argument("--t1d", default=D + "t1d_chiou2021_lead_snps_hg38.features.tsv")
    ap.add_argument("--candidates", default=D + "pool_candidates_scz_20k_hg38.features.tsv")
    ap.add_argument("--sampling-log", default=D + "pool_candidates_scz_20k_hg19.log.txt")
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--n-bins", type=int, default=5)
    ap.add_argument("--outdir", default="results/figures/matching")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(m=""):
        print(m)
        lines.append(m)

    scz, t1d = read_features(args.scz), read_features(args.t1d)
    cand = read_features(args.candidates, matched_only=True)
    eligible, sampled = eligible_and_sampled(args.sampling_log)
    scale = eligible / sampled
    sets = [("SCZ leads", scz, BLUE), ("T1D leads", t1d, ORANGE), ("Random non-associated", cand, AQUA)]

    log(f"plot_matching_distributions.py  {datetime.now().isoformat(timespec='seconds')}")
    log(f"SCZ: {args.scz}\nT1D: {args.t1d}\nCandidates (1000G-matched only): {args.candidates}")
    log(f"Eligible non-associated variants {eligible:,}; sampled {sampled:,}; "
        f"each sampled variant stands for {scale:.1f}")
    log("")
    log(f"{'set':<24}{'n':>7}{'inside gene':>13}{'median |TSS| kb':>17}{'|TSS|<100bp':>13}"
        f"{'median MAF':>12}{f'MAF<{args.floor:g}':>10}")
    for name, s, _ in sets:
        log(f"{name:<24}{s['n']:>7,}{100 * np.mean(s['body'] == 0):>12.1f}%"
            f"{np.median(s['tss']) / 1e3:>17.1f}{int(np.sum(s['tss'] < 100)):>13}"
            f"{np.median(s['maf']):>12.3f}{int(np.sum(s['maf'] < args.floor)):>10}")

    # genome-wide edges from random variants at or above the floor
    keep = cand["maf_tss"][cand["maf_tss"][:, 0] >= args.floor]
    q = [k / args.n_bins for k in range(1, args.n_bins)]
    maf_e, tss_e = np.quantile(keep[:, 0], q), np.quantile(keep[:, 1], q)
    log("")
    log(f"Genome-wide edges (quantiles of the {len(keep):,} random variants with MAF >= {args.floor:g}):")
    log("  MAF: " + " / ".join(f"{e:.3f}" for e in maf_e))
    log("  |TSS| (kb): " + " / ".join(f"{e / 1e3:.1f}" for e in tss_e))

    # ---------------- Figure 1: distance
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 2.3]})
    inside = [100 * np.mean(s["body"] == 0) for _, s, _ in sets]
    x = np.arange(len(sets))
    ax[0].bar(x, inside, color=[c for *_, c in sets], width=0.6)
    for i, v in enumerate(inside):
        ax[0].text(i, v + 1.5, f"{v:.0f}%", ha="center", color=INK)
    ax[0].set_xticks(x, ["SCZ leads", "T1D leads", "Random"])
    ax[0].set_ylim(0, 80)
    ax[0].set_ylabel("% inside a protein-coding gene")
    ax[0].set_title("Gene-body distance = 0", loc="left", fontsize=11)
    ax[0].grid(axis="x", visible=False)

    lo, hi = -1.0, 4.0                                  # 0.1 kb to 10,000 kb
    bins = np.linspace(lo, hi, 41)
    for name, s, col in sets:
        v = np.clip(np.log10(np.maximum(s["tss"], 1) / 1e3), lo, hi - 1e-9)
        ax[1].hist(v, bins=bins, density=True, histtype="step", lw=2, color=col,
                   label=f"{name} ({s['n']:,})")
    for e in tss_e:
        ax[1].axvline(np.log10(e / 1e3), color="#999999", lw=0.8, ls="--")
    ax[1].set_xticks([-1, 0, 1, 2, 3, 4], ["≤0.1", "1", "10", "100", "1,000", "10,000"])
    ax[1].set_xlabel("Distance to nearest protein-coding TSS (kb, log scale)")
    ax[1].set_ylabel("Density")
    ax[1].set_title("Distance to nearest TSS (dashed: genome-wide quintile edges)", loc="left", fontsize=11)
    ax[1].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Most leads sit inside genes, but their TSS distances spread smoothly: no pile-up to bin around",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    f1 = out / "fig1_distance_distributions.png"
    fig.savefig(f1, dpi=180)
    plt.close(fig)

    # ---------------- Figure 2: MAF
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2.3, 1]})
    mb = np.linspace(0, 0.5, 26)
    for name, s, col in sets:
        ax[0].hist(s["maf"], bins=mb, density=True, histtype="step", lw=2, color=col,
                   label=f"{name} ({len(s['maf']):,})")
    ax[0].axvline(args.floor, color=INK, lw=1, ls=":")
    ax[0].text(args.floor + 0.003, ax[0].get_ylim()[1] * 0.93, f"{args.floor:.0%}", fontsize=9)
    ax[0].set_xlabel("European MAF (1000 Genomes, unrelated samples)")
    ax[0].set_ylabel("Density")
    ax[0].set_title("Leads are common; random variants skew rare", loc="left", fontsize=11)
    ax[0].legend(frameon=False, fontsize=9)

    m = np.searchsorted(maf_e, keep[:, 0], side="right")
    d = np.searchsorted(tss_e, keep[:, 1], side="right")
    grid = np.zeros((args.n_bins, args.n_bins), dtype=int)
    np.add.at(grid, (d, m), 1)
    est = grid * scale
    ax[1].imshow(np.zeros_like(est), cmap="Greys", vmin=0, vmax=10)
    for k in range(args.n_bins - 1):
        ax[1].axhline(k + 0.5, color="white", lw=2)
        ax[1].axvline(k + 0.5, color="white", lw=2)
    for i in range(args.n_bins):
        for j in range(args.n_bins):
            ax[1].text(j, i, f"{est[i, j] / 1e3:.0f}k", ha="center", va="center", fontsize=8, color=INK)
    ax[1].set_xticks(range(args.n_bins), [f"M{j + 1}" for j in range(args.n_bins)])
    ax[1].set_yticks(range(args.n_bins), [f"D{i + 1}" for i in range(args.n_bins)])
    ax[1].set_xlabel(f"MAF bin (≥ {args.floor:.0%}; M1 rarest)")
    ax[1].set_ylabel("TSS-distance bin (D1 nearest)")
    ax[1].grid(False)
    ax[1].set_title(f"Eligible variants per cell, genome-wide\n(estimated from the {sampled:,} sample)",
                    loc="left", fontsize=10)
    below = int(np.sum(cand["maf"] < args.floor)) * scale
    fig.suptitle(f"A {args.floor:.0%} MAF floor still leaves ≥ {est.min() / 1e3:.0f}k eligible variants in every "
                 f"cell; ~{below / 1e3:.0f}k more lie below {args.floor:.0%}", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    f2 = out / "fig2_maf_distributions.png"
    fig.savefig(f2, dpi=180)
    plt.close(fig)

    log("")
    log("Sampled candidates per cell (rows D1..D5 nearest -> farthest; columns M1..M5 rarest -> commonest):")
    for i in range(args.n_bins):
        log("  " + " ".join(f"{v:>6}" for v in grid[i]))
    rel = 1 / np.sqrt(grid.min())
    log(f"Estimated genome-wide per cell: {est.min():,.0f} to {est.max():,.0f} "
        f"(sampling error about ±{100 * rel:.0f}% per cell, from the smallest cell's count)")
    log(f"Estimated eligible variants with 1000G MAF below {args.floor:g}: {below:,.0f}")
    log(f"Written: {f1}\nWritten: {f2}")
    lp = out / "matching_distributions.log.txt"
    lp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Log: {lp}")


if __name__ == "__main__":
    main()
