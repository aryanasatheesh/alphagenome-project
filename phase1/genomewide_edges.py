#!/usr/bin/env python3
"""Bin edges from genome-wide random non-associated variants (for every trait).

Edges set from one trait's leads don't transfer to another trait (Session 19).
Edges set from a random sample of common non-associated variants do, and they
match the leads within each cell more closely. This script writes those edges
in the JSON format that assign_bins.py reads with --edges.

Rules:
  - candidates with a 1000 Genomes match (eur_maf_status == matched)
  - eur_maf >= --floor (default 0.05: no SCZ lead is below it; traits with
    rarer leads get an extra bin below the floor, added later)
  - MAF and |TSS distance| each cut at their k/n quantiles (inner edges)

Usage (from the repo root)
  python3 phase1/genomewide_edges.py phase1/data/pool_candidates_scz_20k_hg38.features.tsv \\
      --floor 0.05 --out phase1/data/bins_genomewide_maf05_tss.json

Requires: numpy.
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description="Genome-wide MAF x TSS-distance bin edges.")
    ap.add_argument("candidates")
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--n-maf", type=int, default=5)
    ap.add_argument("--n-dist", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.candidates, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r.get("eur_maf_status") == "matched"]
    if not rows:
        sys.exit(f"No 1000G-matched rows in {args.candidates}")
    maf = np.array([float(r["eur_maf"]) for r in rows])
    tss = np.array([abs(int(r["pc_tss_dist_bp"])) for r in rows])
    keep = maf >= args.floor
    maf_e = np.quantile(maf[keep], [k / args.n_maf for k in range(1, args.n_maf)])
    tss_e = np.quantile(tss[keep], [k / args.n_dist for k in range(1, args.n_dist)])
    E = {"distance": "tss",
         "maf_edges": [float(x) for x in maf_e],
         "dist_edges_bp": [float(x) for x in tss_e],
         "maf_floor": args.floor,
         "source": args.candidates,
         "n_snps": int(keep.sum()),
         "created": datetime.now().isoformat(timespec="seconds"),
         "rule": ("genome-wide: quantiles of 1000G-matched random non-associated variants with "
                  "eur_maf >= maf_floor; inner edges; a value equal to an edge goes to the upper bin; "
                  "bins numbered from 1")}
    Path(args.out).write_text(json.dumps(E, indent=2) + "\n")
    print(f"{keep.sum():,} of {len(rows):,} matched candidates have MAF >= {args.floor:g}")
    print("MAF edges: " + " / ".join(f"{x:.3f}" for x in maf_e))
    print("|TSS| edges (kb): " + " / ".join(f"{x / 1e3:.1f}" for x in tss_e))
    print(f"Written: {args.out}")


if __name__ == "__main__":
    main()
