#!/usr/bin/env python3
"""Draw a random set of non-associated candidates to score with ISM, for any binning.

Why: the ISM score of a non-associated SNP doesn't depend on how we bin, so a
random set scored once serves every design still on the table (TSS or gene-body
distance, lead or genome-wide edges, per-bin pools or pattern x factor). About
500 common candidates give roughly 20 per cell of a 5 x 5 genome-wide grid,
enough to (1) estimate the per-track pattern of non-associated effects reliably
and (2) test whether that pattern differs between bins (the bin x track
interaction that decides between per-bin rulers and pattern x factor).

Candidates are taken from a features table (add_matching_features.py +
add_eur_maf.py output) and must:
  - have a 1000 Genomes EUR match (eur_maf_status == matched)
  - have eur_maf >= --min-maf (default 0.05: the range where GWAS leads live;
    no SCZ lead is below 0.052)
  - have eur_maf < --max-maf, if given (default: no upper limit). Use it to draw
    a set confined to one frequency range, e.g. --min-maf 0.01 --max-maf 0.05
    for the rare band the MAF >= 0.05 null set does not cover. Such a set is a
    targeted fill, NOT a random sample of the candidates; label it accordingly.
  - agree with the GWAS control frequency within --max-freq-diff (default 0.10;
    larger gaps suggest a different variant at the same position)
  - not be in --exclude files (e.g. a pool already scored)
  - be at least --min-spacing bp (default 1 Mb) from every other drawn SNP,
    and from every variant in --space-against. --exclude drops variants by
    rsid only, so without --space-against a new draw lands within 1 Mb of an
    already-scored variant about 40% of the time, and the pooled set is then
    not spaced even though each draw is.
Drawn in a fixed-seed random order.

Usage (from the repo root)
  python3 phase1/draw_scoring_sample.py phase1/data/pool_candidates_scz_20k_hg38.features.tsv \\
      --n 500 --seed 2026 --exclude phase1/data/pool_scz_tss_D4_M4_n20.tsv \\
      --out phase1/data/null_scz_common_n500.tsv

Requires: Python 3 standard library.
"""

import argparse
import bisect
import csv
import random
import sys
from datetime import datetime
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Random scoring set of non-associated candidates.")
    ap.add_argument("features")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--min-maf", type=float, default=0.05)
    ap.add_argument("--max-maf", type=float, default=None,
                    help="upper bound on eur_maf, exclusive (default: none)")
    ap.add_argument("--max-freq-diff", type=float, default=0.10)
    ap.add_argument("--freq-col", default="a1_freq_controls")
    ap.add_argument("--min-spacing", type=int, default=1_000_000)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--space-against", nargs="*", default=[],
                    help="tables whose POSITIONS seed the spacing check. --exclude "
                         "only drops variants by rsid, so without this a new draw "
                         "can land right beside an already-scored one. Pass the "
                         "sets a new draw must stay clear of, usually the ones "
                         "it will be pooled with.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.features, newline="", encoding="utf-8") as f:
        rd = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        head = next(rd)
        rows = [r for r in rd if r]
    H = {c: i for i, c in enumerate(head)}
    for c in ("rsid", "chr", "pos", "eur_maf", "eur_af_a1", "eur_maf_status", args.freq_col):
        if c not in H:
            sys.exit(f"{args.features} has no '{c}' column")
    excl = set()
    for p in args.exclude:
        with open(p, newline="", encoding="utf-8") as f:
            excl |= {r["rsid"] for r in csv.DictReader(f, delimiter="\t")}

    lines = []

    def log(m=""):
        print(m)
        lines.append(m)

    log(f"draw_scoring_sample.py  {datetime.now().isoformat(timespec='seconds')}")
    log(f"Candidates: {args.features} ({len(rows):,})")
    hi = "none" if args.max_maf is None else f"{args.max_maf:g}"
    log(f"MAF window: >= {args.min_maf:g}, < {hi}")
    cnt = {"no 1000G match": 0, "MAF below min": 0, "MAF at or above max": 0,
           "frequency disagrees": 0, "excluded": 0}
    elig = []
    for r in rows:
        if r[H["eur_maf_status"]] != "matched":
            cnt["no 1000G match"] += 1
            continue
        if float(r[H["eur_maf"]]) < args.min_maf:
            cnt["MAF below min"] += 1
            continue
        if args.max_maf is not None and float(r[H["eur_maf"]]) >= args.max_maf:
            cnt["MAF at or above max"] += 1
            continue
        if abs(float(r[H["eur_af_a1"]]) - float(r[H[args.freq_col]])) > args.max_freq_diff:
            cnt["frequency disagrees"] += 1
            continue
        if r[H["rsid"]] in excl:
            cnt["excluded"] += 1
            continue
        elig.append(r)
    for k, v in cnt.items():
        log(f"  removed, {k}: {v:,}")
    log(f"Eligible: {len(elig):,}")

    rnd = random.Random(args.seed)
    order = list(range(len(elig)))
    rnd.shuffle(order)
    # Seed the spacing check with variants that are already scored, so the new
    # draw keeps its distance from them and the pooled set is spaced throughout.
    taken, chosen, skipped = {}, [], 0
    n_seed = 0
    for p in args.space_against:
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                taken.setdefault(r["chr"], []).append(int(r["pos"]))
                n_seed += 1
    for c in taken:
        taken[c].sort()
    if args.space_against:
        log(f"Spacing also against {n_seed:,} already-scored variants from "
            f"{len(args.space_against)} file(s)")
    for k in order:
        r = elig[k]
        c, p = r[H["chr"]], int(r[H["pos"]])
        v = taken.setdefault(c, [])
        j = bisect.bisect_left(v, p)
        if (j < len(v) and v[j] - p < args.min_spacing) or (j > 0 and p - v[j - 1] < args.min_spacing):
            skipped += 1
            continue
        v.insert(j, p)
        chosen.append(r)
        if len(chosen) == args.n:
            break
    log(f"Drawn {len(chosen)} (seed {args.seed}); skipped {skipped} within {args.min_spacing:,} bp of one already drawn")
    if len(chosen) < args.n:
        log(f"WARNING: only {len(chosen)} of {args.n}")
    chosen.sort(key=lambda r: (int(r[H["chr"]]) if r[H["chr"]].isdigit() else 99, int(r[H["pos"]])))
    out = Path(args.out)
    with open(out, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE, escapechar="\\")
        wr.writerow(head)
        wr.writerows(chosen)
    log(f"Written: {out}")
    out.with_name((out.name[:-4] if out.name.endswith(".tsv") else out.name) + ".log.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()