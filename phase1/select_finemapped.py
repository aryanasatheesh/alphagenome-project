#!/usr/bin/env python3
"""Select fine-mapped candidate causal variants from the PGC3 supplement.

Why: a GWAS lead variant is the strongest marker in its LD block, not
necessarily the causal one. Step 3 found that the typical lead looks like an
ordinary variant, which is what you would expect if most leads are tags. The
PGC3 paper fine-mapped its regions with FINEMAP and published a posterior
probability of causality for every variant in each 95% credible set. Scoring
those instead of the leads is the direct test of whether the brain signal
sharpens once the tags are removed.

Source: Trubetskoy et al., Nature 604:502 (2022), Supplementary Table 11,
sheet "ST11d 95% Credible Sets PIP".

Which sheet, and why 11d rather than 11a
  11a carries finemap_posterior_probability, from the single best-fitting
  causal model. 11d carries finemap_marginal_posterior_inclusion_probability,
  which marginalises over causal models. The marginal PIP is the quantity that
  answers "how likely is this variant causal", so 11d is the one to use. The
  two sheets hold the same 20,766 variants and differ only in that column.

Where the alleles come from
  rsid, PIP and region come from the supplement. The alleles, control-allele
  frequency, beta and p-value come from the PGC3 summary statistics, the same
  file the 173 leads were built from. Taking them from one source keeps the
  risk orientation consistent with everything else in the pipeline. The
  supplement's own effect allele is compared against the summary statistics and
  any disagreement is reported, not silently resolved.

Selection rule (fixed before any scoring, as agreed in the Dec 9 plan)
  the highest-PIP variant in every region, so no region is lost,
  PLUS every variant with PIP >= --min-pip.
  At the default 0.1 that is 639 variants over 255 regions, of which 100 are
  already among the 173 scored leads.

Coordinates are hg19, verified: of the 173 leads, 143 appear in this table and
all 143 match our stored hg19 position and none our hg38 position. The output
is hg19 and must go through phase1/liftover_to_hg38.py, like every other set.

Usage (from the repo root)
  python3 phase1/select_finemapped.py \\
      --table NIHMS1824605-supplement-Table_S11.xlsx \\
      --sumstats phase1/data/PGC3_SCZ_european.vcf.tsv.gz \\
      --min-pip 0.1 \\
      --already-scored phase1/data/scz_pgc3_lead_snps.tsv \\
      --out phase1/data/scz_finemapped_hg19.tsv

Requires: openpyxl (pip install openpyxl).
"""

import argparse
import csv
import gzip
import math
import sys
from datetime import datetime
from pathlib import Path

SHEET = "ST11d 95% Credible Sets PIP"
PIP_COL = "finemap_marginal_posterior_inclusion_probability"
OUT_COLS = ["rsid", "chr", "pos", "a1", "a2", "a1_freq_controls", "beta", "pval",
            "pip", "region_index_snp", "expected_causals_k"]


def read_sheet(path, sheet):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    if sheet not in wb.sheetnames:
        sys.exit(f"{path} has no sheet {sheet!r}; found {wb.sheetnames}")
    it = wb[sheet].iter_rows(values_only=True)
    head = [str(h) for h in next(it)]
    for col in ("rsid", "chromosome", "position", PIP_COL, "index_snp"):
        if col not in head:
            sys.exit(f"sheet {sheet!r} has no column {col!r}")
    H = {h: i for i, h in enumerate(head)}
    return [r for r in it if r[H["rsid"]]], H


def read_sumstats(path, want):
    """Pull the rows we need out of the PGC3 summary statistics."""
    out = {}
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        header = None
        for line in f:
            if line.startswith("##"):
                continue
            if header is None:
                header = line.rstrip("\n").split("\t")
                for c in ("ID", "CHROM", "POS", "A1", "A2", "FCON", "BETA", "PVAL"):
                    if c not in header:
                        sys.exit(f"{path} has no column {c!r}; header is {header}")
                continue
            f_ = line.rstrip("\n").split("\t")
            row = dict(zip(header, f_))
            if row["ID"] in want:
                out[row["ID"]] = row
    return out


def main():
    ap = argparse.ArgumentParser(description="Select fine-mapped candidates from PGC3 Table S11.")
    ap.add_argument("--table", required=True, help="the supplement .xlsx")
    ap.add_argument("--sheet", default=SHEET)
    ap.add_argument("--sumstats", required=True, help="PGC3 summary statistics (.gz)")
    ap.add_argument("--min-pip", type=float, default=0.1)
    ap.add_argument("--no-top-per-region", action="store_true",
                    help="drop the 'best variant in every region' part of the rule")
    ap.add_argument("--already-scored", nargs="*", default=[],
                    help="tables of variants already scored; reported, not removed")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    lines = []

    def log(m=""):
        print(m)
        lines.append(m)

    log(f"select_finemapped.py  {datetime.now().isoformat(timespec='seconds')}")
    rows, H = read_sheet(args.table, args.sheet)
    pip = lambda r: float(r[H[PIP_COL]])
    regions = {r[H["index_snp"]] for r in rows}
    log(f"Table: {args.table} [{args.sheet}]")
    log(f"  {len(rows):,} variants in {len(regions)} regions")
    if len({r[H['rsid']] for r in rows}) != len(rows):
        log("  WARNING: repeated rsids in the sheet; keeping the highest PIP per rsid")

    chosen, why = {}, {}
    if not args.no_top_per_region:
        best = {}
        for r in rows:
            reg = r[H["index_snp"]]
            if reg not in best or pip(r) > pip(best[reg]):
                best[reg] = r
        for r in best.values():
            chosen[r[H["rsid"]]] = r
            why[r[H["rsid"]]] = "top in region"
        log(f"  top-PIP variant per region: {len(best)}")
    n_thr = 0
    for r in rows:
        if pip(r) >= args.min_pip:
            n_thr += 1
            k = r[H["rsid"]]
            if k not in chosen or pip(r) > pip(chosen[k]):
                chosen[k] = r
            why[k] = "top in region + PIP" if why.get(k) else "PIP"
    log(f"  PIP >= {args.min_pip}: {n_thr:,}")
    log(f"  selected (union): {len(chosen):,} variants "
        f"in {len({r[H['index_snp']] for r in chosen.values()})} regions")

    log(f"\nSummary statistics: {args.sumstats}")
    ss = read_sumstats(args.sumstats, set(chosen))
    log(f"  matched {len(ss):,} of {len(chosen):,} selected variants by rsid")
    missing = sorted(set(chosen) - set(ss))
    if missing:
        log(f"  WARNING: {len(missing)} not found and therefore dropped: "
            + ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else ""))

    out_rows, flips, posdiff, indels = [], [], [], []
    for k, r in chosen.items():
        s = ss.get(k)
        if s is None:
            continue
        a1, a2 = s["A1"].upper(), s["A2"].upper()
        if len(a1) != 1 or len(a2) != 1 or not set(a1 + a2) <= set("ACGT"):
            indels.append(k)
            continue
        eff = str(r[H["GWAS_effect_allele"]]).upper() if "GWAS_effect_allele" in H else None
        if eff and eff != a1:
            flips.append((k, eff, a1, a2))
        if int(s["POS"]) != int(r[H["position"]]):
            posdiff.append((k, r[H["position"]], s["POS"]))
        out_rows.append({
            "rsid": k, "chr": s["CHROM"], "pos": s["POS"],
            "a1": a1, "a2": a2, "a1_freq_controls": s["FCON"],
            "beta": s["BETA"], "pval": s["PVAL"],
            "pip": f"{pip(r):.6g}",
            "region_index_snp": r[H["index_snp"]],
            "expected_causals_k": r[H["expected_causals_k"]] if "expected_causals_k" in H else "",
        })
    if indels:
        log(f"  dropped {len(indels)} non-SNV(s): " + ", ".join(indels[:10]))
    log(f"  effect-allele disagreements with the supplement: {len(flips)}")
    for k, eff, a1, a2 in flips[:10]:
        log(f"    {k}: supplement {eff}, summary statistics A1 {a1} / A2 {a2}")
    if flips:
        log("    Alleles and beta are taken from the summary statistics, so the risk")
        log("    orientation stays consistent with the leads. Check these before use.")
    log(f"  position disagreements: {len(posdiff)}")
    for k, a, b in posdiff[:10]:
        log(f"    {k}: table {a}, summary statistics {b}")

    for p in args.already_scored:
        with open(p, newline="", encoding="utf-8") as f:
            have = {r["rsid"] for r in csv.DictReader(f, delimiter="\t")}
        n = len({r["rsid"] for r in out_rows} & have)
        log(f"\nAlready scored in {p}: {n}")
        log("  They are kept, so this set stands on its own and the repeated scores")
        log("  double as a reproducibility check against the earlier run.")

    out_rows.sort(key=lambda r: (int(r["chr"]) if str(r["chr"]).isdigit() else 99, int(r["pos"])))
    out = Path(args.out)
    with open(out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=OUT_COLS, delimiter="\t",
                            lineterminator="\n", quoting=csv.QUOTE_NONE)
        wr.writeheader()
        wr.writerows(out_rows)
    log(f"\nWritten: {out}  ({len(out_rows):,} variants, hg19)")
    log(f"Estimated scoring time at 13 s each: {len(out_rows) * 13 / 3600:.1f} h")
    log("Next: phase1/liftover_to_hg38.py, then features, bins and ISM.")
    out.with_name((out.name[:-4] if out.name.endswith(".tsv") else out.name)
                  + ".log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()