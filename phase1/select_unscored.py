#!/usr/bin/env python3
"""Write the rows of a variant table that have not been scored yet.

Why: ISM runs are expensive and are built up in batches, so a table often has to
be split into "already done" and "still to do". Doing that by hand leaves no
record of which rows went into which run. This script takes the full table and
one or more tables of variants already scored (or any table with an rsid
column), and writes the remainder plus a log naming every input.

First use (Dec 16, 2026): 20 of the 79 T1D leads were scored in November as the
control-GWAS reference, so only 59 remain for step 2b.

It compares on rsid alone. Rows whose rsid is blank are kept and counted
separately, because a variant with no rsid cannot be matched and skipping it
silently would lose it.

Usage (from the repo root)
  python3 phase1/select_unscored.py phase1/data/t1d_chiou2021_lead_snps_hg38.features.tsv \\
      --done phase1/data/t1d_chiou2021_control20_hg38.tsv \\
      --out phase1/data/t1d_chiou2021_lead_snps_hg38.remaining59.tsv

Requires: Python 3 standard library.
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        head = next(rd)
        return head, [r for r in rd if r]


def main():
    ap = argparse.ArgumentParser(description="Rows of a table that are not in the done tables.")
    ap.add_argument("table")
    ap.add_argument("--done", nargs="+", required=True,
                    help="tables of variants already scored (rsid column)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    head, rows = read(args.table)
    if "rsid" not in head:
        sys.exit(f"{args.table} has no 'rsid' column")
    H = {c: i for i, c in enumerate(head)}

    lines = []

    def log(m=""):
        print(m)
        lines.append(m)

    log(f"select_unscored.py  {datetime.now().isoformat(timespec='seconds')}")
    log(f"Table: {args.table} ({len(rows):,} rows)")

    done = set()
    for p in args.done:
        dh, drows = read(p)
        if "rsid" not in dh:
            sys.exit(f"{p} has no 'rsid' column")
        ids = {r[dh.index("rsid")] for r in drows if r[dh.index("rsid")]}
        log(f"Done: {p} ({len(drows):,} rows, {len(ids):,} rsids)")
        done |= ids

    unknown = sorted(done - {r[H["rsid"]] for r in rows})
    if unknown:
        log(f"  WARNING: {len(unknown)} scored rsid(s) are not in the table: "
            f"{', '.join(unknown[:10])}{' ...' if len(unknown) > 10 else ''}")

    blank = [r for r in rows if not r[H["rsid"]]]
    keep = [r for r in rows if r[H["rsid"]] and r[H["rsid"]] not in done]
    log(f"Already scored and dropped: {len(rows) - len(keep) - len(blank):,}")
    if blank:
        log(f"Kept because they have no rsid to match on: {len(blank):,}")
    out_rows = keep + blank
    log(f"Remaining to score: {len(out_rows):,}")
    if not out_rows:
        log("Nothing left to score; no file written.")
    else:
        out = Path(args.out)
        with open(out, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f, delimiter="\t", lineterminator="\n",
                            quoting=csv.QUOTE_NONE, escapechar="\\")
            wr.writerow(head)
            wr.writerows(out_rows)
        log(f"Written: {out}")
        lp = out.with_name((out.name[:-4] if out.name.endswith(".tsv") else out.name) + ".log.txt")
        lp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Log: {lp}")


if __name__ == "__main__":
    main()
