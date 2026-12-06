#!/usr/bin/env python3
"""Before/after comparison of normalisations (step F of the Dec 3 plan).

Reads the output folders of matched_profiles.py runs and draws:
  fig7_null_calibration_compare.png
      for each run: the null SNPs' median category size, per tissue category,
      relative to the median category. A good normalisation makes ordinary
      variants look the same in every tissue (all dots near 1).
  fig8_enrichment_compare.png
      for each run: % of leads above the null's 95th percentile per category
      (5% expected if leads behaved like ordinary variants).
  compare_normalisations.log.txt
      spread of the null per run (all categories, and categories with >= 5
      tracks), CNS and specificity enrichment, and agreement between runs on
      which leads are most brain-specific (Spearman of the specificity
      percentile, overlap of the top 10).

Usage (from the repo root)
  python3 phase2/compare_normalisations.py \\
      --run "Raw=results/profiles/raw" \\
      --run "Matched ratio=results/profiles/matched_ratio_shared_global" \\
      --run "Matched quantile=results/profiles/matched_quantile_shared_global"
Requires: numpy, matplotlib.
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

COLS = ["#9a9a9a", "#f47230", "#257de0", "#00b894", "#f2a600"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def one(folder, suffix):
    f = sorted(Path(folder).glob(f"*{suffix}"))
    if not f:
        raise SystemExit(f"No *{suffix} in {folder}")
    return f[0]


def read(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def ranks(x):
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    return r


def main():
    ap = argparse.ArgumentParser(description="Compare normalisations: null flatness and lead enrichment.")
    ap.add_argument("--run", action="append", required=True, metavar="NAME=FOLDER")
    ap.add_argument("--outdir", default="results/figures/normalisation")
    ap.add_argument("--min-tracks-strict", type=int, default=5)
    args = ap.parse_args()
    runs = [tuple(r.split("=", 1)) for r in args.run]
    if len(runs) > len(COLS):
        raise SystemExit(f"At most {len(COLS)} runs")
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    data = {}
    for name, folder in runs:
        prof = read(one(folder, "_snp_category_profiles.tsv"))
        enr = {r["tissue_category"]: r for r in read(one(folder, "_category_enrichment.tsv"))}
        summ = [r for r in read(one(folder, "_snp_summary.tsv")) if r["set"] != "null"]
        cats = [c for c in prof[0] if c not in ("set", "rsid")]
        null = np.array([[float(r[c]) for c in cats] for r in prof if r["set"] == "null"])
        med = np.median(null, 0)
        rel = med / np.median(med)
        ntr = {c: int(enr[c]["n_tracks"]) for c in cats}
        data[name] = {"cats": cats, "rel": dict(zip(cats, rel)), "ntr": ntr,
                      "enr": {c: float(enr[c]["share_leads_above"]) for c in cats},
                      "p": {c: float(enr[c]["binom_p"]) for c in cats},
                      "spec": {r["rsid"]: float(r["specificity_null_pct"]) for r in summ},
                      "log": one(folder, ".log.txt").read_text()}

    lines = [f"compare_normalisations.py  {datetime.now().isoformat(timespec='seconds')}"]
    lines.append(f"{'run':<22}{'null spread (all)':>18}{'(>=' + str(args.min_tracks_strict) + ' tracks)':>14}"
                 f"{'CNS above p95':>15}{'p':>9}")
    for name, _ in runs:
        d = data[name]
        v = np.array(list(d["rel"].values()))
        s = np.array([d["rel"][c] for c in d["cats"] if d["ntr"][c] >= args.min_tracks_strict])
        lines.append(f"{name:<22}{v.max() / v.min():>17.2f}x{s.max() / s.min():>13.2f}x"
                     f"{d['enr']['CNS']:>14.1%}{d['p']['CNS']:>9.2g}")
        spec_line = [x for x in d["log"].splitlines() if "Brain specificity" in x]
        if spec_line:
            lines.append(f"{'':<22}{spec_line[0].strip()}")
    ref = runs[-1][0]
    ids = sorted(data[ref]["spec"])
    lines.append("")
    lines.append(f"Agreement with '{ref}' on lead specificity percentiles:")
    for name, _ in runs:
        a = np.array([data[ref]["spec"][i] for i in ids])
        b = np.array([data[name]["spec"][i] for i in ids])
        sp = float(np.corrcoef(ranks(a), ranks(b))[0, 1])
        t1 = set(sorted(ids, key=lambda i: -data[ref]["spec"][i])[:10])
        t2 = set(sorted(ids, key=lambda i: -data[name]["spec"][i])[:10])
        lines.append(f"  {name:<22} Spearman {sp:.3f}; top-10 overlap {len(t1 & t2)}/10")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6})
    cats = data[runs[0][0]]["cats"]
    order = sorted(cats, key=lambda c: data[runs[0][0]]["rel"][c])
    k = len(runs)
    off = np.linspace(-0.25, 0.25, k)

    fig, ax = plt.subplots(figsize=(8, 0.33 * len(order) + 1.8))
    for j, (name, _) in enumerate(runs):
        d = data[name]
        v = np.array(list(d["rel"].values()))
        ax.scatter([d["rel"][c] for c in order], np.arange(len(order)) + off[j], s=30, color=COLS[j],
                   label=f"{name} (max/min {v.max() / v.min():.2f}x)", zorder=3)
    ax.axvline(1, color=MUTED, ls="--", lw=0.8)
    ax.set_yticks(range(len(order)), [f"{c.replace('_', ' ')} ({data[runs[0][0]]['ntr'][c]})" for c in order])
    ax.set_xlabel("null SNPs' median category size ÷ median category (1 = same as other tissues)")
    ax.set_title("Do ordinary variants look the same in every tissue after normalisation?", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    f7 = out / "fig7_null_calibration_compare.png"
    fig.savefig(f7, dpi=180)
    plt.close(fig)

    order2 = sorted(cats, key=lambda c: data[runs[-1][0]]["enr"][c])
    fig, ax = plt.subplots(figsize=(8, 0.33 * len(order2) + 1.8))
    for j, (name, _) in enumerate(runs):
        d = data[name]
        ax.scatter([100 * d["enr"][c] for c in order2], np.arange(len(order2)) + off[j], s=30, color=COLS[j],
                   label=name, zorder=3)
    ax.axvline(5, color=INK, ls="--", lw=0.8)
    ax.set_yticks(range(len(order2)), [c.replace("_", " ") for c in order2])
    ax.set_xlabel("% of SCZ leads above the null's 95th percentile in the category (dashed: 5% expected)")
    ax.set_title("In which tissues do SCZ leads exceed matched ordinary variants?", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    f8 = out / "fig8_enrichment_compare.png"
    fig.savefig(f8, dpi=180)
    plt.close(fig)

    lines += ["", f"Written: {f7}", f"Written: {f8}"]
    (out / "compare_normalisations.log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
