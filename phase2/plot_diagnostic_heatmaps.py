#!/usr/bin/env python3
"""Diagnostic 1 (Choo, Dec 4): heatmaps of every track's score, raw s and normalised z.

Two panels with identical rows and columns:
  left:  raw ISM score s (risk-oriented log2 fold change; red = risk allele
         opens chromatin, blue = closes)
  right: normalised z = s / R(bin, track), the matched-null ratio normalisation
         (z = +3: three times the typical ordinary-variant effect in that track)

Rows (variants), in blocks:
  1. brain-leaning leads: specificity (brain minus body mean, in z) above the
     null's 95th percentile, i.e. leads whose brain-vs-body balance exceeds
     95% of ordinary variants
  2. all other leads
  3. a random sample of null SNPs (non-associated), for reference
  Within each block, rows are sorted by specificity (most brain-leaning first).
Columns (tracks): grouped by tissue category; brain (CNS) first, then the other
  neural categories, then body categories. A thick line separates brain tracks
  from the rest.

The colour scale of each panel is symmetric and clipped at the 99th percentile
of |value| over the cells shown (the two panels are in different units).

Inputs: the track_values and snp_summary files written by matched_profiles.py
for the matched ratio run (z and the ruler R; s = z x R).

Usage (from the repo root)
  python3 phase2/plot_diagnostic_heatmaps.py
  Options: --norm-dir results/profiles/matched_ratio_shared_global  --n-null 40
           --seed 2026  --outdir results/figures/diagnostics
Output: diag1_heatmaps_raw_vs_z.png, diag1_heatmaps.log.txt

Requires: numpy, matplotlib; tissue_profiles.py in the same folder.
"""

import argparse
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tissue_profiles as tp  # noqa: E402


def one(folder, suffix):
    f = sorted(Path(folder).glob(f"*{suffix}"))
    if not f:
        sys.exit(f"No *{suffix} in {folder}: run matched_profiles.py --mode matched --transform ratio first")
    return f[0]


def main():
    ap = argparse.ArgumentParser(description="Heatmaps of raw s and normalised z, every track.")
    ap.add_argument("--norm-dir", default="results/profiles/matched_ratio_shared_global")
    ap.add_argument("--n-null", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--outdir", default="results/figures/diagnostics")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    summ = {(r["set"], r["rsid"]): r for r in tp.read_tsv(one(args.norm_dir, "_snp_summary.tsv"))}
    z, s, cat_of = defaultdict(dict), defaultdict(dict), {}
    for r in tp.read_tsv(one(args.norm_dir, "_track_values.tsv")):
        k, t = (r["set"], r["rsid"]), int(r["track_index"])
        zz = float(r["signed"])
        if not np.isfinite(zz):
            zz = 0.0
        z[k][t] = zz
        s[k][t] = zz * float(r["ruler"])
        cat_of[t] = r["tissue_category"]

    # columns: categories in tissue_profiles order (neural first), tracks by index within
    cats = sorted(set(cat_of.values()), key=lambda c: (c not in tp.NEURAL_CATS,
                  tp.NEURAL_CATS.index(c) if c in tp.NEURAL_CATS else 0, c))
    cols = [t for c in cats for t in sorted(t for t in cat_of if cat_of[t] == c)]
    ccat = [cat_of[t] for t in cols]

    # rows
    leads = [k for k in summ if k[0] != "null"]
    nulls = [k for k in summ if k[0] == "null"]
    spec = {k: float(summ[k]["specificity"]) for k in summ}
    brain_lean = sorted([k for k in leads if float(summ[k]["specificity_null_pct"]) >= 0.95], key=lambda k: -spec[k])
    other = sorted([k for k in leads if k not in set(brain_lean)], key=lambda k: -spec[k])
    nsamp = sorted([nulls[i] for i in rng.choice(len(nulls), min(args.n_null, len(nulls)), replace=False)],
                   key=lambda k: -spec[k])
    blocks = [("Brain-leaning leads", brain_lean), ("Other leads", other), ("Null SNPs (sample)", nsamp)]
    rows = [k for _, b in blocks for k in b]
    S = np.array([[s[k][t] for t in cols] for k in rows])
    Z = np.array([[z[k][t] for t in cols] for k in rows])

    # summary numbers for the log
    is_cns = np.array([c == "CNS" for c in ccat])
    is_body = np.array([c not in tp.NOT_BODY for c in ccat])
    lines = [f"plot_diagnostic_heatmaps.py  {datetime.now().isoformat(timespec='seconds')}",
             f"Normalised run: {args.norm_dir}",
             f"Rows: {len(brain_lean)} brain-leaning leads (specificity above the null's 95th pct), "
             f"{len(other)} other leads, {len(nsamp)} null SNPs (random sample, seed {args.seed})",
             f"Columns: {len(cols)} tracks; {int(is_cns.sum())} CNS, {int(is_body.sum())} body",
             "",
             f"{'block':<22}{'raw |s| CNS':>12}{'raw |s| body':>13}{'ratio':>7}{'|z| CNS':>9}{'|z| body':>10}{'ratio':>7}"]
    i0 = 0
    for name, b in blocks:
        idx = slice(i0, i0 + len(b))
        i0 += len(b)
        if not b:
            continue
        sc, sb_ = np.abs(S[idx][:, is_cns]).mean(), np.abs(S[idx][:, is_body]).mean()
        zc, zb = np.abs(Z[idx][:, is_cns]).mean(), np.abs(Z[idx][:, is_body]).mean()
        lines.append(f"{name:<22}{sc:>12.4f}{sb_:>13.4f}{sc / sb_:>7.2f}{zc:>9.3f}{zb:>10.3f}{zc / zb:>7.2f}")
    lines.append("(mean over the block's variants and tracks; ratio = CNS / body)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    h = max(8, 0.075 * len(rows) + 3)
    fig, axes = plt.subplots(1, 2, figsize=(17, h), sharey=True)
    bounds = np.cumsum([len(b) for _, b in blocks])[:-1]
    cbounds = [i for i in range(1, len(ccat)) if ccat[i] != ccat[i - 1]]
    last_cns = max(i for i, c in enumerate(ccat) if c == "CNS") + 1
    for ax, M, title, unit in ((axes[0], S, "RAW score s (log2 fold change, risk-oriented)", "s"),
                               (axes[1], Z, "NORMALISED z = s ÷ R(bin, track)", "z")):
        lim = float(np.percentile(np.abs(M), 99))
        im = ax.imshow(M, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), interpolation="nearest")
        for b in bounds:
            ax.axhline(b - 0.5, color="black", lw=1.2)
        for c in cbounds:
            ax.axvline(c - 0.5, color="#888888", lw=0.4)
        ax.axvline(last_cns - 0.5, color="black", lw=2)
        centers = []
        for c in cats:
            ii = [i for i, x in enumerate(ccat) if x == c]
            if len(ii) >= 4:                       # narrow groups stay unlabelled (listed in the footnote)
                centers.append((np.mean(ii), f"{c.replace('_', ' ')} ({len(ii)})"))
        ax.set_xticks([x for x, _ in centers], [c for _, c in centers], rotation=60, ha="right", fontsize=7)
        ax.set_title(title, loc="left", fontsize=10)
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.025, pad=0.09, aspect=40)
        cb.set_label(f"{unit} (red = risk allele opens; clipped at ±{lim:.3g}, the 99th percentile)", fontsize=7)
    ylab, yt = [], []
    for i, k in enumerate(rows):
        if i < len(brain_lean):
            g = summ[k]["nearest_gene"]
            ylab.append(f"{k[1]} {g[:12]}" if g else k[1])
            yt.append(i)
    axes[0].set_yticks(yt, ylab, fontsize=6)
    i0 = 0
    for name, b in blocks:
        if b:
            axes[1].text(len(cols) + 6, i0 + len(b) / 2, f"{name}\n(n = {len(b)})", va="center", fontsize=8,
                         rotation=270)
        i0 += len(b)
    fig.suptitle("Every track, every variant: raw s (left) vs normalised z (right).  Brain (CNS) tracks are left of "
                 "the thick line.  Rows sorted by brain-vs-body balance within each block.",
                 x=0.01, ha="left", fontsize=11)
    narrow = [f"{c.replace('_', ' ')} ({sum(1 for x in ccat if x == c)})" for c in cats
              if sum(1 for x in ccat if x == c) < 4]
    if narrow:
        fig.text(0.01, 0.003, "Unlabelled narrow column groups (left to right): "
                 + ", ".join(narrow), fontsize=7)
    fig.tight_layout(rect=(0, 0.01, 0.97, 0.98))
    f = out / "diag1_heatmaps_raw_vs_z.png"
    fig.savefig(f, dpi=170)
    plt.close(fig)
    lines += ["", f"Written: {f}"]
    (out / "diag1_heatmaps.log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
