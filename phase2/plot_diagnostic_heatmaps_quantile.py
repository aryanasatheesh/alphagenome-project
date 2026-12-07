#!/usr/bin/env python3
"""Diagnostic 1, quantile version (Dec 7): heatmaps of every track, raw s and quantile-normalised.

Two panels with identical rows and columns:
  left:  raw ISM score s (risk-oriented log2 fold change; red = risk allele
         opens chromatin, blue = closes)
  right: quantile-normalised, signed: direction of s x how far above a typical
         ordinary variant it is in that track, = sign(s) x max(0, 2q - 1), where q
         is the share of the 518 null SNPs with a smaller |s| in the same track.
         0 = at or below the null median (white); 0.5 = 75th percentile;
         0.9 = 95th percentile; 1 = larger than every null SNP.
         (q itself runs 0-1 with 0.5 typical, so an ordinary variant would be
         half-coloured everywhere; this keeps colour for what stands out.)

Rows, in blocks (definitions in diag_quantile_common.py, fixed Dec 7):
  1. brain-specific leads: brain-vs-body tilt AND brain size above the null's 95th percentile
  2. brain-leaning leads: tilt above the null's 95th percentile, brain size not
  3. all other leads
  4. a random sample of null SNPs, for reference
  Within each block, rows are sorted by tilt (most brain-leaning first).
Columns: 198 tracks grouped by tissue category; brain (CNS) first, then the other
  neural categories, then body. A thick line separates brain tracks from the rest.

Usage (from the repo root)
  python3 phase2/plot_diagnostic_heatmaps_quantile.py
  Options: --norm-dir results/profiles/matched_quantile_shared_global  --n-null 40
           --seed 2026  --outdir results/figures/diagnostics
Output: diag1q_heatmaps_raw_vs_quantile.png, diag1q_heatmaps.log.txt
Requires: numpy, matplotlib; diag_quantile_common.py and tissue_profiles.py in the same folder.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_quantile_common as dq  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Heatmaps of raw s and quantile-normalised scores, every track.")
    ap.add_argument("--norm-dir", default="results/profiles/matched_quantile_shared_global")
    ap.add_argument("--n-null", type=int, default=40)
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

    # columns: categories in order (neural first), tracks by index within
    col_idx = [j for c in cats for j in np.where(tcat == c)[0]]
    ccat = [tcat[j] for j in col_idx]

    li, ni = np.where(lead)[0], np.where(~lead)[0]
    by_tilt = lambda ids: sorted(ids, key=lambda i: -a["tilt"][i])          # noqa: E731
    spec = by_tilt([i for i in li if a["specific"][i]])
    lean = by_tilt([i for i in li if a["leaning"][i] and not a["specific"][i]])
    other = by_tilt([i for i in li if not a["leaning"][i]])
    nsamp = by_tilt(list(rng.choice(ni, min(args.n_null, len(ni)), replace=False)))
    blocks = [("Brain-specific leads", spec), ("Brain-leaning leads (tilt only)", lean),
              ("Other leads", other), ("Null SNPs (sample)", nsamp)]
    rows = [i for _, b in blocks for i in b]
    S = D["S"][np.ix_(rows, col_idx)]
    V = (D["SIGN"] * np.maximum(0, 2 * D["Q"] - 1))[np.ix_(rows, col_idx)]

    is_cns = np.array([c == "CNS" for c in ccat])
    lines = [f"plot_diagnostic_heatmaps_quantile.py  {datetime.now().isoformat(timespec='seconds')}",
             f"Run: {args.norm_dir}",
             "Rows: " + ", ".join(f"{n} {len(b)}" for n, b in blocks) + f" (null sample: seed {args.seed})",
             f"Columns: {len(col_idx)} tracks; {int(is_cns.sum())} brain (CNS)",
             "", "Block averages (body = the 13 body categories, each counted once):",
             f"{'block':<34}{'raw |s| brain':>14}{'raw |s| body':>13}{'ratio':>7}{'quantile brain':>16}"
             f"{'quantile body':>15}{'diff':>7}"]
    for name, b in blocks:
        if not b:
            continue
        b = np.array(b)
        rb, rbo = M["before"]["brain"][b].mean(), M["before"]["body"][b].mean()
        qb, qbo = a["brain"][b].mean(), a["body"][b].mean()
        lines.append(f"{name:<34}{rb:>14.4f}{rbo:>13.4f}{rb / rbo:>7.2f}{qb:>16.3f}{qbo:>15.3f}{qb - qbo:>+7.3f}")
    lines.append("(raw: mean |s|; quantile: mean q, 0.5 = typical ordinary variant)")
    nodir = [keys[i][1] for i in rows if not lead[i] and np.all(D["SIGN"][i] == 0)]
    if nodir:
        lines.append(f"Null SNPs shown without a risk direction (GWAS effect 0; drawn as 0): {', '.join(nodir)}")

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
    slim = float(np.percentile(np.abs(S), 99))
    for ax, Mx, lim, title, cbl in (
            (axes[0], S, slim, "RAW score s (log2 fold change, risk-oriented)",
             f"s (red = risk allele opens; clipped at ±{slim:.3g}, the 99th percentile)"),
            (axes[1], V, 1.0, "QUANTILE-NORMALISED: how far above a typical ordinary variant, in that track",
             "sign(s) × max(0, 2q − 1): 0 = at or below the null median; 0.9 = null 95th percentile; "
             "1 = above every null SNP")):
        im = ax.imshow(Mx, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), interpolation="nearest")
        for b_ in bounds:
            ax.axhline(b_ - 0.5, color="black", lw=1.2)
        for c in cbounds:
            ax.axvline(c - 0.5, color="#888888", lw=0.4)
        ax.axvline(last_cns - 0.5, color="black", lw=2)
        centers = []
        for c in cats:
            ii = [i for i, x in enumerate(ccat) if x == c]
            if len(ii) >= 4:
                centers.append((np.mean(ii), f"{c.replace('_', ' ')} ({len(ii)})"))
        ax.set_xticks([x for x, _ in centers], [c for _, c in centers], rotation=60, ha="right", fontsize=7)
        ax.set_title(title, loc="left", fontsize=10)
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.025, pad=0.09, aspect=40)
        cb.set_label(cbl, fontsize=7)
    n_lab = len(spec) + len(lean)
    ylab = []
    for i in rows[:n_lab]:
        g = summ[keys[i]].get("nearest_gene", "")
        ylab.append(f"{keys[i][1]} {g[:12]}" if g else keys[i][1])
    axes[0].set_yticks(range(n_lab), ylab, fontsize=6)
    i0 = 0
    short = {"Brain-specific leads": "brain-specific", "Brain-leaning leads (tilt only)": "brain-leaning\n(tilt only)"}
    for name, b in blocks:
        if b:
            if len(b) >= 25:
                axes[1].text(len(col_idx) + 6, i0 + len(b) / 2, f"{name}\n(n = {len(b)})", va="center", fontsize=8,
                             rotation=270)
            else:                                   # small blocks: horizontal, so they don't collide
                axes[1].text(len(col_idx) + 4, i0 + len(b) / 2, f"{short.get(name, name)} (n = {len(b)})",
                             va="center", ha="left", fontsize=7)
        i0 += len(b)
    fig.suptitle("Every track, every variant: raw s (left) vs quantile-normalised (right).  Brain (CNS) tracks are "
                 "left of the thick line.  Rows sorted by brain-vs-body tilt within each block.",
                 x=0.01, ha="left", fontsize=11)
    narrow = [f"{c.replace('_', ' ')} ({sum(1 for x in ccat if x == c)})" for c in cats
              if sum(1 for x in ccat if x == c) < 4]
    if narrow:
        fig.text(0.01, 0.003, "Unlabelled narrow column groups (left to right): " + ", ".join(narrow), fontsize=7)
    fig.tight_layout(rect=(0, 0.01, 0.93, 0.98))
    f = out / "diag1q_heatmaps_raw_vs_quantile.png"
    fig.savefig(f, dpi=170)
    plt.close(fig)
    lines += ["", f"Written: {f}"]
    (out / "diag1q_heatmaps.log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
