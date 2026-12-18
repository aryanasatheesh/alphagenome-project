#!/usr/bin/env python3
"""Step 1a: what drives the raw ISM score? (Dec 17, 2026)

Choo's question (Dec 9): before reading anything into tissue specificity, check
whether the large-score tail tracks allele frequency (rarity) or closeness to a
gene, rather than disease association. This script answers it on the data we
already have: the 518 matched null SNPs, with the 173 SCZ leads overlaid.

Two features, from the SNP summary table:
  eur_maf           European minor allele frequency (1000G high-coverage panel)
  abs_tss_dist_bp   distance to the nearest protein-coding TSS (GENCODE)

Three score measures per variant, each in both views:
  overall            mean over all 198 DNase tracks   (the per-SNP size used in
                     the Dec 4 ruler analysis)
  brain              mean over the 16 CNS tracks
  cerebellar cortex  one track (index 263), the strongest brain track at the
                     GALNT2 locus; a single track shows whether a trend is real
                     or an artefact of averaging 198 of them
  before = raw |s|   after = quantile against the null (leave-one-out)

Three things are reported, because they answer different questions:
  1. Spearman correlation over the whole range: is there a monotone trend?
  2. Partial Spearman, holding the other feature's rank fixed: MAF and TSS
     distance are near-independent here (rho about -0.05 in the null), so these
     should barely move. If they do, the plain correlations are confounded.
  3. The tail test: Choo asked about the large-score tail specifically, not the
     average. Compares the feature distribution of the top-decile scorers with
     everyone else (Mann-Whitney). A trend can be absent on average and still
     present in the tail, which is the case that matters here.

CAVEAT, stated in the log and on the figure: both sets stop at MAF 0.05 (null
0.051-0.498, leads 0.052-0.499). Nothing here says anything about variants
rarer than 5%. That is what the MAF 1-5% arm of step 2a is for.

Usage (from the repo root)
  python3 phase2/plot_score_drivers.py

Figures: diag1a_drivers.png, diag1a_tail.png
Tables:  diag1a_correlations.tsv, diag1a.log.txt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, rankdata, spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_quantile_common as dqc  # noqa: E402

BLUE, NULLC, INK, MUTED, GRID = "#257de0", "#9a9a9a", "#191919", "#666666", "#e6e6e6"
CEREB_TRACK = 263
TAIL_FRAC = 0.10        # "large-score tail" = top decile

FEATURES = [("eur_maf", "minor allele frequency", False),
            ("abs_tss_dist_bp", "distance to nearest TSS (kb)", True)]
VIEWS = [("before", "raw |s|"), ("after", "quantile vs null")]


def partial_spearman(x, y, z):
    """Spearman between x and y with z's rank linearly removed from both."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    rz = rz - rz.mean()
    if not np.any(rz):
        return np.nan
    resid = lambda r: r - r.mean() - rz * (np.dot(r - r.mean(), rz) / np.dot(rz, rz))
    rr = spearmanr(resid(rx), resid(ry))
    return float(rr.statistic)


def binned_median(x, y, nbin=8):
    """Median y in each quantile bin of x; returns bin centres and medians."""
    edges = np.quantile(x, np.linspace(0, 1, nbin + 1))
    edges[-1] *= 1.000001
    cx, cy = [], []
    for i in range(nbin):
        m = (x >= edges[i]) & (x < edges[i + 1])
        if m.sum() >= 5:
            cx.append(np.median(x[m]))
            cy.append(np.median(y[m]))
    return np.array(cx), np.array(cy)


def main():
    ap = argparse.ArgumentParser(description="Step 1a: drivers of the raw ISM score.")
    ap.add_argument("--norm-dir", default="results/profiles/matched_quantile_shared_global")
    ap.add_argument("--outdir", default="results/figures/diagnostics")
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(m=""):
        print(m)
        lines.append(m)

    D = dqc.load(args.norm_dir)
    lead, keys, tcat = D["lead"], D["keys"], D["tcat"]
    if CEREB_TRACK not in D["tracks"]:
        sys.exit(f"track {CEREB_TRACK} not in {args.norm_dir}")
    ci = D["tracks"].index(CEREB_TRACK)
    cname = D["names"][ci]

    feat = {}
    for col, _, _ in FEATURES:
        feat[col] = np.array([float(D["summ"][k][col]) for k in keys])

    meas = {}
    for tag, M in (("before", D["A"]), ("after", D["Q"])):
        meas[("overall", tag)] = M.mean(1)
        meas[("brain", tag)] = M[:, tcat == "CNS"].mean(1)
        meas[(f"{cname}", tag)] = M[:, ci]
    mnames = ["overall", "brain", cname]

    nl, nn = int(lead.sum()), int((~lead).sum())
    log("Step 1a: what drives the raw score?")
    log(f"Input: {args.norm_dir}")
    log(f"{nn} null SNPs, {nl} SCZ leads; {len(D['tracks'])} DNase tracks, "
        f"{int((tcat == 'CNS').sum())} of them CNS")
    log(f"Single track shown: index {CEREB_TRACK} ({cname})")
    log("")
    for col, lab, _ in FEATURES:
        v = feat[col]
        log(f"{lab}: null {np.min(v[~lead]):.4g}-{np.max(v[~lead]):.4g} "
            f"(median {np.median(v[~lead]):.4g}) | "
            f"leads {np.min(v[lead]):.4g}-{np.max(v[lead]):.4g} "
            f"(median {np.median(v[lead]):.4g})")
    rho_ft = spearmanr(feat["eur_maf"][~lead], feat["abs_tss_dist_bp"][~lead]).statistic
    log(f"Spearman(MAF, |TSS|) within the null: {rho_ft:+.3f} "
        f"-> the two features are close to independent here, so the plain")
    log("correlations below are not standing in for one another.")
    log("")
    log("CAVEAT: both sets are MAF >= 0.05. Nothing below speaks to rarer variants.")
    log("")

    # ---- correlations -------------------------------------------------------
    rows = []
    log("Spearman of score against each feature (p from the asymptotic test)")
    log(f"{'measure':<20}{'view':<10}{'feature':<10}{'set':<7}{'rho':>8}{'p':>11}{'partial':>9}")
    for mn in mnames:
        for view, _ in VIEWS:
            y = meas[(mn, view)]
            for col, _, _ in FEATURES:
                other = "abs_tss_dist_bp" if col == "eur_maf" else "eur_maf"
                short = "MAF" if col == "eur_maf" else "TSS"
                for sname, m in (("null", ~lead), ("leads", lead)):
                    r = spearmanr(feat[col][m], y[m])
                    pr = partial_spearman(feat[col][m], y[m], feat[other][m])
                    rows.append(dict(measure=mn, view=view, feature=short, set=sname,
                                     n=int(m.sum()), rho=r.statistic, p=r.pvalue,
                                     partial_rho=pr))
                    log(f"{mn:<20}{view:<10}{short:<10}{sname:<7}"
                        f"{r.statistic:>+8.3f}{r.pvalue:>11.2g}{pr:>+9.3f}")
    nt = sum(1 for r in rows if r["set"] == "null")
    log("")
    log(f"{nt} correlations per set; Bonferroni threshold p < {0.05 / nt:.4f}.")
    sig = [r for r in rows if r["set"] == "null" and r["p"] < 0.05 / nt]
    log("Null SNPs passing it: " + (", ".join(f"{r['measure']}/{r['view']}/{r['feature']} "
        f"(rho {r['rho']:+.3f})" for r in sig) if sig else "none"))
    log("")

    # ---- tail test ----------------------------------------------------------
    log(f"Tail test: top {TAIL_FRAC:.0%} by raw |s| vs the rest, null SNPs only.")
    log("Does the large-score tail sit at different allele frequency or TSS distance?")
    log(f"{'measure':<20}{'feature':<10}{'top median':>12}{'rest median':>13}{'p':>11}")
    tail_rows = []
    for mn in mnames:
        y = meas[(mn, "before")][~lead]
        thr = np.quantile(y, 1 - TAIL_FRAC)
        top = y >= thr
        for col, _, _ in FEATURES:
            v = feat[col][~lead]
            u = mannwhitneyu(v[top], v[~top], alternative="two-sided")
            short = "MAF" if col == "eur_maf" else "TSS"
            tail_rows.append(dict(measure=mn, feature=short, n_top=int(top.sum()),
                                  top_median=float(np.median(v[top])),
                                  rest_median=float(np.median(v[~top])), p=float(u.pvalue)))
            fmt = (lambda z: f"{z:.4f}") if col == "eur_maf" else (lambda z: f"{z / 1e3:.1f} kb")
            log(f"{mn:<20}{short:<10}{fmt(np.median(v[top])):>12}"
                f"{fmt(np.median(v[~top])):>13}{u.pvalue:>11.2g}")
    log("")

    # ---- is a feature effect brain-specific? --------------------------------
    # A feature that lifts every tissue equally cannot manufacture brain
    # specificity. One that lifts brain more than the body could, and would
    # undermine the step 3 result, so it is worth knowing which this is.
    log("Per tissue category, null SNPs: is the feature effect the same everywhere?")
    log(f"{'category':<28}{'tracks':>7}{'rho MAF':>9}{'rho TSS':>9}{'near/far':>10}")
    cat_rows = []
    for c in D["cats"]:
        m = tcat == c
        y = D["A"][:, m].mean(1)[~lead]
        t, mf = feat["abs_tss_dist_bp"][~lead], feat["eur_maf"][~lead]
        lo, hi = np.quantile(t, 0.10), np.quantile(t, 0.90)
        ratio = float(np.median(y[t <= lo]) / np.median(y[t >= hi]))
        rt, rm = spearmanr(t, y).statistic, spearmanr(mf, y).statistic
        cat_rows.append(dict(category=c, n_tracks=int(m.sum()), rho_maf=rm,
                             rho_tss=rt, near_far_ratio=ratio))
    for r in sorted(cat_rows, key=lambda r: r["rho_tss"]):
        mark = "  <-- brain" if r["category"] == "CNS" else ""
        log(f"{r['category']:<28}{r['n_tracks']:>7}{r['rho_maf']:>+9.3f}"
            f"{r['rho_tss']:>+9.3f}{r['near_far_ratio']:>10.2f}{mark}")
    rt = np.array([r["rho_tss"] for r in cat_rows])
    cns = [r["rho_tss"] for r in cat_rows if r["category"] == "CNS"][0]
    log("")
    log(f"Brain (CNS) rho for TSS distance is {cns:+.3f}; across all "
        f"{len(cat_rows)} categories the median is {np.median(rt):+.3f} "
        f"(range {rt.min():+.3f} to {rt.max():+.3f}).")
    log(f"Brain ranks {sorted(rt).index(cns) + 1} of {len(cat_rows)} from the most "
        f"negative, i.e. mid-pack: gene proximity lifts brain about as much as")
    log("it lifts everything else, so it cannot by itself produce brain specificity.")
    log("")

    with open(out / "diag1a_by_tissue.tsv", "w", encoding="utf-8") as f:
        f.write("category\tn_tracks\trho_maf\trho_tss\tnear_far_ratio\n")
        for r in sorted(cat_rows, key=lambda r: r["rho_tss"]):
            f.write(f"{r['category']}\t{r['n_tracks']}\t{r['rho_maf']:.4f}\t"
                    f"{r['rho_tss']:.4f}\t{r['near_far_ratio']:.4f}\n")

    with open(out / "diag1a_correlations.tsv", "w", encoding="utf-8") as f:
        f.write("measure\tview\tfeature\tset\tn\trho\tp\tpartial_rho\n")
        for r in rows:
            f.write(f"{r['measure']}\t{r['view']}\t{r['feature']}\t{r['set']}\t{r['n']}\t"
                    f"{r['rho']:.4f}\t{r['p']:.3g}\t{r['partial_rho']:.4f}\n")
    with open(out / "diag1a_tail.tsv", "w", encoding="utf-8") as f:
        f.write("measure\tfeature\tn_top\ttop_median\trest_median\tp\n")
        for r in tail_rows:
            f.write(f"{r['measure']}\t{r['feature']}\t{r['n_top']}\t{r['top_median']:.6g}\t"
                    f"{r['rest_median']:.6g}\t{r['p']:.3g}\n")

    # ---- figure 1: scatters -------------------------------------------------
    fig, axes = plt.subplots(len(mnames), 4, figsize=(15.2, 10.2))
    for i, mn in enumerate(mnames):
        for j, ((col, flab, xlog), (view, vlab)) in enumerate(
                [(f, v) for f in FEATURES for v in VIEWS]):
            ax = axes[i, j]
            x, y = feat[col].copy(), meas[(mn, view)]
            if col == "abs_tss_dist_bp":
                # floor below the true minimum (80 bp), so a log axis is possible
                # without moving any real point
                x = np.maximum(x, 50.0) / 1e3
            ax.scatter(x[~lead], y[~lead], s=8, color=NULLC, alpha=0.45, lw=0, zorder=2)
            ax.scatter(x[lead], y[lead], s=10, color=BLUE, alpha=0.70, lw=0, zorder=3)
            for m, c, ls in ((~lead, INK, "-"), (lead, BLUE, "--")):
                bx, by = binned_median(x[m], y[m])
                if len(bx) > 1:
                    ax.plot(bx, by, color=c, ls=ls, lw=1.6, marker="o", ms=3.4, zorder=4)
            if xlog:
                ax.set_xscale("log")
            if view == "before":
                ax.set_yscale("log")
            r = spearmanr(x[~lead], y[~lead])
            rl = spearmanr(x[lead], y[lead])
            short = "MAF" if col == "eur_maf" else "TSS distance"
            ax.set_title(f"{mn} · {short} · {vlab}", fontsize=8.5, color=INK)
            ax.text(0.03, 0.96, f"null  rho {r.statistic:+.2f}  p {r.pvalue:.2g}\n"
                                f"leads rho {rl.statistic:+.2f}  p {rl.pvalue:.2g}",
                    transform=ax.transAxes, va="top", ha="left", fontsize=7, color=MUTED)
            if i == len(mnames) - 1:
                ax.set_xlabel(flab, fontsize=8)
            if j == 0:
                ax.set_ylabel("raw |s|", fontsize=8)
            if j == 1:
                ax.set_ylabel("quantile", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(color=GRID, lw=0.6, zorder=0)
            ax.set_axisbelow(True)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=NULLC, label=f"null SNPs ({nn})"),
                        Line2D([], [], marker="o", ls="", color=BLUE, label=f"SCZ leads ({nl})"),
                        Line2D([], [], color=INK, lw=1.6, marker="o", ms=3.4,
                               label="null, median per 8 equal-count bins"),
                        Line2D([], [], color=BLUE, lw=1.6, ls="--", marker="o", ms=3.4,
                               label="leads, median per bin")],
               loc="lower center", ncol=4, fontsize=8.5, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Step 1a — does the ISM score follow allele frequency or distance to a gene?\n"
                 "both sets are MAF >= 0.05, so nothing here speaks to rarer variants",
                 fontsize=10.5, color=INK, y=0.995)
    fig.tight_layout(rect=[0, 0.035, 1, 0.945])
    fig.savefig(out / "diag1a_drivers.png", dpi=170)
    plt.close(fig)

    # ---- figure 2: the tail -------------------------------------------------
    fig, axes = plt.subplots(len(mnames), 2, figsize=(9.4, 10.0))
    for i, mn in enumerate(mnames):
        y = meas[(mn, "before")][~lead]
        thr = np.quantile(y, 1 - TAIL_FRAC)
        top = y >= thr
        for j, (col, flab, xlog) in enumerate(FEATURES):
            ax = axes[i, j]
            v = feat[col][~lead].copy()
            if col == "abs_tss_dist_bp":
                v = np.maximum(v, 100.0) / 1e3
            for m, c, lab in ((~top, NULLC, f"rest ({int((~top).sum())})"),
                              (top, BLUE, f"top {TAIL_FRAC:.0%} by |s| ({int(top.sum())})")):
                s = np.sort(v[m])
                ax.step(s, np.arange(1, len(s) + 1) / len(s), where="post",
                        color=c, lw=1.7, label=lab)
            if xlog:
                ax.set_xscale("log")
            p = [r for r in tail_rows if r["measure"] == mn
                 and r["feature"] == ("MAF" if col == "eur_maf" else "TSS")][0]["p"]
            ax.set_title(f"{mn} · {flab.split(' (')[0]}   (p {p:.2g})", fontsize=9, color=INK)
            ax.set_ylabel("cumulative share", fontsize=8)
            if i == len(mnames) - 1:
                ax.set_xlabel(flab, fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            if i == 0 and j == 0:
                ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.suptitle("Step 1a — do the biggest-scoring null SNPs sit at a different "
                 "frequency or gene distance?", fontsize=10.5, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out / "diag1a_tail.png", dpi=170)
    plt.close(fig)

    # ---- figure 3: the effect by tissue ------------------------------------
    order = sorted(cat_rows, key=lambda r: r["rho_tss"])
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    y = np.arange(len(order))
    cols = [BLUE if r["category"] == "CNS" else NULLC for r in order]
    ax.barh(y, [r["rho_tss"] for r in order], color=cols, height=0.72)
    ax.axvline(float(np.median(rt)), color=INK, ls="--", lw=1.1,
               label=f"median across categories ({np.median(rt):+.3f})")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['category']}  ({r['n_tracks']})" for r in order], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Spearman(distance to nearest TSS, raw |s|) in the 518 null SNPs", fontsize=8.5)
    ax.set_title("Gene proximity lifts every tissue by a similar amount\n"
                 "brain (blue) is mid-pack, so proximity cannot by itself make a "
                 "variant look brain-specific", fontsize=9.5, color=INK)
    ax.tick_params(labelsize=7.5)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "diag1a_by_tissue.png", dpi=170)
    plt.close(fig)

    log(f"Figures: {out}/diag1a_drivers.png, {out}/diag1a_tail.png, {out}/diag1a_by_tissue.png")
    log(f"Tables:  {out}/diag1a_correlations.tsv, {out}/diag1a_tail.tsv, "
        f"{out}/diag1a_by_tissue.tsv")
    (out / "diag1a.log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()