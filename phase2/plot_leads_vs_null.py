#!/usr/bin/env python3
"""Diagnostic 3 (Choo, Dec 4): do trait-associated variants look systematically different from the null?

Compares the 173 SCZ leads with the 518 null SNPs, before (raw |s|) and after
(quantile) normalisation. Measures per variant (definitions as in
diag_quantile_common.py):
  overall = average size over the 17 tissue categories with >= 3 tracks (each counted once)
  brain   = brain (CNS) size
  body    = average over the 13 body categories (each counted once)
  tilt    = brain vs body: log2(brain / body) on raw |s|; brain - body on quantiles

Tests, fixed before looking:
  centre:  median of leads minus median of null (raw sizes on a log10 scale, so it
           is a ratio of medians), two-sided
  tail:    share of leads above the null's 95th percentile (5% expected), one-sided;
           for tilt also the share below the null's 5th percentile (body-leaning)
  per tissue (quantile): share of leads above the null's 95th percentile in each of
           the 17 categories; and brain's share minus the average share of the
           body categories (is the excess bigger in brain than in body?), one-sided
  p-values: permutation of the lead / null labels (10,000), done two ways:
           plain, and within each of the 25 frequency x gene-distance bins
           (controls for leads being closer to genes and more common than the null)
Primary results: quantile brain tail, quantile tilt tail, and the brain-minus-body
  contrast, within-bin p. Everything else is descriptive / supporting.

Figures (results/figures/diagnostics/):
  diag3a_distributions.png  cumulative distributions, leads vs null (and the null
      reweighted to the leads' bin mix), raw and quantile, for the four measures
  diag3b_tissue_enrichment.png  share of leads above the null's 95th percentile in
      each tissue, with 95% intervals and within-bin p-values
  diag3c_bin_composition.png  where leads and null SNPs fall by gene distance and
      allele frequency
Tables: diag3_tests.tsv, diag3_tissues.tsv, diag3.log.txt

Usage (from the repo root)
  python3 phase2/plot_leads_vs_null.py
  Options: --norm-dir results/profiles/matched_quantile_shared_global --n-perm 10000
           --seed 2026 --edges phase1/data/bins_genomewide_maf05_tss.json
           --outdir results/figures/diagnostics
Requires: numpy, matplotlib; diag_quantile_common.py and tissue_profiles.py in the same folder.
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_quantile_common as dq  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID, NULLC = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#9a9a9a"


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def perm_masks(lead, bins, n, rng, within):
    """n permuted lead masks (n x N), shuffling labels overall or within each bin."""
    N = len(lead)
    out = np.empty((n, N), bool)
    if not within:
        for i in range(n):
            out[i] = lead[rng.permutation(N)]
        return out
    groups = [np.where(bins == b)[0] for b in np.unique(bins)]
    for i in range(n):
        m = lead.copy()
        for g in groups:
            m[g] = lead[g][rng.permutation(len(g))]
        out[i] = m
    return out


def stats(V, m):
    """Per column of V: median difference, share of leads above null p95, share below null p5."""
    Vl, Vn = V[m], V[~m]
    med = np.median(Vl, 0) - np.median(Vn, 0)
    up = (Vl > np.percentile(Vn, 95, axis=0)).mean(0)
    lo = (Vl < np.percentile(Vn, 5, axis=0)).mean(0)
    return med, up, lo


def main():
    ap = argparse.ArgumentParser(description="Leads vs null: are trait variants systematically different?")
    ap.add_argument("--norm-dir", default="results/profiles/matched_quantile_shared_global")
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--edges", default="phase1/data/bins_genomewide_maf05_tss.json")
    ap.add_argument("--outdir", default="results/figures/diagnostics")
    ap.add_argument("--label", default="SCZ leads",
                    help="name of the non-null set, used in figure titles. Set it when\nrunning this on another trait, or the figures say SCZ while showing something else.")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    D = dq.load(args.norm_dir)
    M = dq.measures(D)
    keys, lead, tcat, cats, summ = D["keys"], D["lead"], D["tcat"], D["cats"], D["summ"]
    bins = np.array([summ[k]["bin"] for k in keys])
    pc = [c for c in cats if (tcat == c).sum() >= 3]
    body_pc = [c for c in pc if c in D["body_cats"]]

    # ---- measures (columns of V)
    cols, V = [], []
    for tag, Mx in (("raw", D["A"]), ("quantile", D["Q"])):
        m = M["before" if tag == "raw" else "after"]
        C = dq.cat_means(Mx, tcat, pc)
        for nm, v in (("overall", C.mean(1)), ("brain", m["brain"]), ("body", m["body"]), ("tilt", m["tilt"])):
            cols.append((tag, nm))
            V.append(np.log10(v) if (tag == "raw" and nm != "tilt") else v)
    V = np.column_stack(V)
    Cq = dq.cat_means(D["Q"], tcat, pc)                  # per-tissue quantile sizes
    ib, ibody = pc.index("CNS"), [pc.index(c) for c in body_pc]

    def tissue_stats(m):
        share = (Cq[m] > np.percentile(Cq[~m], 95, axis=0)).mean(0)
        return share, share[ib] - share[ibody].mean()

    obs_med, obs_up, obs_lo = stats(V, lead)
    obs_share, obs_contrast = tissue_stats(lead)

    res = {}
    for scheme in ("plain", "within_bin"):
        masks = perm_masks(lead, bins, args.n_perm, rng, scheme == "within_bin")
        cm = cu = cl = ct = 0
        cc = 0
        for m in masks:
            med, up, lo = stats(V, m)
            cm = cm + (np.abs(med) >= np.abs(obs_med) - 1e-12)
            cu = cu + (up >= obs_up - 1e-12)
            cl = cl + (lo >= obs_lo - 1e-12)
            sh, con = tissue_stats(m)
            ct = ct + (sh >= obs_share - 1e-12)
            cc += con >= obs_contrast - 1e-12
        n = args.n_perm + 1
        res[scheme] = {"med": (cm + 1) / n, "up": (cu + 1) / n, "lo": (cl + 1) / n,
                       "tissue": (ct + 1) / n, "contrast": (cc + 1) / n}

    # bin-reweighted null (for the plots and a descriptive check of the centre)
    ub = np.unique(bins)
    lw = {b: np.mean(bins[lead] == b) for b in ub}
    nw = {b: np.mean(bins[~lead] == b) for b in ub}
    w = np.array([lw[b] / nw[b] for b in bins[~lead]])
    w = w / w.sum()

    def wmedian(x, w_):
        o = np.argsort(x)
        cw = np.cumsum(w_[o])
        return x[o][np.searchsorted(cw, 0.5)]

    nl, nn = int(lead.sum()), int((~lead).sum())
    lines = [f"plot_leads_vs_null.py  {datetime.now().isoformat(timespec='seconds')}",
             f"Run: {args.norm_dir}; leads {nl}, null {nn}; {args.n_perm} permutations per scheme (seed {args.seed})",
             f"Tissues for 'overall' and per-tissue tests: {len(pc)} categories with >= 3 tracks; "
             f"body contrast uses {len(body_pc)} of them",
             "", "A. Leads vs null, per measure. Centre = median difference (raw sizes: ratio of medians); "
             "tails: share of leads beyond the null's 95th (5th) percentile, 5% expected.",
             f"{'scale':<9}{'measure':<9}{'centre':>10}{'p plain':>9}{'p bin':>8}{'nullw':>8}"
             f"{'>p95':>7}{'p plain':>9}{'p bin':>8}{'<p5':>7}{'p plain':>9}{'p bin':>8}"]
    rows = []
    for j, (tag, nm) in enumerate(cols):
        vn = V[~lead, j]
        cen = obs_med[j]
        cen_w = np.median(V[lead, j]) - wmedian(vn, w)
        if tag == "raw" and nm != "tilt":
            cen_s, cen_ws = f"x{10 ** cen:.2f}", f"x{10 ** cen_w:.2f}"
        else:
            cen_s, cen_ws = f"{cen:+.3f}", f"{cen_w:+.3f}"
        r = {"scale": tag, "measure": nm, "centre": cen_s, "centre_vs_bin_reweighted_null": cen_ws,
             "p_centre_plain": res["plain"]["med"][j], "p_centre_within_bin": res["within_bin"]["med"][j],
             "share_above_null95": obs_up[j], "p_above_plain": res["plain"]["up"][j],
             "p_above_within_bin": res["within_bin"]["up"][j],
             "share_below_null5": obs_lo[j], "p_below_plain": res["plain"]["lo"][j],
             "p_below_within_bin": res["within_bin"]["lo"][j]}
        rows.append(r)
        lines.append(f"{tag:<9}{nm:<9}{cen_s:>10}{r['p_centre_plain']:>9.4f}{r['p_centre_within_bin']:>8.4f}{cen_ws:>8}"
                     f"{100 * obs_up[j]:>6.1f}%{r['p_above_plain']:>9.4f}{r['p_above_within_bin']:>8.4f}"
                     f"{100 * obs_lo[j]:>6.1f}%{r['p_below_plain']:>9.4f}{r['p_below_within_bin']:>8.4f}")
    lines.append("(nullw = centre vs the null reweighted to the leads' bin mix; p bin = permutation within bins; "
                 "'<p5' matters for tilt only: body-leaning)")
    with open(out / "diag3_tests.tsv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    lines += ["", "B. Per tissue (quantile): share of leads above the null's 95th percentile "
              f"(5% expected; Bonferroni threshold for {len(pc)} tissues: p < {0.05 / len(pc):.4f})"]
    trows = []
    order = np.argsort(-obs_share)
    for j in order:
        k = int(round(obs_share[j] * nl))
        lo_, hi_ = wilson(k, nl)
        trows.append({"tissue": pc[j], "n_tracks": int((tcat == pc[j]).sum()), "leads_above": k,
                      "share": obs_share[j], "ci_lo": lo_, "ci_hi": hi_,
                      "p_plain": res["plain"]["tissue"][j], "p_within_bin": res["within_bin"]["tissue"][j]})
        lines.append(f"   {pc[j]:<28}{k:>4}/{nl} = {100 * obs_share[j]:4.1f}%  (95% CI {100 * lo_:4.1f}-{100 * hi_:4.1f})"
                     f"  p plain {res['plain']['tissue'][j]:.4f}  p bin {res['within_bin']['tissue'][j]:.4f}")
    lines.append(f"   brain minus average body tissue: {100 * obs_contrast:+.1f} percentage points; "
                 f"p plain {res['plain']['contrast']:.4f}, p within bin {res['within_bin']['contrast']:.4f}")
    with open(out / "diag3_tissues.tsv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(trows[0]), delimiter="\t", lineterminator="\n")
        wr.writeheader()
        for r in trows:
            wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    lines += ["", "C. Bin composition (share of leads / share of null):"]
    for ax_ in ("D", "M"):
        parts = []
        for i in range(1, 6):
            sel = np.array([b.split("_")[0 if ax_ == "D" else 1] == f"{ax_}{i}" for b in bins])
            parts.append(f"{ax_}{i} {100 * sel[lead].mean():.0f}/{100 * sel[~lead].mean():.0f}")
        lines.append("   " + ", ".join(parts))

    # ---------------- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6})

    def ecdf(x, w_=None):
        o = np.argsort(x)
        y = np.cumsum(np.ones(len(x)) / len(x) if w_ is None else w_[o])
        return x[o], y

    # A
    names = {"overall": "overall size (17 tissues)", "brain": "brain size", "body": "body size (13 tissues)",
             "tilt": "brain vs body tilt"}
    xl = {"raw": {"overall": "log10 mean raw |s|", "brain": "log10 mean raw |s|", "body": "log10 mean raw |s|",
                  "tilt": "log2(brain / body), raw |s|"},
          "quantile": {"overall": "mean quantile (0.5 = typical)", "brain": "mean quantile",
                       "body": "mean quantile", "tilt": "brain - body, mean quantile"}}
    fig, axes = plt.subplots(4, 2, figsize=(12, 13.5))
    for j, (tag, nm) in enumerate(cols):
        ax = axes[["overall", "brain", "body", "tilt"].index(nm), 0 if tag == "raw" else 1]
        xn, yn = ecdf(V[~lead, j])
        xw, yw = ecdf(V[~lead, j], w)
        xl_, yl_ = ecdf(V[lead, j])
        ax.step(xn, yn, where="post", color=NULLC, lw=1.6, label=f"null SNPs ({nn})")
        ax.step(xw, yw, where="post", color=NULLC, lw=1.1, ls="--", label="null, reweighted to the leads' bin mix")
        ax.step(xl_, yl_, where="post", color=BLUE, lw=1.8, label=f"leads ({nl})")
        p95 = np.percentile(V[~lead, j], 95)
        ax.axvline(p95, color=INK, lw=0.8, ls=":")
        r = rows[j]
        txt = (f"centre {r['centre']} (p {r['p_centre_within_bin']:.3f})\n"
               f"above null 95th: {100 * r['share_above_null95']:.1f}% (p {r['p_above_within_bin']:.3f})")
        if nm == "tilt":
            txt += f"\nbelow null 5th: {100 * r['share_below_null5']:.1f}% (p {r['p_below_within_bin']:.3f})"
        ax.text(0.02, 0.97, txt, transform=ax.transAxes, va="top", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID))
        ax.set_title(f"{names[nm]}: {'before (raw)' if tag == 'raw' else 'after (quantile)'}", loc="left",
                     fontsize=9.5)
        ax.set_xlabel(xl[tag][nm], fontsize=8)
        ax.set_ylabel("share of variants at or below", fontsize=8)
    axes[0, 1].legend(handles=[Line2D([], [], color=BLUE, lw=1.8, label=f"leads ({nl})"),
                               Line2D([], [], color=NULLC, lw=1.6, label=f"null SNPs ({nn})"),
                               Line2D([], [], color=NULLC, lw=1.1, ls="--", label="null reweighted to leads' bin mix"),
                               Line2D([], [], color=INK, lw=0.8, ls=":", label="null's 95th percentile")],
                      frameon=False, fontsize=7.5, loc="lower right")
    fig.suptitle(f"Do {args.label} look different from ordinary variants? Cumulative distributions, before and after "
                 "normalisation\n(curve to the right = larger; p-values from permutation within frequency x "
                 "gene-distance bins)", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(out / "diag3a_distributions.png", dpi=170)
    plt.close(fig)

    # B
    fig, ax = plt.subplots(figsize=(8.5, 0.34 * len(pc) + 1.8))
    yy = np.arange(len(trows))[::-1]
    for y, r in zip(yy, trows):
        col = BLUE if r["tissue"] == "CNS" else INK
        sig = r["p_within_bin"] < 0.05 / len(pc)
        ax.plot([100 * r["ci_lo"], 100 * r["ci_hi"]], [y, y], color=col, lw=1.4)
        ax.scatter([100 * r["share"]], [y], s=34, color=col if sig else "white", edgecolor=col, lw=1.4, zorder=3)
        ax.text(100 * r["ci_hi"] + 0.4, y, f"p {r['p_within_bin']:.4f}", va="center", fontsize=7, color=MUTED)
    ax.axvline(5, color=MUTED, ls="--", lw=0.9)
    ax.set_yticks(yy, [f"{r['tissue'].replace('_', ' ')} ({r['n_tracks']})" for r in trows], fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("% of leads above the null's 95th percentile in that tissue (5% expected; bars = 95% interval)")
    ax.set_title(f"Where are {args.label} unusually large? (quantile; filled = p < {0.05 / len(pc):.4f}, "
                 f"Bonferroni for {len(pc)} tissues)\nbrain minus average body tissue: {100 * obs_contrast:+.1f} "
                 f"points (p {res['within_bin']['contrast']:.3f}); p-values: permutation within bins",
                 loc="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out / "diag3b_tissue_enrichment.png", dpi=180)
    plt.close(fig)

    # C
    try:
        E = json.loads(Path(args.edges).read_text())
        de = [0] + [e / 1000 for e in E["dist_edges_bp"]]
        dlab = [f"<{de[1]:.0f}"] + [f"{de[i]:.0f}-{de[i + 1]:.0f}" for i in range(1, 4)] + [f">{de[4]:.0f}"]
        me = [E["maf_floor"]] + E["maf_edges"]
        mlab = [f"{me[i]:.2f}-{me[i + 1]:.2f}" for i in range(4)] + [f">{me[4]:.2f}"]
        mlab[0] = f"<{me[1]:.2f}"
    except (OSError, KeyError, ValueError):
        dlab = [f"D{i}" for i in range(1, 6)]
        mlab = [f"M{i}" for i in range(1, 6)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, a_, lab, title in ((axes[0], "D", dlab, "distance to nearest gene start (kb)"),
                               (axes[1], "M", mlab, "European allele frequency (MAF)")):
        idx = 0 if a_ == "D" else 1
        sl = [np.mean([b.split("_")[idx] == f"{a_}{i}" for b in bins[lead]]) for i in range(1, 6)]
        sn = [np.mean([b.split("_")[idx] == f"{a_}{i}" for b in bins[~lead]]) for i in range(1, 6)]
        x = np.arange(5)
        ax.bar(x - 0.2, 100 * np.array(sn), 0.4, color=NULLC, label=f"null SNPs ({nn})")
        ax.bar(x + 0.2, 100 * np.array(sl), 0.4, color=BLUE, label=f"leads ({nl})")
        ax.axhline(20, color=MUTED, ls=":", lw=0.8)
        ax.set_xticks(x, lab, fontsize=8)
        ax.set_xlabel(title)
        ax.set_ylabel("% of variants")
        ax.grid(axis="x", visible=False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Leads are closer to genes and more common than the null: why the tests are also run within bins",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "diag3c_bin_composition.png", dpi=180)
    plt.close(fig)

    lines += ["", f"Written to {out}/: diag3a_distributions.png, diag3b_tissue_enrichment.png, "
              "diag3c_bin_composition.png, diag3_tests.tsv, diag3_tissues.tsv"]
    (out / "diag3.log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()