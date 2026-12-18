#!/usr/bin/env python3
"""Step 1b: raw score distributions by group, and the rarity question (Dec 17, 2026)

Two things Choo asked for on Dec 9, now answerable with the step 2a/2b runs.

1. "Keep matched controls and truly random SNPs distinct." Every "null" in our
   figures so far is the bin-matched set: common (MAF >= 5%), spread over the
   25 MAF x TSS bins. This adds the genuinely random draw and shows the two
   apart, on one brain track and one body track, raw and quantile.

2. "Check whether the large-score tail tracks MAF." Step 1a answered this
   between MAF 5% and 50% and found nothing. The MAF 1-5% arm now takes the
   range down to 1%, the floor of the candidate pool itself.

Groups
  SCZ leads        lead        173   MAF >= 0.05
  matched null     null        518   MAF >= 0.05, spread over the bins
  truly random     random200   200   MAF >= 0.01, no bin spreading
  rare 1-5%        rare150     150   MAF 0.01-0.05, a targeted fill
  T1D leads        t1d20+t1d59  79   a second disease, for scale

Why it reads normalised profiles rather than recomputing
  Each null SNP is normalised leaving itself out of its own ruler, so within one
  track the null carries ~170 distinct rulers. Ranking raw |s| is therefore NOT
  equivalent to the pipeline's quantile, and a hand-rolled version disagreed by
  up to 6e-3. So every set is put through matched_profiles.py first and this
  script only reads the result. The numbers are the pipeline's by construction.

  Running t1d20 and t1d59 as two sets is equivalent to running them as one: a
  variant's quantile depends only on its own scores and the null.

Pooling for the rarity test: matched null, truly random and rare all come from
the same 20k candidate pool under the same filters (PGC3 p > 0.5, > 1 Mb from
any lead, outside the MHC, INFO >= 0.9), differing only in the MAF window drawn
from. Pooling them to measure a MAF-score relationship is therefore legitimate,
and the draws are drawn in separate colours so that is visible. They are not
pooled for anything else: the rare arm is a targeted fill, not a random sample,
and must never be used as a null.

Track choice, by rule rather than by eye
  brain  index 263, cerebellar cortex (as in step 1a)
  body   the non-neural track whose median |s| over the matched null is closest
         to the median of all non-neural tracks: the most ordinary body track

Prerequisites (see RUN_step1b for the exact commands): the long table must
include every set, and each new set must have been through matched_profiles.py.

Usage (from the repo root)
  python3 phase2/plot_group_comparison.py
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, mannwhitneyu, spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_quantile_common as dqc  # noqa: E402

BLUE, ORANGE, AQUA, PURPLE = "#257de0", "#f47230", "#00b894", "#8e5bd6"
NULLC, INK, MUTED, GRID = "#9a9a9a", "#191919", "#666666", "#e6e6e6"

BRAIN_TRACK = 263
NEURAL_CATS = {"CNS", "CNS_non_neural", "PNS_neural_crest",
               "neural_stem_cell_derived", "eye_retina"}
# label, profile subdirectory names, colour, drawn from the candidate pool?
GROUPS = [
    ("SCZ leads", ["matched_quantile_shared_global"], BLUE, False),
    ("truly random (MAF>=1%)", ["random200_quantile_shared_global"], AQUA, True),
    ("rare 1-5%", ["rare150_quantile_shared_global"], PURPLE, True),
    ("T1D leads", ["t1d20_quantile_shared_global",
                   "t1d59_quantile_shared_global"], ORANGE, False),
]
NULL_LABEL = "matched null (MAF>=5%)"


def ecdf(ax, v, color, label, lw=1.7):
    s = np.sort(v)
    ax.step(s, np.arange(1, len(s) + 1) / len(s), where="post",
            color=color, lw=lw, label=label)


def main():
    ap = argparse.ArgumentParser(description="Step 1b: group distributions and rarity.")
    ap.add_argument("--profiles-dir", default="results/profiles",
                    help="directory holding one normalised run per set")
    ap.add_argument("--categories", default="phase2/metadata/track_categories.tsv")
    ap.add_argument("--outdir", default="results/figures/diagnostics")
    ap.add_argument("--splits", type=int, default=2000,
                    help="random splits of the null used to calibrate the control test")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(m=""):
        print(m)
        lines.append(m)

    base = Path(args.profiles_dir)
    groups = [(lab, [str(base / d) for d in ds], c, p) for lab, ds, c, p in GROUPS]
    for _, ds, _, _ in groups:
        for d in ds:
            if not Path(d).exists():
                sys.exit(f"missing profiles dir {d} -- see the run guide")

    main_dir = str(base / "matched_quantile_shared_global")
    main_D = dqc.load(main_dir)
    tracks = main_D["tracks"]
    tcat = main_D["tcat"]

    A = {NULL_LABEL: main_D["A"][~main_D["lead"]]}
    Q = {NULL_LABEL: main_D["Q"][~main_D["lead"]]}
    F = {NULL_LABEL: [main_D["summ"][k] for k, m in zip(main_D["keys"], ~main_D["lead"]) if m]}
    order = [NULL_LABEL]
    colour = {NULL_LABEL: NULLC}
    from_pool = {NULL_LABEL: True}

    for label, dirs, col, pool in groups:
        As, Qs, Fs = [], [], []
        for d in dirs:
            D = dqc.load(d)
            if D["tracks"] != tracks:
                sys.exit(f"{d} has a different track set from {main_dir}")
            m = D["lead"]
            As.append(D["A"][m])
            Qs.append(D["Q"][m])
            Fs += [D["summ"][k] for k, mk in zip(D["keys"], m) if mk]
        A[label] = np.vstack(As)
        Q[label] = np.vstack(Qs)
        F[label] = Fs
        order.append(label)
        colour[label] = col
        from_pool[label] = pool

    log("Step 1b: group distributions and the rarity question")
    log(f"Reference null and SCZ leads: {main_dir}")
    log(f"{len(tracks)} main DNase tracks, {int((tcat == 'CNS').sum())} of them CNS")
    for lab in order:
        log(f"  {lab:<26}{len(A[lab]):>5}")
    log("")

    # ---- body track by rule -------------------------------------------------
    nullA = A[NULL_LABEL]
    bi = tracks.index(BRAIN_TRACK)
    body_js = [j for j in range(len(tracks)) if tcat[j] not in NEURAL_CATS]
    med = {j: float(np.median(nullA[:, j])) for j in body_js}
    target = float(np.median(list(med.values())))
    bj = min(med, key=lambda j: abs(med[j] - target))
    names = main_D["names"]
    log(f"Brain track: {BRAIN_TRACK} ({names[bi]}), null median |s| "
        f"{np.median(nullA[:, bi]):.4f}")
    log(f"Body track by rule: {tracks[bj]} ({names[bj]}), null median |s| "
        f"{med[bj]:.4f}; median over {len(body_js)} non-neural tracks {target:.4f}")
    log("")

    # ---- group summaries ----------------------------------------------------
    log("Median by group")
    log(f"{'group':<26}{'n':>5}{'overall |s|':>13}{'brain |s|':>11}{'body |s|':>10}"
        f"{'brain q':>9}{'body q':>8}")
    summ = {}
    for lab in order:
        summ[lab] = dict(n=len(A[lab]),
                         overall=float(np.median(A[lab].mean(1))),
                         brain=float(np.median(A[lab][:, bi])),
                         body=float(np.median(A[lab][:, bj])),
                         brain_q=float(np.median(Q[lab][:, bi])),
                         body_q=float(np.median(Q[lab][:, bj])))
        s = summ[lab]
        log(f"{lab:<26}{s['n']:>5}{s['overall']:>13.4f}{s['brain']:>11.4f}"
            f"{s['body']:>10.4f}{s['brain_q']:>9.3f}{s['body_q']:>8.3f}")
    log("")

    log("Against the matched null (Mann-Whitney, two-sided, raw |s|)")
    log(f"{'group':<26}{'overall p':>12}{'brain p':>11}{'body p':>10}")
    tests = []
    for lab in order[1:]:
        ps = {}
        for tag, j in (("overall", None), ("brain", bi), ("body", bj)):
            a = A[lab].mean(1) if j is None else A[lab][:, j]
            b = nullA.mean(1) if j is None else nullA[:, j]
            ps[tag] = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
        tests.append(dict(group=lab, **ps))
        log(f"{lab:<26}{ps['overall']:>12.3g}{ps['brain']:>11.3g}{ps['body']:>10.3g}")
    log("")

    # ---- brain excess by group: is it specific to SCZ? ----------------------
    # Step 3 found 10.4% of SCZ leads above the null's 95th percentile for brain
    # size. If a disease with no brain biology shows the same excess, then the
    # excess belongs to GWAS lead variants in general, not to schizophrenia.
    # T1D is the test: its tissues are pancreatic islet and immune, not brain.
    body_cats = [c for c in main_D["cats"] if c not in NEURAL_CATS]
    cns_mask = tcat == "CNS"

    def brain_tilt(Qm):
        brain = Qm[:, cns_mask].mean(1)
        body = np.mean([Qm[:, tcat == c].mean(1) for c in body_cats], axis=0)
        return brain, brain - body

    nb, nt = brain_tilt(Q[NULL_LABEL])
    thr_b, thr_t = np.quantile(nb, 0.95), np.quantile(nt, 0.95)
    log("Brain excess by group, using the category-level measures of step 3")
    log(f"Null 95th percentile: brain size {thr_b:.3f}, tilt {thr_t:.3f}")
    log(f"{'group':<26}{'n':>5}{'brain med':>11}{'% over 95th':>13}{'binom p':>10}"
        f"{'% tilt over':>13}")
    brows = []
    for lab in order:
        b, t = brain_tilt(Q[lab])
        k, n = int((b > thr_b).sum()), len(b)
        pb = float(binomtest(k, n, 0.05, alternative="greater").pvalue) if n else float("nan")
        brows.append(dict(group=lab, n=n, brain_median=float(np.median(b)),
                          over_95=k / n, binom_p=pb,
                          tilt_over_95=float(np.mean(t > thr_t))))
        log(f"{lab:<26}{n:>5}{np.median(b):>11.3f}{k / n:>12.1%}{pb:>10.3g}"
            f"{np.mean(t > thr_t):>12.1%}")
    log("")
    with open(out / "diag1b_brain_excess.tsv", "w", encoding="utf-8") as f:
        f.write("group\tn\tbrain_median\tfrac_over_95\tbinom_p\tfrac_tilt_over_95\n")
        for d in brows:
            f.write(f"{d['group']}\t{d['n']}\t{d['brain_median']:.4f}\t{d['over_95']:.4f}"
                    f"\t{d['binom_p']:.3g}\t{d['tilt_over_95']:.4f}\n")

    # ---- per-tissue excess: does each disease find its own tissue? ----------
    # The strongest available test of whether the pipeline works at all. T1D is
    # autoimmune, so if the method is sound its leads should stand out in immune
    # tracks, a tissue nobody tuned anything towards.
    cats3 = [c for c in main_D["cats"] if int((tcat == c).sum()) >= 3]
    cthr = {c: float(np.quantile(Q[NULL_LABEL][:, tcat == c].mean(1), 0.95))
            for c in cats3}
    log("Share of each group above the null's 95th percentile, per tissue "
        f"(expected 5%; {len(cats3)} categories with >= 3 tracks)")
    show = [l for l in order if l in ("SCZ leads", "T1D leads")] + [NULL_LABEL]
    log(f"{'category':<28}{'tracks':>7}" + "".join(f"{l.split(' (')[0]:>16}" for l in show))
    crows = []
    for c in cats3:
        rec = {"category": c, "n_tracks": int((tcat == c).sum())}
        for lab in show:
            v = Q[lab][:, tcat == c].mean(1)
            k, n = int((v > cthr[c]).sum()), len(v)
            rec[lab] = k / n
            rec[f"{lab} p"] = float(binomtest(k, n, 0.05, alternative="greater").pvalue)
        crows.append(rec)
    for rec in sorted(crows, key=lambda r: -r.get("T1D leads", 0)):
        log(f"{rec['category']:<28}{rec['n_tracks']:>7}"
            + "".join(f"{rec[l]:>15.1%} " for l in show))
    log("")
    log(f"Bonferroni threshold over {len(cats3)} categories: p < {0.05 / len(cats3):.4f}")
    log("These are binomial tests against a fixed 5%, which is not the same test as")
    log("step 3's within-bin permutation: it ignores the null's own sampling")
    log("variability and the correlation between tracks, so it is optimistic.")
    log("Treat it as a ranking of tissues, not as a replacement for step 3's p-values.")
    for lab in show[:2]:
        sig = [r["category"] for r in crows if r[f"{lab} p"] < 0.05 / len(cats3)]
        log(f"  {lab}: " + (", ".join(sig) if sig else "no category passes"))
    log("")
    with open(out / "diag1b_tissue_excess.tsv", "w", encoding="utf-8") as f:
        f.write("category\tn_tracks\t" + "\t".join(
            f"{l}\t{l}_p" for l in show) + "\n")
        for rec in sorted(crows, key=lambda r: -r.get("T1D leads", 0)):
            f.write(f"{rec['category']}\t{rec['n_tracks']}\t" + "\t".join(
                f"{rec[l]:.4f}\t{rec[f'{l} p']:.3g}" for l in show) + "\n")

    # figure: the two diseases side by side
    ordc = sorted(crows, key=lambda r: -(r.get("SCZ leads", 0) + r.get("T1D leads", 0)))
    yy = np.arange(len(ordc))
    fig, ax = plt.subplots(figsize=(8.8, 6.6))
    ax.barh(yy - 0.21, [r["SCZ leads"] for r in ordc], height=0.40,
            color=BLUE, label=f"SCZ leads ({summ['SCZ leads']['n']})")
    ax.barh(yy + 0.21, [r["T1D leads"] for r in ordc], height=0.40,
            color=ORANGE, label=f"T1D leads ({summ['T1D leads']['n']})")
    ax.axvline(0.05, color=INK, ls="--", lw=1.2, label="expected by chance (5%)")
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{r['category']}  ({r['n_tracks']})" for r in ordc], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("share of leads above the null's 95th percentile for that tissue",
                  fontsize=8.5)
    ax.set_title("Each disease against the same null, tissue by tissue\n"
                 "T1D is autoimmune and its strongest tissue is immune, "
                 "which nothing in the method was tuned towards",
                 fontsize=9.5, color=INK)
    ax.tick_params(labelsize=7.5)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "diag1b_tissue_excess.png", dpi=170)
    plt.close(fig)

    # ---- rarity, pooling the non-associated draws ---------------------------
    pool_labs = [l for l in order if from_pool[l]]
    maf = np.concatenate([[float(d["eur_maf"]) for d in F[l]] for l in pool_labs])
    pool_src = np.concatenate([[l] * len(F[l]) for l in pool_labs])
    measures = []
    for mn, j in (("overall", None), ("brain track", bi), ("body track", bj)):
        v = np.concatenate([(A[l].mean(1) if j is None else A[l][:, j]) for l in pool_labs])
        measures.append((mn, v, j))

    log(f"Rarity: {len(maf)} non-associated variants pooled from "
        f"{', '.join(pool_labs)}")
    log(f"MAF range {maf.min():.3f}-{maf.max():.3f}")
    bands = [(0.01, 0.02), (0.02, 0.03), (0.03, 0.05),
             (0.05, 0.10), (0.10, 0.20), (0.20, 0.5001)]
    rare_m, comm_m = maf < 0.05, maf >= 0.05
    log(f"Rare (MAF<5%) n={int(rare_m.sum())}, common n={int(comm_m.sum())}")
    log("")
    rrows = []
    for mn, v, _ in measures:
        r = spearmanr(maf, v)
        u = mannwhitneyu(v[rare_m], v[comm_m], alternative="two-sided")
        rrows.append(dict(measure=mn, rho=float(r.statistic), p=float(r.pvalue),
                          rare_median=float(np.median(v[rare_m])),
                          common_median=float(np.median(v[comm_m])),
                          rare_vs_common_p=float(u.pvalue)))
        log(f"{mn}: Spearman(MAF, |s|) rho {r.statistic:+.3f}, p {r.pvalue:.2g}")
        log(f"  rare median {np.median(v[rare_m]):.4f} vs common "
            f"{np.median(v[comm_m]):.4f} "
            f"({np.median(v[rare_m]) / np.median(v[comm_m]):.2f}x), p {u.pvalue:.3g}")
        log("  median |s| by frequency band: " + "  ".join(
            f"{lo:.2f}-{min(hi, 0.5):.2f}:{np.median(v[(maf >= lo) & (maf < hi)]):.4f}"
            f"(n={int(((maf >= lo) & (maf < hi)).sum())})" for lo, hi in bands))
    log("")

    # control: the random draw above 5% should look like the matched null
    rnd = "truly random (MAF>=1%)"
    rmaf = np.array([float(d["eur_maf"]) for d in F[rnd]])
    ctrl = rmaf >= 0.05
    log(f"Control: truly random restricted to MAF >= 5% (n={int(ctrl.sum())}) vs the "
        f"matched null (n={len(nullA)}).")
    log("Both are random common non-associated variants, so they should agree;")
    log("a difference would mean the bin spreading itself changes the distribution.")
    log("Each p is calibrated by splitting the null itself into two groups of the")
    log("same sizes, which says how often chance alone reaches that p.")
    rng = np.random.default_rng(args.seed)
    for mn, _, j in measures:
        a = A[rnd].mean(1)[ctrl] if j is None else A[rnd][ctrl, j]
        b = nullA.mean(1) if j is None else nullA[:, j]
        u = mannwhitneyu(a, b, alternative="two-sided")
        na = int(ctrl.sum())
        hits = 0
        for _ in range(args.splits):
            idx = rng.permutation(len(b))
            if mannwhitneyu(b[idx[:na]], b[idx[na:]],
                            alternative="two-sided").pvalue <= u.pvalue:
                hits += 1
        log(f"  {mn:<14}median {np.median(a):.4f} vs {np.median(b):.4f}   "
            f"p {u.pvalue:.3g}   chance rate {hits / args.splits:.1%}")
    log("")

    with open(out / "diag1b_groups.tsv", "w", encoding="utf-8") as f:
        f.write("group\tn\toverall_median\tbrain_median\tbody_median\tbrain_q\tbody_q\n")
        for lab in order:
            s = summ[lab]
            f.write(f"{lab}\t{s['n']}\t{s['overall']:.6g}\t{s['brain']:.6g}\t"
                    f"{s['body']:.6g}\t{s['brain_q']:.4f}\t{s['body_q']:.4f}\n")
    with open(out / "diag1b_rarity.tsv", "w", encoding="utf-8") as f:
        f.write("measure\trho\tp\trare_median\tcommon_median\trare_vs_common_p\n")
        for d in rrows:
            f.write(f"{d['measure']}\t{d['rho']:.4f}\t{d['p']:.3g}\t{d['rare_median']:.6g}"
                    f"\t{d['common_median']:.6g}\t{d['rare_vs_common_p']:.3g}\n")

    # ---- figure 1: distributions by group -----------------------------------
    panels = [(f"{names[bi]} (brain)", bi), (f"{names[bj]} (body)", bj)]
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.8))
    for i, (tlabel, j) in enumerate(panels):
        for c, (M, vlab, lx) in enumerate([(A, "raw |s|", True),
                                           (Q, "quantile vs matched null", False)]):
            ax = axes[i, c]
            for lab in order:
                v = M[lab][:, j]
                if lx:
                    v = v[v > 0]
                ecdf(ax, v, colour[lab], f"{lab} ({len(M[lab])})")
            if lx:
                ax.set_xscale("log")
            ax.set_title(f"{tlabel} · {vlab}", fontsize=9.5, color=INK)
            ax.set_ylabel("cumulative share", fontsize=8.5)
            ax.set_xlabel(vlab, fontsize=8.5)
            ax.tick_params(labelsize=7.5)
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            if i == 0 and c == 0:
                ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.suptitle("Step 1b — one brain track and one body track, by group\n"
                 "matched controls and truly random variants kept apart",
                 fontsize=10.5, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out / "diag1b_distributions.png", dpi=170)
    plt.close(fig)

    # ---- figure 2: rarity ---------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 5.0))
    edges = np.array([0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20, 0.32, 0.5001])
    for ax, (mn, v, _) in zip(axes, measures):
        for lab in pool_labs:
            m = pool_src == lab
            ax.scatter(maf[m], v[m], s=9, color=colour[lab], alpha=0.5, lw=0, label=lab)
        cx, cy = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (maf >= lo) & (maf < hi)
            if m.sum() >= 10:
                cx.append(np.median(maf[m]))
                cy.append(np.median(v[m]))
        ax.plot(cx, cy, color=INK, lw=1.8, marker="o", ms=4, label="median per band")
        r = spearmanr(maf, v)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axvline(0.05, color=MUTED, ls=":", lw=1.1)
        ax.set_title(f"{mn}\nrho {r.statistic:+.3f}, p {r.pvalue:.2g}",
                     fontsize=9.5, color=INK)
        ax.set_xlabel("minor allele frequency", fontsize=8.5)
        ax.set_ylabel("raw |s|", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].legend(fontsize=7.2, frameon=False, loc="lower left")
    fig.suptitle("Step 1b — does the predicted effect grow as variants get rarer?   "
                 "non-associated variants only; dotted line is 5%, the old floor",
                 fontsize=10.5, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(out / "diag1b_rarity.png", dpi=170)
    plt.close(fig)

    log(f"Figures: {out}/diag1b_distributions.png, {out}/diag1b_rarity.png")
    log(f"Tables:  {out}/diag1b_groups.tsv, {out}/diag1b_rarity.tsv")
    (out / "diag1b.log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()