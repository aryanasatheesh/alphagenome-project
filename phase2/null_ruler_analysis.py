#!/usr/bin/env python3
"""Decide how to build the per-track ruler R(bin, track) from the matched null.

Step D of the Dec 3 plan. The null = non-associated SNPs scored with ISM (the
random common set + the first bin pool). For each null SNP we have |score| in
every main DNase track, plus its MAF and TSS distance (so its bin).

Questions (decision rule fixed on Dec 3, before looking at the data; see
claude/plan_after_nov25_meeting.md):

 1. Estimator. The track pattern P(track) = how loud each track is for ordinary
    variants. Candidates for "typical |score| per track":
      mean, median, trim10 (10% trimmed mean),
      scaled_mean / scaled_median: each SNP's |scores| are first divided by
      that SNP's own mean |score| over tracks, so a SNP with large effects
      everywhere can't dominate the pattern (added Dec 4, before the run;
      motivated by the heavy tail seen in the first pool).
    Pick the one with the highest split-half reliability (Spearman across
    tracks between two random halves of the SNPs, averaged over splits); if
    two are within 0.01, prefer a median-type estimator.
 2. How many SNPs a reliable pattern needs: split-half reliability of two
    disjoint random sets of n SNPs, n = 10 ... N/2.
 3. Do bins share the pattern? For each MAF row and each TSS-distance column
    (~100 SNPs each): Spearman between the group's pattern and the pattern of
    all other SNPs, (a) compared with random groups of the same size
    (permutation: what chance alone gives) and (b) corrected for each side's
    reliability (disattenuated r = r / sqrt(rel_group * rel_rest)).
    Rule: median disattenuated r >= 0.9 and none < 0.8 -> shared pattern x bin
    factor; only distance (or only MAF) groups short -> pattern per row x
    factor; otherwise per-bin rulers. Any group reliability < 0.5 ->
    inconclusive.
 4. Bin factors F(bin): each SNP's size relative to the shared pattern
    (a_i = mean over tracks of |s| / P), summarised per bin by the median, with
    bootstrap 95% CIs; do bins differ more than chance (permutation of bin
    labels on the spread of log F)?

Also: quality checks of the null table (B) and the first pool vs random SNPs
in the same cells.

Outputs (in --outdir, default results/null_ruler/):
  null_ruler_analysis.log.txt   every number + the decision
  null_snps_binned.tsv          per null SNP: set, MAF, |TSS|, bin, size a_i
  track_pattern.tsv             P(track) with category (chosen estimator)
  bin_factors.tsv               F(bin) with n and 95% CI
  fig4_pattern_reliability.png  reliability vs number of SNPs
  fig5_shared_pattern.png       does each MAF row / distance column share the pattern?
  fig6_bin_factors.png          F per bin, and by MAF row / distance column

Usage (from the repo root; defaults are the current files)
  python3 phase2/null_ruler_analysis.py --edges phase1/data/bins_genomewide_maf05_tss.json

Requires: numpy, matplotlib.
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
DEFAULT_NULL = [
    ("random500", "results/ism/null_scz_common_n500_ism_scores.tsv", "phase1/data/null_scz_common_n500.tsv"),
    ("pool_D4M4", "results/ism/pool_scz_tss_D4_M4_n20_ism_scores.tsv", "phase1/data/pool_scz_tss_D4_M4_n20.tsv"),
]


# ---------------------------------------------------------------- statistics (numpy only)
def ranks(x):
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=r) / cnt)[inv]


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    if np.ptp(ra) == 0 or np.ptp(rb) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def sb(r, k):
    """Spearman-Brown: reliability of a k-times longer measure."""
    return k * r / (1 + (k - 1) * r)


def trimmed_mean(A, frac=0.10):
    s = np.sort(A, axis=0)
    k = int(np.floor(frac * A.shape[0]))
    return s[k:A.shape[0] - k].mean(0) if A.shape[0] - 2 * k > 0 else s.mean(0)


def scaled(A):
    a = A.mean(1, keepdims=True)
    a[a == 0] = np.nan
    return A / a


ESTIMATORS = {
    "mean": lambda A: A.mean(0),
    "median": lambda A: np.median(A, 0),
    "trim10": lambda A: trimmed_mean(A, 0.10),
    "scaled_mean": lambda A: np.nanmean(scaled(A), 0),
    "scaled_median": lambda A: np.nanmedian(scaled(A), 0),
}


def pattern(A, est):
    p = ESTIMATORS[est](A)
    return p / np.median(p)


def split_half(A, est, rng, reps):
    n = A.shape[0]
    out = []
    for _ in range(reps):
        i = rng.permutation(n)
        out.append(spearman(pattern(A[i[:n // 2]], est), pattern(A[i[n // 2:n // 2 * 2]], est)))
    return float(np.nanmean(out))


def reliability_at(A, est, rng, reps):
    """Reliability of a pattern from all rows of A (split-half, stepped up to the full size)."""
    r = split_half(A, est, rng, reps)
    return sb(r, 2) if np.isfinite(r) and r > -1 else float("nan")


# ---------------------------------------------------------------- data
def read_tracks(path, modality):
    tr = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["output_type"].upper() == modality and r["main_analysis"] == "True" and r["tissue_category"]:
                tr.append((int(r["track_index"]), r["tissue_category"], r["biosample_name"]))
    tr.sort()
    return tr


def read_scores(path, modality, track_ids):
    pos = {t: j for j, t in enumerate(track_ids)}
    vals = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["modality"].upper() != modality:
                continue
            j = pos.get(int(r["track_index"]))
            if j is None:
                continue
            v = vals.setdefault(r["rsid"], np.full(len(track_ids), np.nan))
            v[j] = abs(float(r["variant_effect_score"]))
    return vals


def read_features(path):
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r.get("eur_maf", "") != "" and r.get("pc_tss_dist_bp", "") != "":
                out[r["rsid"]] = (float(r["eur_maf"]), abs(int(r["pc_tss_dist_bp"])))
    return out


def to_bin(x, edges):
    return int(np.searchsorted(np.asarray(edges, float), x, side="right")) + 1


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Choose the ruler design from the matched null.")
    ap.add_argument("--null", nargs=3, action="append", metavar=("NAME", "SCORES", "FEATURES"),
                    help="a null set (repeatable); default: the 500 random + the D4_M4 pool")
    ap.add_argument("--edges", required=True, help="bin edges JSON (genomewide_edges.py or assign_bins.py)")
    ap.add_argument("--categories", default="phase2/metadata/track_categories.tsv")
    ap.add_argument("--modality", default="DNASE")
    ap.add_argument("--reps", type=int, default=200, help="random splits / permutations per estimate")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--outdir", default="results/null_ruler")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(m=""):
        print(m)
        lines.append(m)

    E = json.loads(Path(args.edges).read_text())
    if E.get("distance") != "tss":
        sys.exit("This analysis expects TSS-distance edges")
    tracks = read_tracks(args.categories, args.modality.upper())
    tid = [t for t, _, _ in tracks]
    tcat = np.array([c for _, c, _ in tracks])
    log(f"null_ruler_analysis.py  {datetime.now().isoformat(timespec='seconds')}")
    log(f"Edges: {args.edges} (MAF {' / '.join(f'{x:.3f}' for x in E['maf_edges'])}; "
        f"|TSS| kb {' / '.join(f'{x / 1e3:.1f}' for x in E['dist_edges_bp'])})")
    log(f"Tracks: {len(tid)} main-analysis {args.modality.upper()} tracks in "
        f"{len(set(tcat))} categories; seed {args.seed}; {args.reps} splits/permutations per estimate")

    # ---------------- B. assemble + checks
    log("\n== B. Null set ==")
    sets = args.null or DEFAULT_NULL
    rows, problems = [], []
    seen = set()
    for name, sp, fp in sets:
        sc, ft = read_scores(sp, args.modality.upper(), tid), read_features(fp)
        n_ok = 0
        for rs, v in sc.items():
            if rs in seen:
                problems.append(f"duplicate {rs} ({name})")
                continue
            if np.isnan(v).any():
                problems.append(f"{rs} ({name}): {int(np.isnan(v).sum())} tracks missing")
                continue
            if rs not in ft:
                problems.append(f"{rs} ({name}): no MAF/TSS features")
                continue
            maf, d = ft[rs]
            rows.append({"rsid": rs, "set": name, "maf": maf, "tss": d,
                         "mb": to_bin(maf, E["maf_edges"]), "db": to_bin(d, E["dist_edges_bp"]), "v": v})
            seen.add(rs)
            n_ok += 1
        log(f"  {name}: {len(sc)} SNPs with scores, {len(ft)} with features -> {n_ok} used")
    for p in problems:
        log(f"  CHECK: {p}")
    below = [r for r in rows if r["maf"] < E.get("maf_floor", 0)]
    if below:
        log(f"  {len(below)} null SNPs below the MAF floor {E.get('maf_floor')} are kept in the "
            f"lowest MAF bin")
    A = np.vstack([r["v"] for r in rows])
    N = A.shape[0]
    mb = np.array([r["mb"] for r in rows])
    db = np.array([r["db"] for r in rows])
    nM, nD = len(E["maf_edges"]) + 1, len(E["dist_edges_bp"]) + 1
    grid = np.zeros((nD, nM), int)
    np.add.at(grid, (db - 1, mb - 1), 1)
    log(f"  Null SNPs used: {N}. Per cell (rows D1 nearest..D{nD}; columns M1 rarest..M{nM}):")
    for i in range(nD):
        log("    " + " ".join(f"{x:>4}" for x in grid[i]) + f"   | D{i + 1} total {grid[i].sum()}")
    log("    " + " ".join(f"{x:>4}" for x in grid.sum(0)) + "   <- M totals")
    size_raw = A.mean(1)
    q = np.percentile(size_raw, [50, 90, 99])
    log(f"  Per-SNP mean |score|: median {q[0]:.4f}, 90th pct {q[1]:.4f}, 99th {q[2]:.4f}, "
        f"max {size_raw.max():.4f} ({size_raw.max() / q[0]:.1f}x the median)")
    top = A.max(0) / A.sum(0)
    log(f"  Largest single SNP's share of a track's summed |score|: median over tracks {np.median(top):.3f} "
        f"(with all {N} SNPs; it was 0.28 with the 20-SNP pool)")

    # ---------------- D1. estimator
    log("\n== D1. Estimator for the track pattern (split-half reliability, halves of "
        f"{N // 2} SNPs, {args.reps} splits) ==")
    rel = {e: split_half(A, e, rng, args.reps) for e in ESTIMATORS}
    for e, r in sorted(rel.items(), key=lambda kv: -kv[1]):
        log(f"  {e:<14} r_half {r:.3f}   -> all {N} SNPs (Spearman-Brown) {sb(r, 2):.3f}")
    best = max(rel, key=rel.get)
    near = [e for e in rel if rel[best] - rel[e] < 0.01]
    medians = [e for e in near if "median" in e]
    chosen = medians[0] if (len(near) > 1 and medians) else best
    if len(near) > 1:
        log(f"  Within 0.01 of the best: {', '.join(near)} -> rule prefers a median-type estimator")
    log(f"  CHOSEN: {chosen}")

    # ---------------- D2. reliability vs n
    log(f"\n== D2. Reliability of the track pattern vs number of SNPs ({chosen}) ==")
    ns = [n for n in (10, 20, 30, 50, 75, 100, 150, 200, 250) if 2 * n <= N] + [N // 2]
    ns = sorted(set(ns))
    curve = []
    for n in ns:
        rs = []
        for _ in range(args.reps):
            i = rng.permutation(N)
            rs.append(spearman(pattern(A[i[:n]], chosen), pattern(A[i[n:2 * n]], chosen)))
        curve.append((n, float(np.nanmean(rs)), float(np.nanpercentile(rs, 5)), float(np.nanpercentile(rs, 95))))
        log(f"  n = {n:>4}: r {curve[-1][1]:.3f}  (5-95%: {curve[-1][2]:.3f} to {curve[-1][3]:.3f})")
    r_half = curve[-1][1]
    rel_full = sb(r_half, 2)
    log(f"  Pattern from all {N} SNPs: reliability {rel_full:.3f}")
    r20 = dict((n, r) for n, r, _, _ in curve).get(20, float("nan"))
    for target in (0.8, 0.9):
        k = target * (1 - r20) / (r20 * (1 - target)) if r20 > 0 else float("nan")
        log(f"  SNPs needed for reliability {target} (Spearman-Brown from n = 20): about {20 * k:,.0f}")

    # ---------------- D3. shared pattern?
    log("\n== D3. Do MAF rows and distance columns share the track pattern? ==")
    P_all = pattern(A, chosen)
    groups = [(f"M{m}", mb == m) for m in range(1, nM + 1)] + [(f"D{d}", db == d) for d in range(1, nD + 1)]
    res = []
    for g, mask in groups:
        ng = int(mask.sum())
        if ng < 10 or N - ng < 10:
            log(f"  {g}: only {ng} SNPs, skipped")
            continue
        r_obs = spearman(pattern(A[mask], chosen), pattern(A[~mask], chosen))
        rel_g = reliability_at(A[mask], chosen, rng, args.reps // 2)
        rel_r = reliability_at(A[~mask], chosen, rng, args.reps // 2)
        dis = r_obs / np.sqrt(rel_g * rel_r) if rel_g > 0 and rel_r > 0 else float("nan")
        perm = []
        for _ in range(args.reps):
            i = rng.permutation(N)
            pm = np.zeros(N, bool)
            pm[i[:ng]] = True
            perm.append(spearman(pattern(A[pm], chosen), pattern(A[~pm], chosen)))
        perm = np.array(perm)
        p = float(np.mean(perm <= r_obs))
        res.append({"group": g, "n": ng, "r": r_obs, "rel_g": rel_g, "rel_rest": rel_r, "dis": dis,
                    "perm_lo": float(np.percentile(perm, 5)), "perm_med": float(np.median(perm)), "p": p})
        log(f"  {g:<3} n {ng:>3}: r {r_obs:.3f} (random groups of this size: median {np.median(perm):.3f}, "
            f"5th pct {np.percentile(perm, 5):.3f}; p {p:.3f}); reliability group {rel_g:.3f}, "
            f"rest {rel_r:.3f}; disattenuated {dis:.3f}")
    # nearest vs farthest
    m1, m5 = db == 1, db == nD
    r15 = spearman(pattern(A[m1], chosen), pattern(A[m5], chosen))
    rel1, rel5 = reliability_at(A[m1], chosen, rng, args.reps // 2), reliability_at(A[m5], chosen, rng, args.reps // 2)
    perm15 = []
    for _ in range(args.reps):
        i = rng.permutation(N)
        perm15.append(spearman(pattern(A[i[:m1.sum()]], chosen), pattern(A[i[m1.sum():m1.sum() + m5.sum()]], chosen)))
    log(f"  D1 (nearest) vs D{nD} (farthest) directly: r {r15:.3f} (random pairs of groups: median "
        f"{np.median(perm15):.3f}, 5th pct {np.percentile(perm15, 5):.3f}); disattenuated "
        f"{r15 / np.sqrt(rel1 * rel5):.3f}")

    dis = np.array([x["dis"] for x in res])
    dis_m = np.array([x["dis"] for x in res if x["group"][0] == "M"])
    dis_d = np.array([x["dis"] for x in res if x["group"][0] == "D"])
    low_rel = [x["group"] for x in res if min(x["rel_g"], x["rel_rest"]) < 0.5]
    log("")
    log(f"  Disattenuated r: median {np.median(dis):.3f}, minimum {dis.min():.3f} "
        f"(MAF rows {np.median(dis_m):.3f} / min {dis_m.min():.3f}; distance columns "
        f"{np.median(dis_d):.3f} / min {dis_d.min():.3f})")

    def ok(v):
        return np.median(v) >= 0.9 and v.min() >= 0.8
    if low_rel:
        decision = f"INCONCLUSIVE: group reliability below 0.5 for {', '.join(low_rel)}"
    elif ok(dis):
        decision = "SHARED PATTERN: ruler R(bin, track) = P(track) x F(bin)"
    elif ok(dis_m) and not ok(dis_d):
        decision = "PATTERN DIFFERS BY DISTANCE: ruler = P(distance row, track) x F(bin)"
    elif ok(dis_d) and not ok(dis_m):
        decision = "PATTERN DIFFERS BY MAF: ruler = P(MAF column, track) x F(bin)"
    else:
        decision = "PATTERN DIFFERS BY BIN: per-bin rulers (needs many more SNPs per bin; see D2)"
    log(f"  DECISION (rule fixed Dec 3): {decision}")

    # ---------------- D4/D5. bin factors
    log("\n== D5. Bin factors F(bin) (size of each null SNP relative to the shared pattern) ==")
    a = (A / P_all).mean(1)
    F = np.full((nD, nM), np.nan)
    lo = np.full((nD, nM), np.nan)
    hi = np.full((nD, nM), np.nan)
    for i in range(nD):
        for j in range(nM):
            v = a[(db == i + 1) & (mb == j + 1)]
            if len(v) >= 3:
                F[i, j] = np.median(v)
                bs = [np.median(rng.choice(v, len(v))) for _ in range(1000)]
                lo[i, j], hi[i, j] = np.percentile(bs, [2.5, 97.5])
    log("  F per cell (median a_i; rows D1..D5, columns M1..M5):")
    for i in range(nD):
        log("    " + " ".join(f"{x:7.4f}" for x in F[i]))
    stat = np.nanvar(np.log(F))
    perm_stat = []
    for _ in range(1000):
        pmb, pdb = mb.copy(), db.copy()
        k = rng.permutation(N)
        pmb, pdb = pmb[k], pdb[k]
        Fp = np.full((nD, nM), np.nan)
        for i in range(nD):
            for j in range(nM):
                v = a[(pdb == i + 1) & (pmb == j + 1)]
                if len(v) >= 3:
                    Fp[i, j] = np.median(v)
        perm_stat.append(np.nanvar(np.log(Fp)))
    p_het = float(np.mean(np.array(perm_stat) >= stat))
    log(f"  Spread of log F across cells: {stat:.4f}; with bin labels shuffled: median "
        f"{np.median(perm_stat):.4f}; p = {p_het:.3f} (do bins differ more than chance?)")
    rowF = [float(np.median(a[db == d])) for d in range(1, nD + 1)]
    colF = [float(np.median(a[mb == m])) for m in range(1, nM + 1)]
    log("  By distance row (D1 nearest -> farthest): " + " / ".join(f"{x:.4f}" for x in rowF))
    log("  By MAF column (M1 rarest -> commonest): " + " / ".join(f"{x:.4f}" for x in colF))
    log(f"  Trend (Spearman over SNPs): size vs |TSS| {spearman(a, np.array([r['tss'] for r in rows])):.3f}; "
        f"size vs MAF {spearman(a, np.array([r['maf'] for r in rows])):.3f}")

    # first pool vs random SNPs in the same cells
    pool = np.array([r["set"] != "random500" for r in rows])
    if pool.any():
        cells = set(zip(db[pool], mb[pool]))
        same = np.array([(d, m) in cells for d, m in zip(db, mb)]) & ~pool
        log(f"\n  Check: first pool ({pool.sum()} SNPs) vs random SNPs in the same cells ({same.sum()}): "
            f"median size {np.median(a[pool]):.4f} vs {np.median(a[same]):.4f}")

    # ---------------- write tables
    with open(out / "null_snps_binned.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["rsid", "set", "eur_maf", "abs_tss_dist_bp", "maf_bin", "dist_bin", "bin",
                    "mean_abs_score", "size_rel_pattern"])
        for r, s, ai in zip(rows, size_raw, a):
            w.writerow([r["rsid"], r["set"], f"{r['maf']:.6f}", r["tss"], r["mb"], r["db"],
                        f"D{r['db']}_M{r['mb']}", f"{s:.6f}", f"{ai:.6f}"])
    with open(out / "track_pattern.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["track_index", "tissue_category", "biosample_name", f"pattern_{chosen}", "median_abs_score"])
        med = np.median(A, 0)
        for (t, c, b), p, m in zip(tracks, P_all, med):
            w.writerow([t, c, b, f"{p:.6f}", f"{m:.6f}"])
    with open(out / "bin_factors.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["bin", "n_null", "F_median_size", "ci95_lo", "ci95_hi"])
        for i in range(nD):
            for j in range(nM):
                w.writerow([f"D{i + 1}_M{j + 1}", grid[i, j], f"{F[i, j]:.6f}", f"{lo[i, j]:.6f}", f"{hi[i, j]:.6f}"])

    # ---------------- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6})

    # fig 4
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    n_, r_, l_, h_ = (np.array(x) for x in zip(*curve))
    ax.fill_between(n_, l_, h_, color=BLUE, alpha=0.15, lw=0)
    ax.plot(n_, r_, color=BLUE, lw=2, marker="o", ms=4, label="two independent sets of n null SNPs")
    for y in (0.8, 0.9):
        ax.axhline(y, color=MUTED, lw=0.8, ls="--")
    ax.axvline(20, color=ORANGE, lw=1, ls=":")
    ax.text(21, 0.02, "a 20-SNP bin pool", color=INK, fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks([10, 20, 50, 100, 250], ["10", "20", "50", "100", "250"])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Null SNPs used to estimate the track pattern (log scale)")
    ax.set_ylabel("Agreement between the two patterns\n(Spearman across tracks)")
    ax.set_title(f"How many SNPs a stable track pattern needs ({chosen}; band = 5–95% of {args.reps} draws)",
                 loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig4_pattern_reliability.png", dpi=180)
    plt.close(fig)

    # fig 5
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    labs = [x["group"] for x in res]
    y = np.arange(len(res))[::-1]
    for k, x in enumerate(res):
        col = BLUE if x["group"][0] == "M" else AQUA
        ax[0].plot([x["perm_lo"], x["perm_med"]], [y[k], y[k]], color="#bbbbbb", lw=6, solid_capstyle="butt")
        ax[0].plot(x["r"], y[k], "o", color=col, ms=8)
        ax[1].plot(x["dis"], y[k], "o", color=col, ms=8)
    ax[0].set_yticks(y, labs)
    ax[0].set_xlabel("Spearman: group's pattern vs all other null SNPs")
    ax[0].set_title("Observed (dot) vs random groups of the same size\n(grey: 5th percentile to median)",
                    loc="left", fontsize=10)
    ax[1].axvline(0.9, color=MUTED, ls="--", lw=0.8)
    ax[1].axvline(0.8, color=MUTED, ls=":", lw=0.8)
    ax[1].set_yticks(y, labs)
    ax[1].set_xlim(0, max(1.2, np.nanmax(dis) + 0.05))
    ax[1].set_xlabel("Reliability-corrected correlation (1 = same pattern)")
    ax[1].set_title("Corrected for the noise of each group's size\n(dashed 0.9, dotted 0.8: decision thresholds)",
                    loc="left", fontsize=10)
    for a_ in ax:
        a_.grid(axis="y", visible=False)
    fig.suptitle(f"Do MAF rows (blue) and TSS-distance columns (green) share one track pattern?  → {decision.split(':')[0]}",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "fig5_shared_pattern.png", dpi=180)
    plt.close(fig)

    # fig 6
    fig, ax = plt.subplots(1, 3, figsize=(12, 4), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    ax[0].imshow(np.zeros_like(F), cmap="Greys", vmin=0, vmax=10)
    for k in range(nD - 1):
        ax[0].axhline(k + 0.5, color="white", lw=2)
    for k in range(nM - 1):
        ax[0].axvline(k + 0.5, color="white", lw=2)
    for i in range(nD):
        for j in range(nM):
            ax[0].text(j, i, f"{F[i, j]:.3f}\nn={grid[i, j]}", ha="center", va="center", fontsize=7.5, color=INK)
    ax[0].set_xticks(range(nM), [f"M{j + 1}" for j in range(nM)])
    ax[0].set_yticks(range(nD), [f"D{i + 1}" for i in range(nD)])
    ax[0].grid(False)
    ax[0].set_title("Bin factor F per cell\n(median size; D1 nearest TSS, M1 rarest)", loc="left", fontsize=10)
    for k, (vals, lab, col, sel) in enumerate([(rowF, "TSS-distance row (D1 nearest)", AQUA, db),
                                              (colF, "MAF column (M1 rarest)", BLUE, mb)]):
        axx = ax[k + 1]
        nb = len(vals)
        cis = []
        for b in range(1, nb + 1):
            v = a[sel == b]
            bs = [np.median(rng.choice(v, len(v))) for _ in range(1000)]
            cis.append(np.percentile(bs, [2.5, 97.5]))
        cis = np.array(cis)
        xx = np.arange(1, nb + 1)
        axx.errorbar(xx, vals, yerr=[np.array(vals) - cis[:, 0], cis[:, 1] - np.array(vals)],
                     fmt="o", color=col, ms=7, capsize=3, lw=1.5)
        axx.set_xticks(xx, [("D" if k == 0 else "M") + str(b) for b in xx])
        axx.set_xlabel(lab)
        axx.set_ylabel("Median size relative to the pattern")
        axx.set_ylim(0, None)
    ax[1].set_title("By distance (95% bootstrap CI)", loc="left", fontsize=10)
    ax[2].set_title("By MAF (95% bootstrap CI)", loc="left", fontsize=10)
    fig.suptitle(f"How large ordinary variant effects are in each bin (do bins differ? permutation p = {p_het:.3f})",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "fig6_bin_factors.png", dpi=180)
    plt.close(fig)

    log(f"\nWritten to {out}/: null_snps_binned.tsv, track_pattern.tsv, bin_factors.tsv, "
        f"fig4_pattern_reliability.png, fig5_shared_pattern.png, fig6_bin_factors.png")
    (out / "null_ruler_analysis.log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
