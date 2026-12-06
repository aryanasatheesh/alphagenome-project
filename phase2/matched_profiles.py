#!/usr/bin/env python3
"""
matched_profiles.py
-------------------
Tissue profiles normalised against the MATCHED NULL (step E of the Dec 3 plan),
plus the same profiles on RAW scores, so before and after come from one code path.

Ruler (decided Dec 4 from 518 null SNPs; ruler_decision.md):
    R(bin, track) = P(track) x F(bin)
    P(track)  track pattern: 10% trimmed mean of |score| over the null SNPs in that
              track, divided by its median over tracks (a dimensionless "loudness")
    F(bin)    size of ordinary variants in the SNP's MAF x TSS-distance bin: median
              over the bin's null SNPs of a_i = mean_t |score_it| / P(t)
              --factor global (one number; default), row (per TSS-distance row),
              or cell (per MAF x distance cell; noisy, a sensitivity check)
    --pattern shared (default) or distance: P estimated separately in near-TSS
              (rows 1-2) and far (rows 3-5) null SNPs (sensitivity check for the
              borderline near-vs-far difference)
    Normalised value n(i, t) = risk_oriented_score(i, t) / R(bin_i, t).
    |n| = 1: as large as a typical ordinary variant in that bin and track.
--mode raw: R = 1 everywhere (the "before" view, same summaries and figures).

Null calibration: every null SNP is normalised the same way with itself left
out of the ruler (leave-one-out), so each tissue category gets a null
distribution of sizes. For each lead and category: percentile among the null
(share of null SNPs below; ties count half). Classes use the null's 95th
percentiles instead of a fixed threshold:
    brain_specific  brain >= null 95th pct, top body < null 95th pct of top-body sizes
    shared          both >= ;  other_tissue  only top body >= ;  none
Set level: for every category, the share of leads above the null's 95th
percentile (5% expected if leads were like ordinary variants), with a one-sided
binomial p.

Per SNP x category (same definitions as tissue_profiles.py, ratio mode):
size (mean |n|), direction (mean signed n), concordance, plus max |n| (does any
track in the category respond). Per SNP: brain size, body mean, top body,
specificity (brain - body mean), bootstrap 95% CIs (null SNPs resampled).

Figures reuse tissue_profiles.plots (heatmap, slope, scatter, close-ups), plus:
    <stem>_null_calibration.png   null category sizes by category: is the null flat?
    <stem>_category_enrichment.png  share of leads above the null's 95th pct per category

Usage (from the repo root)
    python3 phase2/score_tracks.py --scores lead=results/ism/scz_leads173_allfolds_ism_scores.tsv \\
        null500=results/ism/null_scz_common_n500_ism_scores.tsv \\
        poolD4M4=results/ism/pool_scz_tss_D4_M4_n20_ism_scores.tsv --outdir results/summaries/matched
    python3 phase2/matched_profiles.py --mode raw
    python3 phase2/matched_profiles.py --mode matched
    python3 phase2/matched_profiles.py --mode matched --factor cell          # sensitivity
    python3 phase2/matched_profiles.py --mode matched --pattern distance     # sensitivity
Requires: numpy, matplotlib; tissue_profiles.py in the same folder.
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tissue_profiles as tp  # noqa: E402  (shared definitions and figures)

FEATURES = ["phase1/data/scz_pgc3_lead_snps_hg38.features.tsv",
            "phase1/data/null_scz_common_n500.tsv",
            "phase1/data/pool_scz_tss_D4_M4_n20.tsv"]


def trim10(A, frac=0.10):
    s = np.sort(A, axis=0)
    k = int(np.floor(frac * A.shape[0]))
    return s[k:A.shape[0] - k].mean(0)


def pattern(A):
    p = trim10(A)
    return p / np.median(p)


def read_features(paths, fallback_cols=("a1_freq_controls", "a1_freq")):
    out = {}
    for p in paths:
        for r in tp.read_tsv(p):
            if r.get("pc_tss_dist_bp", "") == "":
                continue
            maf, src = None, "1000G_EUR"
            if r.get("eur_maf", "") != "":
                maf = float(r["eur_maf"])
            else:
                for c in fallback_cols:
                    if r.get(c, "") not in ("", "NA"):
                        f = float(r[c])
                        maf, src = min(f, 1 - f), f"gwas_fallback:{c}"
                        break
            if maf is not None:
                out[r["rsid"]] = (maf, abs(int(r["pc_tss_dist_bp"])), src)
    return out


def to_bin(x, edges):
    return int(np.searchsorted(np.asarray(edges, float), x, side="right")) + 1


class Ruler:
    """R(bin, track) = P(track) x F(bin) from a null matrix (|scores|) and its bins."""

    def __init__(self, A, db, mb, factor, pat):
        self.factor, self.pat = factor, pat
        if pat == "distance":
            near = db <= 2
            self.P = {"near": pattern(A[near]), "far": pattern(A[~near])}
            Pi = np.where(near[:, None], self.P["near"], self.P["far"])
        else:
            self.P = {"all": pattern(A)}
            Pi = self.P["all"][None, :]
        a = (A / Pi).mean(1)
        self.F_global = float(np.median(a))
        self.F_row = {d: float(np.median(a[db == d])) for d in np.unique(db) if (db == d).sum() >= 5}
        self.F_cell = {(d, m): float(np.median(a[(db == d) & (mb == m)]))
                       for d, m in set(zip(db, mb)) if ((db == d) & (mb == m)).sum() >= 5}

    def F(self, d, m):
        if self.factor == "cell":
            return self.F_cell.get((d, m), self.F_row.get(d, self.F_global))
        if self.factor == "row":
            return self.F_row.get(d, self.F_global)
        return self.F_global

    def R(self, d, m):
        P = self.P["all"] if self.pat == "shared" else self.P["near" if d <= 2 else "far"]
        return P * self.F(d, m)


def pct(x, null_sorted):
    lo = np.searchsorted(null_sorted, x, side="left")
    hi = np.searchsorted(null_sorted, x, side="right")
    return (lo + hi) / 2 / len(null_sorted)


def binom_sf(k, n, p):
    """P(X >= k) for X ~ Binomial(n, p), exact (log space)."""
    if k <= 0:
        return 1.0
    lg = math.lgamma
    terms = [lg(n + 1) - lg(i + 1) - lg(n - i + 1) + i * math.log(p) + (n - i) * math.log(1 - p)
             for i in range(k, n + 1)]
    m = max(terms)
    return float(min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms)))


def main():
    ap = argparse.ArgumentParser(description="Tissue profiles against the matched null (and raw).")
    ap.add_argument("--mode", choices=["matched", "raw"], default="matched")
    ap.add_argument("--long", default="results/summaries/matched/track_scores_long.tsv")
    ap.add_argument("--lead-set", default="lead")
    ap.add_argument("--null-sets", nargs="+", default=["null500", "poolD4M4"])
    ap.add_argument("--features", nargs="+", default=FEATURES)
    ap.add_argument("--edges", default="phase1/data/bins_genomewide_maf05_tss.json")
    ap.add_argument("--factor", choices=["global", "row", "cell"], default="global")
    ap.add_argument("--pattern", choices=["shared", "distance"], default="shared")
    ap.add_argument("--transform", choices=["ratio", "quantile"], default="quantile",
                    help="ratio: |score| / R (keeps magnitude); quantile: share of null values below "
                         "|score| / R in the same track (makes every track's null identical)")
    ap.add_argument("--categories", default="phase2/metadata/track_categories.tsv")
    ap.add_argument("--modality", default="DNASE")
    ap.add_argument("--annotation", default="phase1/data/scz_pgc3_lead_snps_hg38.annotation.tsv")
    ap.add_argument("--min-tracks", type=int, default=2)
    ap.add_argument("--min-top", type=int, default=3)
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n-closeups", type=int, default=4)
    ap.add_argument("--outdir")
    args = ap.parse_args()
    raw = args.mode == "raw"
    q = args.transform == "quantile"
    tag = ("raw_quantile" if q else "raw") if raw else f"matched_{args.transform}_{args.pattern}_{args.factor}"
    out = Path(args.outdir or f"results/profiles/{tag}")
    out.mkdir(parents=True, exist_ok=True)
    mod = args.modality
    stem = f"{mod.lower()}_{tag}"
    rng = np.random.default_rng(args.seed)
    lines = []

    def log(m=""):
        print(m)
        lines.append(m)

    # ---------------- data
    cats = {(r["output_type"], int(r["track_index"])): r for r in tp.read_tsv(args.categories)}
    scores, info = defaultdict(dict), {}
    want = {args.lead_set, *args.null_sets}
    for r in tp.read_tsv(args.long):
        if r["modality"] != mod or r["set"] not in want:
            continue
        k = (r["set"], r["rsid"])
        ro = r["risk_oriented_score"]
        scores[k][int(r["track_index"])] = (abs(float(r["variant_effect_score"])),
                                            float(ro) if ro != "" else float("nan"))
        info[k] = r
    missing = want - {s for s, _ in scores}
    if missing:
        sys.exit(f"Sets {sorted(missing)} not in {args.long}")
    use = sorted(t for t in set.intersection(*(set(v) for v in scores.values()))
                 if cats[(mod, t)]["main_analysis"] == "True")
    track_cat = {t: cats[(mod, t)]["tissue_category"] for t in use}
    n_per_cat = defaultdict(int)
    for t in use:
        n_per_cat[track_cat[t]] += 1
    categories = [c for c in sorted(n_per_cat, key=lambda c: (c not in tp.NEURAL_CATS,
                  tp.NEURAL_CATS.index(c) if c in tp.NEURAL_CATS else 0, c))
                  if n_per_cat[c] >= args.min_tracks and c != "other"]
    body = [c for c in categories if c not in tp.NOT_BODY]
    body_top = [c for c in body if n_per_cat[c] >= args.min_top]
    cmask = {c: np.array([track_cat[t] == c for t in use]) for c in categories}
    bmask = cmask["CNS"]

    E = json.loads(Path(args.edges).read_text())
    feats = read_features(args.features)
    lead_keys = sorted(k for k in scores if k[0] == args.lead_set)
    null_keys = sorted(k for k in scores if k[0] in args.null_sets)
    nofeat = [k[1] for k in lead_keys + null_keys if k[1] not in feats]
    if nofeat:
        sys.exit(f"No MAF/TSS features for {len(nofeat)} SNPs, e.g. {nofeat[:5]}")

    def bins(keys):
        d = np.array([to_bin(feats[k[1]][1], E["dist_edges_bp"]) for k in keys])
        m = np.array([to_bin(feats[k[1]][0], E["maf_edges"]) for k in keys])
        return d, m
    ldb, lmb = bins(lead_keys)
    ndb, nmb = bins(null_keys)
    LA = np.array([[scores[k][t][0] for t in use] for k in lead_keys])
    LS = np.array([[scores[k][t][1] for t in use] for k in lead_keys])
    NA = np.array([[scores[k][t][0] for t in use] for k in null_keys])
    NS = np.array([[scores[k][t][1] for t in use] for k in null_keys])

    log(f"matched_profiles.py  {datetime.now().isoformat(timespec='seconds')}  mode {args.mode}, "
        f"transform {args.transform}" + ("" if raw else f", pattern {args.pattern}, factor {args.factor}"))
    log(f"{mod}: {len(use)} main tracks in {len(categories)} categories; leads {len(lead_keys)} "
        f"({args.lead_set}); null {len(null_keys)} ({', '.join(args.null_sets)})")
    fb = [k[1] for k in lead_keys if feats[k[1]][2] != "1000G_EUR"]
    if fb:
        log(f"Leads using the GWAS frequency for MAF: {', '.join(fb)}")

    # ---------------- normalise
    if raw:
        LD = np.ones_like(LA)
        ND = np.ones_like(NA)
        ruler = None
    else:
        ruler = Ruler(NA, ndb, nmb, args.factor, args.pattern)
        LD = np.vstack([ruler.R(d, m) for d, m in zip(ldb, lmb)])
        ND = np.empty_like(NA)                           # leave-one-out for the null
        idx = np.arange(len(null_keys))
        for j in idx:
            keep = idx != j
            rj = Ruler(NA[keep], ndb[keep], nmb[keep], args.factor, args.pattern)
            ND[j] = rj.R(ndb[j], nmb[j])
        log(f"Ruler: F global {ruler.F_global:.4f}; F by distance row "
            + " / ".join(f"D{d} {v:.4f}" for d, v in sorted(ruler.F_row.items())))
    Ln, Nn = LS / LD, NS / ND
    Lsz, Nsz = np.abs(LA) / LD, np.abs(NA) / ND
    if q:                       # rank against the null in the same track (null: leave-one-out)
        Nn_ = len(null_keys)
        Lq, Nq = np.empty_like(Lsz), np.empty_like(Nsz)
        for j in range(Lsz.shape[1]):
            ref = np.sort(Nsz[:, j])
            Lq[:, j] = pct(Lsz[:, j], ref)
            lo = np.searchsorted(ref, Nsz[:, j], side="left")
            hi = np.searchsorted(ref, Nsz[:, j], side="right")
            Nq[:, j] = (lo + 0.5 * (hi - lo - 1)) / (Nn_ - 1)
        with np.errstate(invalid="ignore"):
            Ln, Nn = np.sign(LS) * Lq, np.sign(NS) * Nq
        Lsz, Nsz = Lq, Nq

    def summarise(sz, sg):
        cm = np.column_stack([sz[:, cmask[c]].mean(1) for c in categories])
        cmax = np.column_stack([sz[:, cmask[c]].max(1) for c in categories])
        with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            cd = np.column_stack([np.nanmean(sg[:, cmask[c]], 1) for c in categories])
        cc = np.column_stack([[tp.concordance(list(row[cmask[c]])) for row in sg] for c in categories])
        ci = {c: i for i, c in enumerate(categories)}
        brain = cm[:, ci["CNS"]]
        bodym = cm[:, [ci[c] for c in body]].mean(1)
        tb_idx = np.array([max(body_top, key=lambda c: row[ci[c]]) for row in cm])
        tb = np.array([cm[i, ci[c]] for i, c in enumerate(tb_idx)])
        return cm, cmax, cd, cc, brain, bodym, tb_idx, tb
    L = summarise(Lsz, Ln)
    N = summarise(Nsz, Nn)
    ci = {c: i for i, c in enumerate(categories)}

    # ---------------- null calibration
    null_sorted = {c: np.sort(N[0][:, ci[c]]) for c in categories}
    null_max_sorted = {c: np.sort(N[1][:, ci[c]]) for c in categories}
    null_tb = np.sort(N[7])
    null_spec = np.sort(N[4] - N[5])
    p95 = {c: float(np.percentile(N[0][:, ci[c]], 95)) for c in categories}
    tb95 = float(np.percentile(N[7], 95))
    brain95 = p95["CNS"]

    # ---------------- bootstrap CIs for leads (null resampled)
    boot = None
    if not raw and not q and args.bootstrap > 0:
        bb, bs = [], []
        for _ in range(args.bootstrap):
            s = rng.integers(0, len(null_keys), len(null_keys))
            rb = Ruler(NA[s], ndb[s], nmb[s], args.factor, args.pattern)
            D = np.vstack([rb.R(d, m) for d, m in zip(ldb, lmb)])
            z = np.abs(LA) / D
            br = z[:, bmask].mean(1)
            bm = np.column_stack([z[:, cmask[c]].mean(1) for c in body]).mean(1)
            bb.append(br)
            bs.append(br - bm)
        bb, bs = np.array(bb), np.array(bs)
        boot = (np.percentile(bb, [2.5, 97.5], 0), np.percentile(bs, [2.5, 97.5], 0))

    # ---------------- rows
    annot = {r["rsid"]: r for r in tp.read_tsv(args.annotation)} if args.annotation and Path(args.annotation).exists() else {}

    def make_rows(keys, S, setname, is_lead):
        cm, cmax, cd, cc, brain, bodym, tbc, tb = S
        summ, prof, dirs = [], [], []
        for i, k in enumerate(keys):
            a = annot.get(k[1], {})
            maf, tss, src = feats[k[1]]
            spec = float(brain[i] - bodym[i])
            bp, tp_, sp = float(pct(brain[i], null_sorted["CNS"])), float(pct(tb[i], null_tb)), float(pct(spec, null_spec))
            cls = ("brain_specific" if brain[i] >= brain95 and tb[i] < tb95 else "shared" if brain[i] >= brain95
                   else "other_tissue" if tb[i] >= tb95 else "none")
            row = {"set": setname, "rsid": k[1], "chr": info[k]["chr"], "pos": info[k]["pos"],
                   "nearest_gene": a.get("nearest_gene", ""), "consequence": a.get("most_severe_consequence", ""),
                   "eur_maf": maf, "abs_tss_dist_bp": tss, "maf_source": src,
                   "bin": f"D{to_bin(tss, E['dist_edges_bp'])}_M{to_bin(maf, E['maf_edges'])}",
                   "brain_size": float(brain[i]),
                   "brain_size_ci_lo": float(boot[0][0][i]) if (boot is not None and is_lead) else float("nan"),
                   "brain_size_ci_hi": float(boot[0][1][i]) if (boot is not None and is_lead) else float("nan"),
                   "brain_max": float(cmax[i, ci["CNS"]]),
                   "brain_direction": float(cd[i, ci["CNS"]]), "brain_concordance": float(cc[i, ci["CNS"]]),
                   "body_mean_size": float(bodym[i]), "top_body_category": tbc[i], "top_body_size": float(tb[i]),
                   "top_body_direction": float(cd[i, ci[tbc[i]]]), "top_body_concordance": float(cc[i, ci[tbc[i]]]),
                   "specificity": spec,
                   "specificity_ci_lo": float(boot[1][0][i]) if (boot is not None and is_lead) else float("nan"),
                   "specificity_ci_hi": float(boot[1][1][i]) if (boot is not None and is_lead) else float("nan"),
                   "brain_null_pct": bp, "top_body_null_pct": tp_, "specificity_null_pct": sp,
                   "brain_rank": int(1 + np.sum(cm[i] > cm[i, ci["CNS"]])), "n_categories": len(categories),
                   "profile_class": cls, "palindromic": info[k]["palindromic"],
                   "brain_q": float(brain[i]), "body_mean_q": float(bodym[i]), "top_body_q": float(tb[i]),
                   "direction_note": "strand-assumed (palindromic)" if info[k]["palindromic"] == "True" else ""}
            summ.append(row)
            prof.append({"set": setname, "rsid": k[1], **{c: float(cm[i, ci[c]]) for c in categories}})
            dirs.append({"set": setname, "rsid": k[1], **{f"{c}_direction": float(cd[i, ci[c]]) for c in categories},
                         **{f"{c}_concordance": float(cc[i, ci[c]]) for c in categories}})
        return summ, prof, dirs
    ls, lp, ld = make_rows(lead_keys, L, args.lead_set, True)
    ns, np_, nd = make_rows(null_keys, N, "null", False)
    order = sorted(range(len(ls)), key=lambda i: -ls[i]["specificity"])
    ls, lp, ld = [ls[i] for i in order], [lp[i] for i in order], [ld[i] for i in order]

    def write(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows({k: tp.fmt(v) for k, v in r.items()} for r in rows)
    write(out / f"{stem}_snp_summary.tsv", ls + ns)
    write(out / f"{stem}_snp_category_profiles.tsv", lp + np_)
    write(out / f"{stem}_snp_category_direction.tsv", ld + nd)
    pct_rows = []
    for r_, i in zip(ls, order):
        pct_rows.append({"rsid": r_["rsid"], **{c: float(pct(L[0][i, ci[c]], null_sorted[c])) for c in categories},
                         **{f"{c}_max": float(pct(L[1][i, ci[c]], null_max_sorted[c])) for c in categories}})
    write(out / f"{stem}_null_percentiles.tsv", pct_rows)
    with open(out / f"{stem}_track_values.tsv", "w", encoding="utf-8") as f:
        f.write("set\trsid\ttrack_index\ttissue_category\tbiosample_name\tsize\tsigned\tabs_score\truler\n")
        for keys, sz, sg, A, D, nm in ((lead_keys, Lsz, Ln, LA, LD, args.lead_set), (null_keys, Nsz, Nn, NA, ND, "null")):
            for i, k in enumerate(keys):
                for j, t in enumerate(use):
                    f.write(f"{nm}\t{k[1]}\t{t}\t{track_cat[t]}\t{cats[(mod, t)]['biosample_name']}\t{sz[i, j]:.4f}"
                            f"\t{sg[i, j]:.4f}\t{A[i, j]:.6f}\t{D[i, j]:.6f}\n")
    if ruler:
        with open(out / f"{stem}_ruler.tsv", "w", encoding="utf-8") as f:
            f.write("track_index\ttissue_category\tbiosample_name\t" + "\t".join(f"P_{k}" for k in ruler.P) + "\n")
            for j, t in enumerate(use):
                f.write(f"{t}\t{track_cat[t]}\t{cats[(mod, t)]['biosample_name']}\t"
                        + "\t".join(f"{ruler.P[k][j]:.6f}" for k in ruler.P) + "\n")

    # ---------------- set-level enrichment
    log("")
    log(f"Null calibration: null category sizes, median by category ({'raw |score|' if raw and not q else args.transform}):")
    meds = {c: float(np.median(N[0][:, ci[c]])) for c in categories}
    allmed = float(np.median(list(meds.values())))
    spread = max(meds.values()) / min(meds.values())
    log("  " + ", ".join(f"{c} {meds[c] / allmed:.2f}" for c in sorted(categories, key=lambda c: -meds[c])))
    log(f"  (relative to the median category; max/min {spread:.2f}x)")
    log("")
    log(f"Set level: share of the {len(lead_keys)} leads above the null's 95th percentile, per category "
        "(5% expected for ordinary variants; one-sided binomial p):")
    enr = []
    for c in categories:
        k = int(np.sum(L[0][:, ci[c]] > p95[c]))
        enr.append((c, k / len(lead_keys), binom_sf(k, len(lead_keys), 0.05)))
    for c, fr, p in sorted(enr, key=lambda x: -x[1]):
        log(f"  {c:<28} {fr:6.1%}   p {p:.2g}")
    ks = int(np.sum((L[4] - L[5]) > np.percentile(N[4] - N[5], 95)))
    log(f"  Brain specificity (brain - body mean) above the null's 95th pct: {ks}/{len(lead_keys)} "
        f"({ks / len(lead_keys):.1%}; p {binom_sf(ks, len(lead_keys), 0.05):.2g})")
    kb = int(np.sum((L[4] - L[5]) < np.percentile(N[4] - N[5], 5)))
    log(f"  ... below the null's 5th pct (body-leaning): {kb}/{len(lead_keys)} ({kb / len(lead_keys):.1%})")
    cnt = defaultdict(int)
    for r_ in ls:
        cnt[r_["profile_class"]] += 1
    log("Lead classes (null 95th percentiles): " + ", ".join(f"{c} {cnt[c]}" for c in
        ("brain_specific", "shared", "other_tissue", "none")))
    log("")
    log("Most brain-specific leads (specificity, its null percentile; brain size and null percentile):")
    for r_ in ls[:10]:
        log(f"  {r_['rsid']:<14} {r_['nearest_gene'][:16]:<16} spec {r_['specificity']:+.3f} (pct {r_['specificity_null_pct']:.3f})"
            f"  brain {r_['brain_size']:.3f} (pct {r_['brain_null_pct']:.3f})  top body {r_['top_body_category']} [{r_['profile_class']}]")
    with open(out / f"{stem}_category_enrichment.tsv", "w", encoding="utf-8") as f:
        f.write("tissue_category\tn_tracks\tnull_p95\tshare_leads_above\tbinom_p\n")
        for c, fr, p in enr:
            f.write(f"{c}\t{n_per_cat[c]}\t{p95[c]:.6f}\t{fr:.4f}\t{p:.3g}\n")

    # ---------------- figures: shared with tissue_profiles
    fargs = SimpleNamespace(method="quantile" if q else "ratio", sets=[args.lead_set], reference="null", modality=mod,
                            drop_low_denominator=False, n_closeups=args.n_closeups, low_pct=5,
                            unit_text=("mean within-track quantile vs the null (0.5 = typical ordinary variant)" if q
                                       else "size = mean |score| (raw, not normalised)" if raw else
                                       "size = mean |score| ÷ R(bin, track) (1 = typical ordinary variant)"),
                            ref_note_text=(f"Each track: share of the {len(null_keys)} null SNPs with a smaller value "
                                           + ("(raw |score|)" if raw else f"(|score| ÷ F(bin), factor {args.factor})")
                                           + ". Lines: the null's 95th percentiles." if q else
                                           "RAW scores (no normalisation). Lines/thresholds: the null's 95th percentiles."
                                           if raw else
                                           f"Each track's scores divided by R(bin, track) = P(track) x F(bin) from {len(null_keys)} "
                                           f"matched null SNPs (pattern {args.pattern}, factor {args.factor}). "
                                           "Lines: the null's 95th percentiles."),
                            ref_line=float(np.median(N[4])), ref_line_text="median null SNP (brain)",
                            scatter_lines=(tb95, brain95))
    sample = rng.choice(len(ns), min(150, len(ns)), replace=False)
    plot_summ = ls + [ns[i] for i in sample]
    size_d = {(args.lead_set, k[1]): dict(zip(use, Lsz[i])) for i, k in enumerate(lead_keys)}
    signed_d = {(args.lead_set, k[1]): dict(zip(use, Ln[i])) for i, k in enumerate(lead_keys)}
    tp.plots(plot_summ, lp, ld, categories, size_d, signed_d, use, track_cat, fargs, out, stem, brain95, None)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # null calibration figure
    order_c = sorted(categories, key=lambda c: meds[c])
    fig, ax = plt.subplots(figsize=(7.2, 0.26 * len(order_c) + 1.6))
    for i, c in enumerate(order_c):
        v = N[0][:, ci[c]] / allmed
        q = np.percentile(v, [25, 50, 75])
        ax.plot([q[0], q[2]], [i, i], color="#9a9a9a", lw=5, solid_capstyle="butt")
        ax.plot(q[1], i, "o", color=tp.BLUE if c == "CNS" else tp.INK, ms=5)
    ax.axvline(1, color=tp.AXIS, ls="--", lw=0.8)
    ax.set_yticks(range(len(order_c)), [f"{c.replace('_', ' ')} ({n_per_cat[c]})" for c in order_c], fontsize=7)
    ax.set_xlabel("null SNPs' category size ÷ median category (dot = median, bar = middle 50%)")
    ax.set_title(f"{tag}: is the null flat across tissues? (max/min of medians {spread:.2f}x)",
                 loc="left", fontsize=9)
    ax.grid(True, axis="x", color=tp.GRID, lw=0.5)
    fig.tight_layout()
    fig.savefig(out / f"{stem}_null_calibration.png", dpi=200)
    plt.close(fig)
    # enrichment figure
    eo = sorted(enr, key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(7.2, 0.26 * len(eo) + 1.6))
    ax.barh(range(len(eo)), [x[1] * 100 for x in eo], color=[tp.BLUE if x[0] == "CNS" else "#9a9a9a" for x in eo],
            height=0.6)
    ax.axvline(5, color=tp.INK, ls="--", lw=0.8)
    ax.text(5.3, -0.9, "5% expected", fontsize=7)
    ax.set_yticks(range(len(eo)), [x[0].replace("_", " ") for x in eo], fontsize=7)
    ax.set_xlabel(f"% of the {len(lead_keys)} SCZ leads above the null's 95th percentile in the category")
    ax.set_title(f"{tag}: in which tissues do SCZ leads exceed ordinary variants?",
                 loc="left", fontsize=9)
    ax.grid(True, axis="x", color=tp.GRID, lw=0.5)
    fig.tight_layout()
    fig.savefig(out / f"{stem}_category_enrichment.png", dpi=200)
    plt.close(fig)

    log(f"\nWritten to {out}/")
    (out / f"{stem}.log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
