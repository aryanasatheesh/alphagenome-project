#!/usr/bin/env python3
"""Shared loading and definitions for the quantile diagnostics (Dec 7, 2026).

Normalisation (after): matched quantile. In each track, a variant's |s| is
replaced by q = the share of the 518 null SNPs with a smaller |s| in that track
(null SNPs themselves leave-one-out), from matched_profiles.py
--transform quantile --pattern shared --factor global.
Before: the raw ISM score |s| (log2 fold change, risk-oriented sign).

Definitions (fixed on Dec 7, before these figures were made):
  category size  = mean over the category's tracks
  brain size     = CNS category size
  body size      = average of the 13 body categories' sizes (each category
                   counts once, however many tracks it has)
  tilt (after)   = brain size - body size, on the quantile scale (bounded, so a
                   variant large everywhere is ~1 in both and shows no tilt)
  tilt (before)  = log2(brain size / body size) on raw |s| (on the unbounded
                   raw scale a difference would favour variants large everywhere)
  brain-leaning  = tilt above the null's 95th percentile
  brain-specific = brain-leaning AND brain size above the null's 95th percentile
                   (tilt alone can flag variants that are ordinary in brain but
                   unusually small in body)
Each threshold is the null's 95th percentile of the same measure, computed
separately before and after. Null SNPs' own calls are leave-one-out (each
judged against the other 517).
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tissue_profiles as tp  # noqa: E402


def one(folder, suffix):
    f = sorted(Path(folder).glob(f"*{suffix}"))
    if not f:
        sys.exit(f"No *{suffix} in {folder}: run matched_profiles.py --mode matched --transform quantile first")
    return f[0]


def load(norm_dir):
    """Returns a namespace-like dict with per-variant x per-track matrices and track metadata."""
    summ = {(r["set"], r["rsid"]): r for r in tp.read_tsv(one(norm_dir, "_snp_summary.tsv"))}
    q, a, sg, cat_of, name_of = defaultdict(dict), defaultdict(dict), defaultdict(dict), {}, {}
    for r in tp.read_tsv(one(norm_dir, "_track_values.tsv")):
        k, t = (r["set"], r["rsid"]), int(r["track_index"])
        q[k][t] = float(r["size"])
        a[k][t] = float(r["abs_score"])
        x = float(r["signed"])
        sg[k][t] = np.sign(x) if np.isfinite(x) else 0.0      # 2 null SNPs have no risk direction (GWAS effect 0)
        cat_of[t] = r["tissue_category"]
        name_of[t] = r.get("biosample_name", "")
    tracks = sorted(cat_of)
    keys = sorted(q)
    tcat = np.array([cat_of[t] for t in tracks])
    cats = sorted(set(tcat), key=lambda c: (c not in tp.NEURAL_CATS,
                  tp.NEURAL_CATS.index(c) if c in tp.NEURAL_CATS else 0, c))
    body_cats = [c for c in cats if c not in tp.NOT_BODY]
    Q = np.array([[q[k][t] for t in tracks] for k in keys])
    A = np.array([[a[k][t] for t in tracks] for k in keys])
    SIGN = np.array([[sg[k][t] for t in tracks] for k in keys])
    return {"summ": summ, "keys": keys, "lead": np.array([k[0] != "null" for k in keys]),
            "tracks": tracks, "tcat": tcat, "cats": cats, "body_cats": body_cats,
            "names": [name_of[t] for t in tracks], "Q": Q, "A": A, "S": SIGN * A, "SIGN": SIGN}


def cat_means(M, tcat, cats):
    return np.column_stack([M[:, tcat == c].mean(1) for c in cats])


def above_null95(x, lead):
    """x > null's 95th percentile. Leads: against all null SNPs; null SNPs: against the other null SNPs."""
    nv = x[~lead]
    out = np.zeros(len(x), bool)
    out[lead] = x[lead] > np.percentile(nv, 95)
    idx = np.where(~lead)[0]
    for j, i in enumerate(idx):
        out[i] = x[i] > np.percentile(np.delete(nv, j), 95)
    return out


def null_pct(x, lead):
    """Percentile of each value among the null SNPs (null SNPs leave-one-out), 0-100."""
    nv = np.sort(x[~lead])
    lo, hi = np.searchsorted(nv, x, "left"), np.searchsorted(nv, x, "right")
    p = (lo + hi) / 2 / len(nv)
    p[~lead] = (lo[~lead] + 0.5 * (hi[~lead] - lo[~lead] - 1)) / (len(nv) - 1)
    return 100 * p


def measures(D):
    """Brain size, body size, tilt and calls, before (raw |s|) and after (quantile)."""
    tcat, cats, body, lead = D["tcat"], D["cats"], D["body_cats"], D["lead"]
    out = {}
    for tag, M in (("before", D["A"]), ("after", D["Q"])):
        C = cat_means(M, tcat, cats)
        brain = C[:, cats.index("CNS")]
        bodym = C[:, [cats.index(c) for c in body]].mean(1)
        if tag == "before":
            tilt = np.log2(brain / bodym)
        else:
            tilt = brain - bodym
        big = above_null95(brain, lead)
        lean = above_null95(tilt, lead)
        out[tag] = {"C": C, "brain": brain, "body": bodym, "tilt": tilt,
                    "brain_thr": float(np.percentile(brain[~lead], 95)),
                    "tilt_thr": float(np.percentile(tilt[~lead], 95)),
                    "brain_big": big, "leaning": lean, "specific": big & lean,
                    "brain_pct": null_pct(brain, lead), "tilt_pct": null_pct(tilt, lead),
                    "overall": M.mean(1)}
    b, a = out["before"]["specific"], out["after"]["specific"]
    out["status"] = np.where(b, np.where(a, "stays", "normalised_away"), np.where(a, "grew", "neither"))
    return out
