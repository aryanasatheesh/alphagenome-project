#!/usr/bin/env python3
"""Shared choices for the Step 4 sanity check (Dec 8, 2026).

Variants (chosen by fixed rules, Dec 8):
  rs11807834  lead, brain-specific before and after (GALNT2 locus)
  rs56335113  lead, became brain-specific after normalisation
  rs17016552  lead, brain-specific only before normalisation (CTNNA2)
  rs2238057   lead, brain-leaning; biology candidate (CACNA1C)
  rs2600490   lead with the broadest effect: above the null in the most tissues (DLGAP2)
  rs77373580  null SNP whose overall raw effect is closest to the null median ("typical")
  rs500000    null SNP with the largest overall raw effect

Tracks shown for each variant in the signal plots (from its own per-track |s|,
main-analysis DNase tracks only):
  brain, largest |s| / brain, median |s| / body, largest |s| / body, median |s|
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tissue_profiles as tp  # noqa: E402

VARIANTS = [
    ("rs11807834", "lead", "brain-specific before and after"),
    ("rs56335113", "lead", "brain-specific only after"),
    ("rs17016552", "lead", "brain-specific only before"),
    ("rs2238057", "lead", "brain-leaning; biology candidate"),
    ("rs2600490", "lead", "broadest lead (above the null in every tissue)"),
    ("rs77373580", "null", "typical null SNP"),
    ("rs500000", "null", "null SNP with the largest effect"),
]

NOT_BODY = tp.NOT_BODY          # same body definition as every other analysis


def dnase_tracks(meta_path):
    """Main-analysis DNase tracks: {track_index: (biosample_name, tissue_category)}."""
    out = {}
    with open(meta_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["output_type"].upper() == "DNASE" and r["main_analysis"] == "True":
                out[int(r["track_index"])] = (r["biosample_name"], r["tissue_category"])
    return out


def pick_tracks(abs_s, tracks):
    """abs_s: {track_index: |s|}. Returns [(label, track_index)] for the four signal panels."""
    def pick(ids, how):
        v = np.array([abs_s[t] for t in ids])
        if how == "top":
            return ids[int(np.argmax(v))]
        return ids[int(np.argmin(np.abs(v - np.median(v))))]
    brain = [t for t, (_, c) in tracks.items() if c == "CNS"]
    body = [t for t, (_, c) in tracks.items() if c not in NOT_BODY]
    return [("brain, largest effect", pick(brain, "top")), ("brain, median effect", pick(brain, "median")),
            ("body, largest effect", pick(body, "top")), ("body, median effect", pick(body, "median"))]
