# Ruler decision from the matched null (Dec 4, 2026)

**Data:** 518 null SNPs (498 random common + the 20-SNP D4_M4 pool), all-folds, 198 main DNase tracks.
- Bins use genome-wide edges (MAF ≥ 5%; MAF 0.098 / 0.169 / 0.259 / 0.373; |TSS| 22.5 / 62.4 / 147.8 / 369.6 kb).
- 11–30 null SNPs per cell; 88–118 per row or column.
- Scripts: `phase1/genomewide_edges.py`, `phase2/null_ruler_analysis.py`, `phase2/plot_raw_scores.py`.

**Decision rule (fixed Dec 3, before looking):** see `plan_after_nov25_meeting.md`, step D.

## Results
**B, checks:** all 518 usable.
- Per-SNP mean |score| is heavy-tailed: median 0.029, max 19.5× the median.
- With 518 SNPs, the largest SNP supplies a median 4% of a track's sum (28% with the 20-SNP pool).
- The pool matches the random SNPs in the same cells (median size 0.0303 vs 0.0301).

**C, raw scores:** typical per-SNP effect, median:

| Set | Median per-SNP effect |
|---|---|
| null | 0.029 |
| random controls | 0.037 |
| T1D leads | 0.048 |
| SCZ pilots | 0.052 |

- Track loudness for ordinary variants spans 3.5-fold (0.40–1.41 × the median track).
- **CNS tracks are among the quietest** (median 0.85; only vascular is lower). Endocrine, embryonic, reproductive, digestive and liver run about 1.13–1.25.
- So raw scores understate brain effects relative to most body tissues; normalisation should raise brain.
- Spread within a category is also large (CNS 0.44–1.18), so normalising per track, not per category, matters.

**D1, estimator:** split-half reliability, stepped up to 518 SNPs:

| Estimator | Reliability |
|---|---|
| **trim10 (chosen)** | **0.938** |
| median | 0.920 |
| scaled_median | 0.905 |
| mean | 0.882 |
| scaled_mean | 0.854 |

**D2, SNPs needed for a stable track pattern:**
- n = 20 → 0.40; n = 100 → 0.74; n = 250 → 0.89; all 518 → 0.94.
- About 120 SNPs are needed for 0.8 and about 270 for 0.9.
- **Per-bin rulers of 10–20 SNPs cannot work.** Per-bin rulers at 0.8 would need about 25 × 120 = 3,000 scored null SNPs.

**D3, shared pattern?**
- Group vs rest, disattenuated r: MAF rows 0.93–1.10; distance columns 0.85–1.02. Median 0.98, minimum 0.85 (D5).
- No group differs from random groups of its size (permutation p 0.12–0.85).
- → **Rule outcome: SHARED PATTERN.** Ruler R(bin, track) = P(track) × F(bin).
- **Caveat:** the direct D1 (nearest TSS) vs D5 (farthest) comparison is borderline. r = 0.55, against random pairs with median 0.78 and 5th percentile 0.54; disattenuated 0.72.
  - This hints that promoter-proximal and distal variants differ somewhat in tissue pattern, as the biology would predict, but ~100 SNPs per group can't resolve it.
  - Step E adds a sensitivity analysis with a distance-specific pattern.

**D5, bin factors:**
- Cells don't differ more than chance (permutation p = 0.46).
- Per-cell F is very noisy: the 95% CI width is a median 93% of the estimate.
- Weak trend: near-TSS rows D1–D2 ≈ 0.033–0.036 vs D4–D5 ≈ 0.027–0.028 (overlapping CIs); MAF columns flat (0.029–0.035).
- Among common (≥ 5%) non-associated variants, MAF and TSS distance barely change typical effect size. A per-cell factor would mostly add noise.

## Proposal (needs Choo, since the rule didn't cover F)
- **Track pattern:** P(track) from all null SNPs (trim10).
- **Bin factor:** a single global factor, or one per distance row (the only hint of a trend). Per-cell factors as a sensitivity check. Then R(bin, track) is effectively P(track) × constant.
- **Matching still matters,** but for a different reason than expected. It guarantees the null resembles the leads (which differ from random variants in MAF and TSS distance), and it lets us check the pattern is shared. Within the common range it changes the scale very little.
- **Sensitivity in step E:** (1) per-cell F; (2) distance-specific pattern (near vs far).