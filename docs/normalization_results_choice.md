# Normalisation against the matched null: results (Dec 4, 2026; steps E–F)
 
**Inputs:**
- leads: 173 SCZ leads (all-folds; 173/173 scored; the 10 pilots reproduce their earlier scores exactly)
- null: 518 null SNPs; 198 main DNase tracks
- bins: genome-wide edges
**Code:**
- `phase2/matched_profiles.py` (new)
- `phase2/compare_normalisations.py` (new)
- `phase2/tissue_profiles.py`: plot labels can be overridden. Old methods give byte-identical outputs, figures included.
## Correction to the Dec 4 ruler note
The 173 SCZ leads' typical per-SNP effect (median 0.0295) **equals the null's** (0.0291). Only the tail is slightly heavier (90th percentile 0.104 vs 0.097).
- The 10 pilots (median 0.052) were not representative of the leads.
- T1D leads (0.048, n = 20) are larger, so the T1D-ruler conclusion stands.
- Most SCZ lead SNPs themselves don't change predicted accessibility much. That fits leads often being tags of a nearby causal variant (LD), not the causal variant itself.
## Validation: does normalisation make ordinary variants look the same in every tissue?
Measure: max/min, across categories, of the null SNPs' median category size.
 
| Transform | All categories | Categories with ≥ 5 tracks |
|---|---|---|
| Raw | 1.56× | 1.36× |
| Matched ratio (\|score\| ÷ P(track) × F) | 1.46× | 1.31× |
| **Matched quantile** (rank vs the null in the same track) | **1.07×** | **1.06×** |
 
- **Ratio scaling barely helps.** Tracks differ in the *shape* of their null distribution (how heavy-tailed: mean/median ranges 1.9–3.0 across categories), not only in loudness. One scale number per track can't equalise shapes.
- **Quantile against the pooled matched null makes every track's null identical** by construction. It passes the validation set in the Dec 3 plan ("the null should be centred and flat across categories").
- **Not pre-registered:** choosing quantile is a post-hoc decision, justified by the stated validation criterion. Flag it as such.
## Sensitivity: within the quantile family, the open choices don't matter
Agreement on leads' specificity percentiles:
 
| Variation | Spearman | Top-10 most brain-specific leads |
|---|---|---|
| Factor per row | 0.999 | identical |
| Factor per cell | 0.996 | identical |
| Distance-specific pattern (near vs far) | 0.999 | identical |
 
- This resolves the borderline near-vs-far caveat from D3.
- With a global factor, matched quantile = quantile against the matched null. Matching enters through the null's composition, not a scale.
**Ratio vs quantile disagree on individual leads:** specificity Spearman 0.85, top-10 overlap 2–3/10.
- Ratio keeps magnitude, so a few very large track effects dominate.
- Quantile asks where an effect sits relative to ordinary variants in each track, so it is capped at the null's maximum.
## Set-level results: share of 173 leads above the null's 95th percentile (5% expected)
 
| Transform | CNS | Brain specificity (brain − body mean) |
|---|---|---|
| Raw | 9.8% (p 0.006) | 12.1% (p 0.0002) |
| Matched ratio | 11.6% (p 0.0005) | 11.0% (p 0.001) |
| **Matched quantile** | **10.4% (p 0.003)** | **8.1% (p 0.05)** |
 
- **Under quantile, leads exceed the null in many tissues, not only brain.** Top categories: stem-cell-derived other 11.0%, CNS 10.4%, retina 10.4%, immune 9.2%, kidney 8.7%. CNS is among the highest, but its difference from the others isn't significant: with 173 leads, the binomial SE is about 2.3 points.
- **Interpretation:** SCZ leads are roughly 2× enriched for unusually large predicted accessibility effects, broadly, with brain and other neural categories among the strongest. Brain-*specific* enrichment is modest: 8–12% vs 5%.
- **Not established:** Choo's working expectation, that leads "stand out in brain" after normalisation, is supported only modestly at the set level.
## Leads brain-leaning under both ratio and quantile (specificity ≥ null 95th percentile in both)
- **rs11807834 (nearest GALNT2):** #1 raw/ratio, #7 quantile; brain_specific in both; brain at the null's 97.5th percentile. The most robust.
- **rs2238057 (CACNA1C):** a known SCZ gene; top body tissue = heart in both. CACNA1C encodes the Cav1.2 calcium channel, expressed in brain and heart, which is a natural concordance test.
- **rs16867571 (MEF2C-AS1):** MEF2C is a neuronal transcription factor and a known SCZ/neurodevelopmental gene.
- **rs17016552 (CTNNA2), rs56335113, rs1198588, rs77502336 (GRAMD1B).**
- Caveats:
  - rs1198588 was unstable between weights (Nov 23).
  - The nearest gene comes from the annotation and is not necessarily the target.
  - Directions for palindromic SNPs are strand-assumed.
## Candidate for the biology proof of concept (step G)
- **rs2238057 / CACNA1C:** a profile of brain + heart against a gene expressed in brain + heart.
- **Or rs11807834:** the most robust brain-specific profile. The nearest gene, GALNT2, is best known for liver/lipid traits, which makes it a test of "nearest gene ≠ target gene".
- Choose with Choo.
## Next
1. Step G biology example.
2. ATAC equivalent (no CNS tracks, so neural-model tracks only).
3. Credible-set / fine-mapped variants instead of lead SNPs (leads are often tags).
4. T1D leads through the same null (reuse check).
5. Model robustness (folds 0–3python3 phase2/score_tracks.py --scores lead=results/ism/scz_leads173_allfolds_ism_scores.tsv \
  null500=results/ism/null_scz_common_n500_ism_scores.tsv \
  poolD4M4=results/ism/pool_scz_tss_D4_M4_n20_ism_scores.tsv --outdir results/summaries/matched
python3 phase2/matched_profiles.py --mode raw --transform ratio --outdir results/profiles/raw
python3 phase2/matched_profiles.py --mode matched --transform ratio
python3 phase2/matched_profiles.py --mode matched --transform quantile
python3 phase2/matched_profiles.py --mode matched --transform quantile --factor cell        # sensitivity
python3 phase2/matched_profiles.py --mode matched --transform quantile --pattern distance   # sensitivity
python3 phase2/compare_normalisations.py --run "Raw=results/profiles/raw" \
  --run "Matched ratio=results/profiles/matched_ratio_shared_global" \
  --run "Matched quantile=results/profiles/matched_quantile_shared_global"
python3 phase2/plot_raw_scores.py \
  --set "Null (518)=results/ism/null_scz_common_n500_ism_scores.tsv+results/ism/pool_scz_tss_D4_M4_n20_ism_scores.tsv" \
  --set "Random controls (10)=results/ism/control_allfolds_ism_scores.tsv" \
  --set "T1D leads (20)=results/ism/t1d_control20_allfolds_ism_scores.tsv" \
  --set "SCZ leads (173)=results/ism/scz_leads173_allfolds_ism_scores.tsv") for the brain-leaning leads.

  # Normalisation choice and Step 2 redo (Dec 7, 2026)

**Context:** Choo left the choice of ruler/normalisation to us ("our discretion, based on the analysis").
**Status:** quantile adopted as primary (Aryana agreed Dec 7). Steps 1–2 redone; results at the bottom.

## Decision: quantile as the primary normalisation; ratio kept as a companion

**Quantile:** each lead's |s| in a track is converted to the share of the 518 null SNPs with a smaller |s| in that track (null itself leave-one-out). With a global factor, this is the same as ranking raw |s| against the null.

**Why quantile:**
1. **It is the only method that passes the validation we set before seeing results:** the null should look flat across tissues.
   - Unevenness of the null's median category size: raw 1.56×, ratio 1.46×, quantile 1.07×.
   - Ratio fails because tracks differ in the shape of their null distribution, not just in loudness. Confirmed in 2qa below.
2. **It answers the actual question:** is this variant unusual compared with ordinary variants, in this sample?
3. **It is robust to the open choices.** Factor (global/row/cell) and pattern (shared/near-far) change lead specificity by Spearman ≥ 0.996, with an identical top 10.
4. **The bounded scale removes the "big everywhere" bias** of brain − body differences.

| Lead | Brain q | Body q | Specificity percentile vs null |
|---|---|---|---|
| SPOCK3 rs1427633 | 0.95 | 0.84 | 0.81 |
| ZSCAN2 rs11638554 | 0.79 | 0.78 | 0.54 |
| ERBB4 rs1384292 | 0.99 | 0.94 | 0.65 |

**Costs and mitigations:**
- **Ceiling at the null's maximum.**
  - Only 0.4% of lead × track values hit it, but the top leads' brain tracks do: rs11807834 has 3/16 brain tracks capped.
  - Its brain effect, about 5× the null's cut-off under ratio, becomes only the 97th percentile under quantile.
  - So report raw s (and ratio z) as a magnitude companion for top hits.
- **Resolution is limited by 518 null SNPs.** That is fine for 95th-percentile calls.
- **Less intuitive than "divide by a ruler".** Explain it as a percentile against ordinary variants.

## Definitions (fixed before the rerun; implemented in `phase2/diag_quantile_common.py`)
- **Category size:** mean q over the category's tracks.
- **Body size:** average of the 13 body categories (each counted once). This matches `matched_profiles.py`.
- **Tilt:**
  - after: brain − body (quantile)
  - before: log2(brain/body) on raw |s|
- **Thresholds:** brain-leaning = tilt above the null's 95th percentile. Brain-specific = brain-leaning AND brain size above the null's 95th percentile.
- **Null SNPs' own calls** are leave-one-out.

## PINNED for the final pipeline design: method may depend on the GWAS input
Things that can differ by GWAS:
- **Lead features outside the null's coverage** (rarer variants, very close to TSS, other ancestry).
- **Where the null is drawn from:** that GWAS's non-associated SNPs (p > 0.5); the ancestry and MAF reference panel.
- **Lead effect sizes vs the null ceiling.** T1D leads have median 0.048 vs 0.029 for SCZ, so more values would hit the quantile ceiling.
- **Target tissue.** It is brain for SCZ but immune/pancreas for T1D, so the "brain" category should be a parameter.

**Design implication:** a per-GWAS calibration stage with fixed, automatic decision rules:
1. **Coverage:** do the leads fall in bins the null covers?
2. **Shared pattern / bin factor tests:** reuse the null where valid.
3. **Null flatness validation** for the chosen transform.
4. **Ceiling check:** the share of lead values beyond the null's maximum. If it is above a threshold, score more null SNPs or use tail extrapolation, and report ratio magnitude.

## Results of the quantile rerun (Dec 7)
**Scripts:**
- `phase2/diag_quantile_common.py` (ba4857c5fe189501559bf5c0c4648eb7)
- `phase2/plot_diagnostic_heatmaps_quantile.py` (1b5d706d5429eab7d9f5ec083d314517)
- `phase2/plot_normalisation_changes_quantile.py` (f8afbc759e4bc5e5a8832060cf6b00ec)
- Input: `results/profiles/matched_quantile_shared_global`.
- Calls agree exactly with `matched_profiles.py`'s brain_null_pct / specificity_null_pct.

**Counts, 173 leads (null rate in brackets):**

| | Before (raw) | After (quantile) |
|---|---|---|
| Brain size unusual | 17 (5.2%) | 18 (5.2%) |
| Brain-leaning (tilt) | 11 (5.0%) | 14 (5.2%) |
| Brain-specific (both) | 2 (0.6%) | 2 (0.4%) |

- **Brain-specific after:** rs11807834 (GALNT2 locus; both before and after) and rs56335113 (gained).
- **Brain-specific before only:** rs17016552 (CTNNA2). Its brain percentile went 96 → 91.
- **Brain-leaning only after (brain percentile):**
  - MEF2C-AS1 90, CTNNA2 91, CACNA1C 92, KCNG2 90, rs58120505 88, rs1198588 86, CACNB2 84, GPM6A 83, RGS6 80, GRAMD1B 77, rs4672366 62, MYT1L 47.
  - Several sit just under the strict brain-size bar.
- **Block averages (quantile brain / body):**
  - brain-specific 0.88 / 0.57
  - tilt-only 0.69 / 0.42 (body *below* typical)
  - other leads 0.52 / 0.51
  - null 0.50 / 0.49
- **Possible biology:** variants in brain-specific open chromatin may have smaller-than-typical effects in body tissues, where that region is closed. To consider before treating "small in body" as a loophole.

**2qa (where effects grow):** middle (null median) and tail (null 95th) loudness agree only r = 0.51 across tracks. The null's 95th/median ratio per track ranges 3.3–15×.
- Brain is quiet, more so in the tail:

| Brain vs body | Scaling |
|---|---|
| Middle | 1.21× |
| Tail (what decides "unusual") | 1.44× |

- Immune is also boosted in the tail (1.52).
- Heart, skeletal muscle, lung, stromal and eye anterior are heavy-tailed and shrink in the tail.

**2qb (crossing the lines):** lead crossings are about the null's own re-measuring noise.
- Tilt: leads 1 lost, 4 gained, of 173; null 12 lost, 13 gained, of 518.
- Brain size: leads 4 lost, 5 gained; null 11 / 11.
- Tilt percentile before vs after, leads: r = 0.90.

**2qc (movers):**
- **Largest tilt rises** are broad, large variants pulled to the middle by the ceiling: rs4779050 AP3B2 (3 → 67, above the null in 11/17 tissues), rs2710323 ITIH1 (5 → 44, 16/17), rs7632834 TBC1D5 (24 → 70).
- **Largest falls:** rs2053079 ZNF536 (72 → 21), rs1451488, rs61857878.
- **Brain-specific profiles:**
  - GALNT2 locus: above the null in CNS and retina.
  - CTNNA2: retina only after.
  - rs56335113: CNS only.

**Open (for discussion, not changed post hoc):** the joint 95th × 95th rule is strict (null rate 0.4%). Report the strict call as the headline, plus the tilt-only list with brain percentiles as candidates. Set-level tests (Step 3) are better powered than per-lead calls.
 