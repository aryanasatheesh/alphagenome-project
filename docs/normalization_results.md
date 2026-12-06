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
 