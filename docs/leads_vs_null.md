# Step 3: do SCZ leads look systematically different from the null? (Dec 7, 2026)

**Script:** `phase2/plot_leads_vs_null.py` (md5 7942c3a6bdcb29a790197842abbf683e)
- Inputs: `results/profiles/matched_quantile_shared_global` and `phase1/data/bins_genomewide_maf05_tss.json`.
- Outputs: `diag3a_distributions.png`, `diag3b_tissue_enrichment.png`, `diag3c_bin_composition.png`, `diag3_tests.tsv`, `diag3_tissues.tsv`, `diag3.log.txt`.

## Design (fixed in the script header before running)
- **Comparison:** 173 leads vs 518 null SNPs, raw |s| and quantile.
- **Measures:**
  - overall size (17 tissues with ≥ 3 tracks, each counted once)
  - brain size
  - body size (13 body tissues, each counted once)
  - tilt
- **Tests:**
  - median difference (two-sided)
  - share of leads above the null's 95th percentile (one-sided; 5% expected)
  - for tilt, also the share below the null's 5th percentile
  - per-tissue tail shares
  - brain share minus the average body-tissue share
- **p-values:** 10,000 label permutations, plain and within the 25 frequency × gene-distance bins.
- **Primary outcomes (within-bin p):**
  - quantile brain tail
  - quantile tilt tail
  - brain-minus-body contrast

## Results

**Bin composition (descriptive):**
- Leads are closer to genes: 31% vs 17% within 23 kb of a TSS.
- Leads are more common: 36% vs 22% with MAF > 0.37; 6% vs 20% with MAF < 0.10.
- Reweighting the null to the leads' bin mix, or permuting within bins, changes the results very little.
- So composition does not explain the results.

**Centre (typical lead vs typical null):** no difference on any measure.
- Overall raw 0.97× (p 0.71); brain raw 1.07× (p 0.51); quantile medians within 0.03.
- Tilt is shifted slightly toward brain (quantile +0.024, p 0.06; raw +0.13 log2, p 0.09), not significant.

**Upper tail:**

| Measure | Leads above the null's 95th | p (within bin) |
|---|---|---|
| Brain size, quantile | **10.4%** | **0.0095** |
| Brain size, raw | 9.8% | 0.023 |
| Overall, quantile | 7.5% | 0.11 |
| Body, quantile | 8.1% | 0.050 |
| Tilt, quantile | 8.1% | 0.13 (primary, not significant) |
| Tilt below 5th (body-leaning) | 4.6% | 0.65 |

**Per tissue (quantile; Bonferroni p < 0.0029; none pass):**
- stem-cell-derived other 11.0% (p 0.004)
- CNS 10.4% (0.0095)
- retina 10.4% (0.009)
- immune 9.2% (0.03)
- kidney 8.7% (0.035)
- neural stem 8.1% (0.04)
- heart, liver, lung and PNS ≈ 5% (no excess)
- **Brain minus average body tissue:** +3.5 points (p 0.019, primary, significant).

## Interpretation
- **The typical SCZ lead SNP looks like an ordinary variant.** This is consistent with most leads being LD tags rather than the causal variant.
- **A minority of leads carry unusually large predicted accessibility effects.** About 2× the null rate in brain, i.e. roughly 9 leads beyond chance.
- **The excess is strongest in brain and neural tissues** (CNS, retina, neural stem), but stem-cell-derived and immune tissues show similar excesses.
- **Brain's excess is modestly larger than body's on average** (p 0.019).
- **Per-lead brain-over-body tilt is not significantly enriched.** The brain signal shows up as "bigger in brain" more than as "brain instead of body".
- **Implication:** fine-mapped / credible-set variants (parked item) would likely sharpen any brain signal, because leads dilute it with tags.