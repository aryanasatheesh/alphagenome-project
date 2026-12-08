# Step 4: sanity check of the model output (Dec 8, 2026)
 
## Scripts
| Script | md5 | What it does |
|---|---|---|
| `phase2/sanity_common.py` | 95cc5312878541890bfcb8ab54270aaf | Variant list and track-picking rule |
| `phase2/plot_sanity_tracks.py` | eea879e6691d5df2452f37aecd05ebdd | 4a: every track, raw s and quantile, for 7 variants |
| `phase2/plot_sanity_signal.py` | **48a5fef04d1555c416781578ace880a8** (v3) | 4b: predicted DNase around each variant; runs on the Mac |
 
**About `plot_sanity_signal.py`:**
- It imports `run_ism_pilot.py` helpers, so the sequence, alleles, window and score are the same as in the scoring runs.
- It checks that it reproduces the stored scores (warning if the difference is above 1e-3).
- It logs s recomputed without the central 21 bp (variant ± 10 bp).
**Version history:**
- v1 (af4465dd…): run on the Mac on Dec 8.
- v2 (cb9ee334…): 25 bp moving average with a grey fill. Its ±10 kb row was misleading: the thin grey spikes vanished when drawn, so the non-risk allele looked lower everywhere.
- v3: signal rows are means per display bin (100 bp for ±10 kb, 20 bp for ±2 kb), both alleles drawn as lines. The difference row is still every bp. Redraw with `--replot`.
## Variants (fixed rules)
| Variant | Set | Why it was chosen |
|---|---|---|
| rs11807834 | lead | Brain-specific before and after (GALNT2 locus) |
| rs56335113 | lead | Brain-specific only after normalisation |
| rs17016552 | lead | Brain-specific only before normalisation (CTNNA2) |
| rs2238057 | lead | CACNA1C candidate |
| rs2600490 | lead | Broadest lead: above the null in all 17 tissues (DLGAP2) |
| rs77373580 | null | Overall raw effect closest to the null median |
| rs500000 | null | Largest overall raw effect |
 
**Tracks drawn in 4b:** for each variant, the brain track with the largest |s|, the brain track with the median |s|, and the same two for body tracks.
 
## 4a findings (from stored scores)
- **Effects cluster by tissue.** Tracks from the same tissue agree; there is no random single-track noise.
- **rs11807834:** the magnitude is dominated by two cerebellar tracks (cerebellar cortex +2.21; another at about +1.5). Other brain tracks are modest but above most null SNPs. Body is small.
- **rs56335113:** closes chromatin in all brain tracks and strongly in kidney tracks (renal pelvis −0.23), so it is brain + kidney. It counts as brain-specific because kidney is one of 13 body tissues.
- **rs17016552:** the brain effect is carried by a few tracks. Body is flat.
- **rs2238057:** positive in cerebellum, heart and skeletal muscle, matching Cav1.2 expression.
- **rs2600490:** about −0.15 in every track (Choo's "change everywhere" case). Correctly not called brain-specific.
- **rs77373580:** small everywhere.
- **rs500000:** large in nearly every tissue except immune. Size alone is not evidence of trait relevance.
## 4b findings (real model run on the Mac, Dec 8)
- **Reproducibility:** for all 28 panels, s = stored = s_check (recomputed from the saved signal), to 4 decimals. The pipeline is deterministic with the all-folds weights.
- **Locality:**
  - In every variant and track, the risk − non-risk difference is concentrated around the variant, mostly inside the 501 bp window.
  - It returns to about 0 within roughly ±1 kb.
  - No diffuse changes and no edge effects.
- **The mutated base itself contributes little:**
  - With the central 21 bp left out, scores change by under 0.01 for all leads and the typical null SNP.
  - rs500000 drops 8–12% (brain 0.99 → 0.92; cardiac muscle 1.59 → 1.41). About 90% of even its score comes from the surrounding 500 bp.
- **rs11807834 (cerebellar cortex):** a peak right at the variant that the risk allele raises strongly. This is a real local opening of a cerebellum peak. Elsewhere the change is small. In dermal fibroblast, part of the change lies just right of the window.
- **rs56335113:** spinal cord and renal pelvis peaks at the variant, lowered by the risk allele.
- **rs17016552:** a modest, diffuse brain signal at the variant, reduced by the risk allele inside the window.
- **rs2238057:** the strongest nearby peak (about −1.3 kb, outside the window) is unchanged. The score comes from a small adjacent peak (+50 to +200 bp) that the risk allele raises in cerebellum and muscle. A real but weak element.
- **rs2600490:** the variant sits in a low-signal valley in every track; the risk allele lowers it slightly. A uniform, non-tissue-specific dip, not a peak change.
- **rs77373580:** a small sharp dip at the variant.
- **rs500000:** a narrow gain centred on the variant in every tissue, mostly from the ±100 bp bump rather than the base itself.
- **Verdict:** the sanity check passes. Model output is local, reproducible and tissue-coherent. The GALNT2-locus cerebellum effect is a genuine peak change.
 