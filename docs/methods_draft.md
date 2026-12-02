# Methods Draft
**AlphaGenome Variant Effect Project · Aryana Satheesh · Luo Lab**

This document contains thesis-ready methods prose, built incrementally from the lab notebook after each completed phase. It is not meant to be complete until the project is finished — sections are added as work is done. Each section includes the biological reasoning behind methodological choices, so they can be adapted directly into a thesis or paper methods section.

---
 
### 1. GWAS data acquisition
 
#### 1.1 Choice of GWAS dataset
 
We used summary statistics from the Psychiatric Genomics Consortium wave 3 schizophrenia GWAS (PGC3; Trubetskoy et al., 2022, Nature; PubMed 35396580), the largest schizophrenia GWAS conducted to date. The PGC3 meta-analysis combined data from multiple international cohorts and identified 270 distinct risk loci across ancestries. Summary statistics were downloaded from the PGC data repository (https://doi.org/10.6084/m9.figshare.19426775).
 
We used the European ancestry subset (`PGC3_SCZ_wave3.european.autosome.public.v3.vcf.tsv.gz`), which includes approximately 53,386 cases and 77,258 controls (effective sample size ≈ 58,749). This dataset contains 7,659,767 SNPs, of which 20,457 reach genome-wide significance (p < 5 × 10⁻⁸).
 
An earlier version of this analysis used the 2018 CLOZUK+PGC2 GWAS (scz2018clozuk; 8,064,800 SNPs, 18,088 genome-wide significant), but was updated to PGC3 to take advantage of the larger sample size and correspondingly greater number of discovered risk loci (173 independent loci in European after our filtering, compared to 141 from the 2018 data).
 
#### 1.2 Choice of ancestry subset
 
The European ancestry subset was chosen for several reasons. First, linkage disequilibrium (LD) patterns — which determine how we define independent loci through clumping — are population-specific, and using a single-ancestry analysis avoids confounding LD structures from different populations in the clumping procedure. Second, downstream reference panels and functional annotations are most complete for European ancestry data. Third, the European subset is directly comparable to our earlier analysis using the 2018 CLOZUK+PGC2 GWAS (also European ancestry), enabling cross-study validation of the pipeline.
 
Importantly, the ISM analysis itself is ancestry-agnostic: AlphaGenome is a sequence-to-function model that predicts chromatin accessibility from DNA sequence alone, without any population-genetic information. The ancestry consideration affects only which variants we select as inputs (through LD-dependent clumping), not the model's predictions for those variants. The multi-ancestry primary analysis (7,585,077 SNPs; 21,723 genome-wide significant) is available for future expansion.
 
#### 1.3 File format
 
The PGC3 summary statistics are provided in PGCsumstatsVCFv1.0 format, a tab-separated file with VCF-style `##` comment headers. Key columns are: CHROM (chromosome), ID (rsID), POS (base pair position), A1 (effect/alternate allele), A2 (other/reference allele), BETA (log odds ratio), SE (standard error), PVAL (p-value), NCAS (number of cases), NCON (number of controls), and NEFF (effective sample size). This differs from the 2018 CLOZUK file format in column naming conventions (e.g., BETA vs OR, PVAL vs P) but encodes equivalent information.
 
#### 1.4 Coordinate system verification
 
Genomic coordinates in the PGC3 summary statistics are in GRCh37/hg19. This was confirmed by cross-referencing the position of a known SNP (rs2007044) between the GWAS file and the Ensembl REST API. The GWAS reports rs2007044 at chr12:2,344,960, which matches the Ensembl GRCh37 position exactly. The GRCh38/hg38 position for this SNP is chr12:2,235,794 — a discrepancy of ~109 kb, characteristic of build differences. The same verification was performed in our earlier analysis of the 2018 GWAS and the hg19 coordinate system is consistent across PGC releases.
 
### 2. MHC dominance and the need for structured SNP selection
 
A naive approach to selecting variants of interest — simply taking the top N SNPs ranked by p-value — fails dramatically for schizophrenia GWAS due to the overwhelming signal from the Major Histocompatibility Complex (MHC) region on chromosome 6. We systematically documented this before applying any filtering, as follows.
 
When all 20,457 genome-wide significant SNPs in the European PGC3 analysis are ranked by p-value, all 50 of the top 50 SNPs fall on chromosome 6 within a ~1.3 Mb window (positions ~27.5–28.8 Mb, hg19). The first non-chromosome-6 SNP does not appear until rank #1,169 (rs58120505, chr7:2,029,867, p = 2.235 × 10⁻²⁴). Of the 20,457 genome-wide significant SNPs, 6,104 (29.8%) are on chromosome 6, and 5,994 of those fall specifically within the extended MHC region (chr6:25–34 Mb).
 
This concentration arises from several properties of the MHC. The region is one of the most gene-dense and polymorphic in the human genome, encoding the HLA genes critical for immune function. LD blocks in the MHC can extend across megabases — far longer than the typical ~100–200 kb in European populations — meaning thousands of SNPs are correlated with each other, all reflecting a small number of underlying causal signals. The MHC does harbor genuine schizophrenia risk variants (the complement component C4 locus is a well-characterized example), but the region's extreme LD structure makes it nearly impossible to fine-map causal variants using standard approaches. For an ISM-based analysis, running AlphaGenome on thousands of tightly correlated MHC SNPs would be computationally wasteful and scientifically uninformative — the model would predict nearly identical effects for SNPs that are in near-perfect LD.
 
We therefore excluded the extended MHC region (chr6:25,000,000–34,000,000 in hg19) from lead SNP selection. This window is deliberately conservative, extending beyond the classical MHC boundaries (~28–33 Mb) to capture the full extent of long-range LD in the region. The top 50 SNPs (pre-exclusion) are preserved in a separate output file for documentation.

SNPs within the extended MHC region (chr6:25,000,000–34,000,000, GRCh37) were excluded prior to clumping. This window is a rounded, conservative extension of the xMHC as defined by Horton et al. (2004), and is the default exclusion range used by standard post-GWAS tooling; rounded boundaries of this kind are widely adopted to improve comparability across studies, though reported windows vary (e.g. chr6:26–34 Mb). Exclusion was applied to hg19 coordinates prior to liftover. The region accounted for 5,994 of 20,457 genome-wide significant SNPs (29.3%) despite spanning approximately 0.3% of the genome, reflecting the exceptional polymorphism and extended linkage disequilibrium of the MHC, which make per-variant functional interpretation unreliable there.

https://pmc.ncbi.nlm.nih.gov/articles/PMC3355177/
https://www.nature.com/articles/s41398-022-01854-9
https://cloufield.github.io/gwaslab/HLA/
https://www.medrxiv.org/content/10.1101/2024.12.04.24318500v1.full
 
### 3. Lead SNP selection
 
After excluding the MHC, 14,463 genome-wide significant single-nucleotide variants remained. Insertion-deletion variants were removed prior to this step, as AlphaGenome accepts only single-nucleotide substitutions (the model predicts the effect of swapping one base for another at a specific position in a 131,072 bp sequence window; multi-base insertions or deletions cannot be represented in this framework). In the PGC3 European dataset, no indels were present among the genome-wide significant variants, as the VCF format restricts to biallelic SNPs.
 
To define independent risk loci, we applied greedy distance-based clumping. SNPs were sorted by p-value in ascending order (most significant first). The most significant SNP was selected as the lead SNP for the first locus. All remaining SNPs within 1 Mb on the same chromosome were then removed from consideration, and the process was repeated until no unassigned SNPs remained. The 1 Mb clumping window is a widely used convention in post-GWAS analysis (employed by PGC, PLINK, and standard GWAS pipelines) that approximately captures the extent of LD in European populations: SNPs separated by more than 1 Mb are unlikely to be in strong linkage disequilibrium and can be treated as independent signals.
 
This procedure yielded **173 independent lead SNPs** distributed across the autosomal genome. For initial pipeline development and testing, the 10 most significant lead SNPs (by p-value) were selected as a pilot set. These span 9 chromosomes (chr1, chr2, chr3, chr4, chr7, chr8, chr10, chr12, chr15), confirming that the MHC exclusion and clumping successfully produce a genome-wide distribution rather than a regionally clustered set.
 
### 4. Coordinate liftover (hg19 → hg38)
 
AlphaGenome was trained on GRCh38/hg38 genome sequences and requires hg38 coordinates as input. Because the PGC3 summary statistics use hg19 coordinates (Section 1.4), all 173 lead SNP positions were converted from hg19 to hg38 before use with the model.
 
Coordinate liftover was performed using pyliftover (v0.4.1), a Python implementation of the UCSC liftOver algorithm. The UCSC hg19ToHg38.over.chain.gz chain file encodes the mapping between genome builds: for each contiguous block of sequence in hg19, the chain file specifies the corresponding position in hg38. Positions shift between builds because hg38 incorporated improved assemblies of centromeric and telomeric regions, closed sequence gaps, fixed errors, and added alternate locus representations. These changes cause position offsets that vary by genomic region — from a few base pairs to several megabases — which is why a systematic liftover is necessary rather than applying a uniform offset.
 
A technical note on coordinate conventions: GWAS summary statistics and most genomics text files use 1-based coordinates (the first base of a chromosome is position 1). Pyliftover, following the BED format convention, uses 0-based half-open intervals internally. Our liftover script converts from 1-based to 0-based before querying pyliftover, then converts the result back to 1-based for the output files.
 
All 173 lead SNPs were successfully lifted with zero failures. Lifted coordinates were validated by two independent methods:
 
1. **Cross-study validation.** rs4129585 (chr8) appears in both the PGC3 pilot set and our earlier 2018 CLOZUK pilot set. Its hg38 position from both independent liftovers is identical (chr8:142,231,572), confirming consistency.
2. **Direct database verification.** The hg38 position of rs58120505 (the most significant non-MHC SNP, not present in any prior analysis) was checked against the Ensembl GRCh38 REST API. The API reports chr7:1,990,232, matching our lifted position exactly. Alleles (T/A/C/G in dbSNP, with our ref=C and alt=T among them) are also consistent.
### 5. Sequence extraction and allele assignment
 
AlphaGenome accepts a fixed input of 131,072 bp of one-hot encoded DNA sequence. For each lead SNP, we extracted the hg38 sequence window centered on the variant position (65,536 bp on either side) via the Ensembl REST API. Sequences were one-hot encoded with the channel order A, C, G, T; ambiguous or unknown bases were encoded as all-zero vectors.
 
A methodological point that materially affects the analysis concerns allele orientation. In GWAS summary statistics, the two allele columns (here A1 and A2) denote *statistical roles* rather than positions relative to the reference assembly: A1 is the effect allele, whose association with disease risk is quantified by the effect size estimate, and A2 is the other allele. Neither is defined with reference to the genome build, and either may correspond to the reference genome base at that position. In the PGC3 European pilot set, the hg38 reference base matched A1 — the effect allele — at all ten positions.
 
For in silico mutagenesis this distinction is not cosmetic. The reference sequence supplied to the model must be the actual genomic sequence, and the alternate sequence must differ from it at exactly the variant position; supplying the two in the wrong orientation inverts the sign of every variant effect score. We therefore determined allele identity empirically rather than by column convention: for each variant, the reference allele was defined as whichever of A1 or A2 matched the hg38 base at that position, and the alternate allele as the other. Variants for which the reference base matched neither reported allele were flagged and excluded, as this would indicate a coordinate or strand problem rather than a labeling ambiguity; no pilot variants were excluded on this basis.
 
### 6. In silico mutagenesis and variant effect score

For each variant, AlphaGenome was run on the 131,072 bp hg38 sequence centred on the
variant, once with the reference allele and once with the alternate allele. For each
DNase-seq and ATAC-seq output track we summed the predicted 1 bp signal over the 501 bp
window centred on the variant. The variant effect score was
log2(1 + Σ ALT) − log2(1 + Σ REF). This is the fold change in total predicted
accessibility of the surrounding element, with a pseudocount of 1. The score is
identical to AlphaGenome's recommended DNase/ATAC scorer (CenterMaskScorer, width 501,
DIFF_LOG2_SUM; verified against the alphagenome and alphagenome-pytorch 0.3.1 source
code), and positive values mean the alternate allele increases predicted accessibility.

### Sensitivity of the score to scoring choices

Robustness was assessed for four variants: rs1198588, rs2238057 and rs2710323 (pilots)
and rs72730413 (control). All 305 DNase tracks were rescored in 21 ways:

- window widths from 1 bp to the full 131,072 bp input
- pseudocounts from 0.01 to 100
- six aggregation functions
- 501 and 2001 bp windows at 128 bp resolution

For each setting we computed the Spearman correlation of |score| across tracks with the
default score, the overlap of the 20 highest-|score| tracks, and the fraction of tracks
with the same sign. We also computed the ratio of mean |score| in brain versus
background tracks, and the mean percentile of brain tracks within the background
distribution.

The criterion was fixed before the analysis: a conclusion is robust if it holds for
windows of 101–2001 bp, pseudocounts of 0.1–10 and sum-based aggregations. Recomputed
default scores matched the pipeline and the previously saved scores to within 5 × 10⁻⁷.

Scores were computed with the alphagenome-pytorch port (version 0.3.1) using the all-folds weights (`model_all_folds.safetensors`), the model trained on all data. Earlier pilot runs used the fold-0 cross-validation model.
 
Before switching, the 40 variants scored so far were rescored with both weight sets and compared against a criterion fixed in advance:
- median per-variant Spearman correlation across tracks ≥ 0.95
- sign agreement ≥ 0.95
- unchanged pilot conclusions
The criterion was not met. Median correlations were 0.75–0.90, while the overall magnitude of scores was unchanged. All analyses were therefore repeated with the all-folds weights. Their methodological conclusions were unchanged, and variant-level results from fold 0 were not used further. The difference between two equally valid trained models was taken as a measure of model uncertainty in track-level predictions.
 
For every variant and track, the summed reference and alternate signals in the scoring window were saved alongside the score. This distinguishes a fold change at an accessible element from one at a site with little baseline signal. Each run also recorded:
- the weights file and its checksum
- software versions and device
- scoring parameters
- the code commit
 
### 7. Output track annotation and padding
 
Interpreting per-track scores requires mapping each output channel to the biological sample it represents. Track metadata was obtained from the AlphaGenome research repository (`OutputMetadataResponse_ORGANISM_HOMO_SAPIENS.textproto`), which records, for each track, the assay, ontology term, biosample name, biosample type, developmental stage, and data source.
 
Two features of the output representation required attention before this metadata could be used.
 
First, **the output heads are zero-padded to round tensor dimensions.** The ATAC head contains 167 real tracks padded to 256 channels; DNase contains 305 real tracks padded to 384; the histone ChIP head contains 1,116 real tracks padded to 1,152. Padding entries are explicitly labeled as such in the metadata, carry empty biosample and assay fields, and occupy a contiguous block at the end of each head, so that real tracks occupy indices 0 through N−1 in metadata order. Padding channels carry no biological meaning and were excluded before computing any summary statistic; retaining them dilutes per-track means and inflates the apparent number of tracks. This also reconciles two track counts that appear inconsistent — the number of real tracks and the width of the output tensor — which differ only by the padding.
 
Second, **assigning tissue labels by substring matching on biosample names is error-prone** and was rejected in favor of a manually curated mapping. Naive matching produced false positives including "gastrocnemius medialis" and "gastroesophageal sphincter" (matching "astro"), and several renal samples described as "renal cortex" or "renal cortical" (matching "cortex"). Peripheral nerve samples such as sciatic and tibial nerve, which are not central nervous system tissue, were likewise excluded. The final classification was constructed by reading the complete set of biosample names present in each output head and assigning central nervous system, eye, and other categories by exact match.
 
The final classification was built from ontology terms rather than names. Every biosample was placed under the Uberon (2026-10-01) and Cell Ontology (2026-06-08) hierarchies. Every candidate central or peripheral nervous system, eye, or neural cell-type sample then required a reviewed entry in a curation table, and the build stopped if any candidate was unreviewed.
 
Stem-cell-derived neural cells, retina, peripheral nervous system tissue, brain vasculature and tumour cell lines were separated from brain. Brain tissue and primary cells in the DNase-seq head number 16 tracks: 2 prenatal, 10 postnatal and 4 of unknown stage. The ATAC-seq head contains no brain tissue tracks; its only neural track is iPSC-derived motor neurons. The ATAC head therefore provides no basis for brain-specific inference in the pretrained model, and brain-specific analyses use DNase-seq. This limitation also motivates the fine-tuning component of the project.

Verification that metadata row order corresponds to output channel order was performed by inspecting the model implementation and the structure of the metadata file. Padding entries appear contiguously at the end of each head with real tracks preceding them in order, and the count of padding channels matches the count of output channels with no predicted signal variance at a test locus (79 for DNase), confirming that real tracks are indexed 0 through N−1 as recorded.

### 8. Tissue categories
 
To compare tissues rather than "brain versus everything else", every output track was assigned to one of 22 organ-system categories. Examples are central nervous system, immune/blood, liver, heart, digestive and vascular, plus categories for stem-cell-derived and embryonic samples. Assignments came from the system-level ancestors of each track's Uberon or Cell Ontology term, with reviewed overrides for terms that lack an organ-system ancestor. For example, the four prenatal limb samples were grouped with other embryonic samples, because whole embryonic limbs are mixed tissue.
 
Brain tracks were taken unchanged from the curated labels in Section 7. Blood vessels and pericytes located in the brain were assigned to the vascular category, because location in the brain does not make a cell neural.
 
Cell lines received a category but were excluded from the main comparison. Tumour and transformed lines can differ substantially from their tissue of origin, and they are unevenly distributed across assays: 92 of the 167 ATAC-seq tracks are lymphoblastoid cell lines from individual 1000 Genomes donors. The DNase-seq comparison therefore used 198 tracks (tissues, primary cells and stem-cell-derived cells) in 19 categories with at least two tracks each.
 
Within each category, track-level values were averaged first, and categories were then weighted equally. Without this step, a summary over "all other tracks" is dominated by whichever tissue contributes the most tracks.
 
### 9. Control GWAS for normalisation
 
#### 9.1 Choice of control trait and dataset
 
Variant effect scores from different tracks are not on a common scale (Section 10). Following our advisor's recommendation, we first normalised against the effects of variants associated with a control trait. The control trait was type 1 diabetes (T1D), chosen as a disease whose genetic mechanism is not expected to act through the brain. Its variants' effects in brain tracks should therefore represent ordinary variant effects there.
 
We used the T1D GWAS of Chiou et al. (2021, Nature; GWAS Catalog GCST90014023): 18,942 cases and 501,638 controls of European ancestry from nine cohorts, imputed to the TOPMed reference panel. It was chosen because:
 
- it is genome-wide (the larger Robertson et al. 2021 study is based on a targeted immune genotyping array)
- it is of European ancestry, like the PGC3 summary statistics
- it has the most cases of the genome-wide T1D GWASs available
- its full summary statistics are public
The summary statistics (MD5 checksum of the uncompressed file matching the GWAS Catalog's) are on GRCh38. This was verified with the same test used for PGC3 (Section 1.4): rs2007044 is reported at chr12:2,235,794, its GRCh38 position.
 
#### 9.2 Lead selection
 
T1D lead variants were selected with the same rules as the schizophrenia leads, using a general implementation that reads any summary-statistics file through a column map:
 
- p < 5 × 10⁻⁸
- single-nucleotide variants with A/C/G/T alleles
- autosomes only
- exclusion of the extended MHC
- greedy 1 Mb clumping
Before use, the implementation was required to reproduce the 173 PGC3 schizophrenia leads exactly. It did.
 
Because the T1D file is on GRCh38, the MHC boundaries used for PGC3 (chr6:25,000,000–34,000,000, GRCh37) were converted with the same chain file used for liftover (Section 4), giving chr6:24,999,772–34,032,223. Variants with effect-allele frequency below 1% were also excluded. This removes the rare, large-effect variants reported in the T1D study and keeps the control variants comparable to the common schizophrenia leads. Applied to PGC3, the same frequency filter removes no schizophrenia lead.
 
Of 62,116,689 variants, 46,732 were genome-wide significant. 3,130 were not single-nucleotide variants, 3,069 were below 1% frequency and 33,601 fell in the MHC. Clumping the remaining 6,932 yielded 79 independent T1D leads. A random sample of 20 (fixed seed) was scored for this analysis with the same in silico mutagenesis procedure and software version as the schizophrenia variants (Section 6). No liftover was needed. All 20 hg38 reference bases matched one of the two reported alleles, and three variants were palindromic.
 
### 10. Normalisation of variant effects across tracks
 
#### 10.1 Rationale
 
AlphaGenome's variant effect scores are designed to compare variants within a track. Our question compares tracks (tissues) for one variant, and raw scores are not comparable across tracks. Each track derives from a different experiment, with its own sequencing depth, dynamic range and noise. The pseudocount in the score also compresses effects more in tracks with low baseline signal. AlphaGenome's own documentation notes that scores from different tracks are on different scales, and it addresses this by expressing each score relative to a large set of common variants, separately for each track.
 
We therefore normalised every score within its own track against a reference set of variants scored with the same model and code.
 
#### 10.2 Control-GWAS ratio
 
For each DNase-seq track t, the denominator D_t was the mean absolute variant effect score of the reference (T1D) variants in that track. Each schizophrenia variant's normalised score was its risk-oriented score divided by D_t. The risk-oriented score is the variant effect score with its sign set so that positive values mean the risk allele increases accessibility (Section 5).
 
The magnitude of the normalised score expresses the effect relative to a typical control-trait variant in that track (1 = equal). Its sign gives the direction.
 
For each variant and tissue category we computed three quantities:
 
- **effect size:** the mean magnitude across the category's tracks
- **effect direction:** the mean signed value
- **concordance:** the fraction of the category's tracks sharing the majority sign
Concordance distinguishes a consistent direction from a mixture of opposing effects. Brain specificity was the central nervous system's effect size minus the mean effect size of the 13 non-neural body categories.
 
Uncertainty from the small reference set was estimated by bootstrap: the reference variants were resampled with replacement 1,000 times and the denominators and summaries recomputed. Tracks whose denominator fell in the lowest 5% were flagged, because small denominators inflate ratios. All analyses were repeated with these tracks removed.
 
As a negative check, ten randomly chosen schizophrenia GWAS variants without association (p > 0.5) were normalised the same way.
 
#### 10.3 Reliability of the denominator
 
For a denominator to correct for track-specific scale, it should reflect a property of the track rather than of the particular reference variants. This was tested in three ways:
 
1. **Split-half reliability.** We split the reference variants into random halves (500 splits) and compared the two halves' denominators across tracks (Spearman correlation). The reliability of the full set was estimated with the Spearman–Brown formula.
2. **Agreement between reference sets.** We compared denominators computed from the T1D variants with those computed from the ten non-associated schizophrenia variants.
3. **Leave-one-out sensitivity.** We recomputed all summaries with each reference variant left out in turn.
[Results of these checks: see lab notebook Session 17; to be written as a Results section.]

 
---

### 11. Matched non-associated variants as the normalisation reference
 
#### 11.1 Rationale
 
A per-track reference built from variants associated with another trait carries that trait's tissue biology and the larger effects typical of associated variants (Section 10; lab notebook Session 17). We therefore built the reference from variants with no association to the trait, matched to the lead variants on two properties that influence predicted regulatory effects:
 
- **Distance to the nearest protein-coding gene.** Regulatory elements are concentrated in and near genes, and GWAS lead variants are enriched there.
- **Allele frequency.** Purifying selection keeps large-effect regulatory variants rare, and GWAS power favours common variants.
Without matching, differences between leads and reference variants would partly reflect genomic context and frequency rather than association.
 
#### 11.2 Distance to genes
 
**Source.** Distances were computed locally from the GENCODE release 50 comprehensive annotation (GRCh38, Ensembl 116; checksum verified against the release's published value). Genes of type protein_coding were used.
 
**Excluded genes:**
- **Readthrough genes:** gene tagged readthrough_gene, or all transcripts tagged readthrough_transcript. These span two neighbouring genes and would otherwise place intergenic variants inside a gene. GENCODE's own protein-coding gene count also excludes them; 19,442 genes remained, matching that count.
- chrY copies of pseudoautosomal genes.
**Two distances per variant:**
- **Gene-body distance:** zero if the variant lies within any gene's span, otherwise the distance to the nearest gene boundary.
- **TSS distance:** distance to the nearest gene-level transcription start site (gene start on the plus strand, end on the minus strand).
Ties were resolved towards the gene on the left. The implementation used binary search over sorted gene coordinates. It was verified against a brute-force calculation on 20,800 random positions with no discrepancies.
 
**Validation.** For the 173 schizophrenia leads, the nearest-TSS gene and distance were identical to an independent Ensembl REST annotation for 160 of 164 leads. Three of the four differences arose from the REST query's ±500 kb window, which misses genes lying wholly outside it; the fourth was attributed to a readthrough gene.
 
#### 11.3 European allele frequency
 
**Source.** Allele frequencies were taken from the 1000 Genomes Project high-coverage (30×) phased panel on GRCh38. We used the panel's European counts computed from the 2,504 unrelated samples (503 Europeans), which excludes trio children whose alleles duplicate their parents'. Using one reference panel for all traits places every trait's variants on the same frequency scale.
 
**Matching.** A panel record was accepted only if its position and both alleles matched the variant, so insertions, deletions and other variants at the same position were never used. The frequency of the reported effect allele was computed from allele counts and folded to the minor allele frequency (MAF). Folding is independent of strand, so the MAF is correct for palindromic variants.
 
**Validation:**
- 172 of 173 schizophrenia leads and all 79 T1D leads were found in the panel.
- Frequencies correlated with each study's own control or cohort frequencies at r = 0.997, and no variant differed by more than 0.06.
- The unmatched schizophrenia lead lies in a tandem repeat in which the panel reports no variant at that position. Its frequency was taken from the GWAS controls and labelled.
#### 11.4 Bins
 
**Grid.** Variants were assigned to a grid of five MAF bins by five distance bins. Bin edges were stored and reused so that every trait and every reference variant is binned identically.
 
**Distance definition.** Quantiles of gene-body distance could not be used: 66% of schizophrenia leads (63% of T1D leads) lie within a gene, giving a distance of exactly zero. We therefore compared two definitions:
- TSS distance in quintiles
- an "inside a gene" bin plus quantiles of the intergenic distances
TSS distance spread the leads evenly across all 25 cells. The definition used for the final analysis is [to be decided; TSS distance proposed].
 
**Edges.** Edges derived from the leads themselves were not transferable between traits, and left the rarest bin unbounded below. Edges derived from genome-wide common variants (Section 11.5) were therefore proposed. [Final choice to be recorded.]
 
#### 11.5 Candidate reference variants
 
**Rules.** Candidates were drawn from the PGC3 European summary statistics. Variants were eligible if they:
- had p > 0.5
- were single-nucleotide and autosomal
- had MAF ≥ 0.01
- had imputation INFO ≥ 0.9
- lay outside the extended MHC
- lay more than 1 Mb from every schizophrenia lead, so they are not in linkage disequilibrium with an association signal
Of 7,659,767 variants, 2,273,875 were eligible.
 
**Sampling.** A uniform random sample of 20,000 was drawn in a single pass by reservoir sampling (fixed seed). The sample was processed exactly as the leads: liftover to GRCh38, gene distances and European MAF. Variants that failed liftover (18) or lacked a panel match (65) were excluded from selection rather than imputed.
 
#### 11.6 Bin pools and scoring
 
For a bin, reference variants were drawn at random from the candidates in that bin (fixed seed). Any candidate within 1 Mb of one already drawn was skipped, so the pool variants are independent. Before scoring, the pool's MAF and distance distributions were compared with those of the bin's leads. Pool variants were scored with the same model, weights and code as the leads (Section 6).
 
[Results and the final form of the per-track reference: to be written after the 500-variant analysis.]
 