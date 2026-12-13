# Pre-registration

**Title:** How much information can a token carry? Density, uniformity and quality across languages and vocabularies
**Author:** Shashi Vadhan (independent)
**Date posted:** 2026-12-13

## 1. Question
Transformers spend fixed compute per token. How much information (surprisal, bits) do tokens carry across languages and vocabulary sizes, how evenly is it spread, and where do more bits per token stop paying off in model quality?

## 2. Data, models, scoring (fixed)
- Text: FLORES-200 devtest, 1012 sentences per language (official Meta release).
- Exp 1 + 2 models: Goldfish `*_1000mb` (Chang et al.), 76 languages (list in `code/langs.py`; 9 macrolanguage codes mapped to their FLORES variety, listed there).
- Exp 3 models: `parallelm` GPT-2 small, parallel10 (Yang, Wilcox, Arnett 2026): 10 languages (AR DE EN FI FR KO PL RU TR ZH) × {BPE, Unigram, SuperBPE} × vocab {8192, 32768, 49152, 65536, 81920} = 150 models.
- Scoring: every model with its own tokenizer; each sentence scored independently, conditioned only on the model's BOS token; surprisal s = −log₂ p(token | context), in bits. Code: `code/harness.py` (tests in `code/tests/`).
- Exclusions: sentences longer than a model's context. Goldfish (512): none expected. `parallelm` (128): sentence ids that overflow in ANY of the 150 models (3, found from tokenizers alone) are excluded for ALL Exp 3 models, so content stays identical.

## 3. Metrics (definitions fixed now)
Pooled over all scored tokens of a language/model unless stated. N = tokens in a sentence.
- **D1 bits/token** = Σs / N_tokens.  **D2 bytes/token** = Σ UTF-8 bytes / N_tokens.  **D3 bits/byte** = Σs / Σbytes.
- **U1 within-sentence variance** = mean over sentences of (1/N) Σ (s_n − μ_sent)², μ_sent = the sentence's mean surprisal (Meister et al. 2021, Eq. 7 with μ_sent).
- **U2 global variance** = mean over all tokens of (s − μ_lang)², μ_lang = the language/model's D1 (Meister et al. 2021, Eq. 7 with μ_lang).
- **U3 local variance** = mean over sentences of (1/(N−1)) Σ_{n≥2} (s_n − s_{n−1})² (Meister et al. 2021, Eq. 8; originally Collins 2014). Sentences with N < 2 skipped.
- **U4 CV** = sd(s) / mean(s), pooled = √U2 / D1. Scale-free; the main uniformity measure for comparisons across densities.
- Note: Meister et al. compute these over words; ours are over tokens (primary) and words (secondary, below).
- **T1** p95 and p99 of s.  **T2 "worse-than-uniform" share**: tokens with s > log₂(V), i.e. the model rated the true token below a uniform guess over its vocabulary V. Sensitivity: fixed 10-bit threshold.
- **R1 near-redundant share**: tokens with s < 1 bit (true token had p > 0.5).
- **Q1 quality**: mean per-sentence total bits (Σs over the sentence) on the shared sentence set. Comparable across tokenizers of the SAME language (same text); not used across languages.
- Token premium vs English (Goldfish tokens per sentence ÷ English): reported as a column.
- Secondary: word-level versions (token surprisals summed per whitespace word) for languages written with spaces; ZH, JA, TH token-level only.
- Uncertainty: 95% bootstrap CIs, 1000 resamples of sentences, seed 0. Across-language statistics: bootstrap over languages.

## 4. Experiment 1 — density profile (descriptive, no hypothesis)
Report all metrics above for 76 languages. No predictions.

## 5. Experiment 2 — density vs uniformity (Goldfish, 76 languages)
Two reference nulls for how spread grows with density (bits/token), stated as the slope b of log CV on log D1 across languages:
- **Scale null, b = 0:** tokens are the same units with every surprisal scaled up; sd grows with the mean, CV is unchanged (equivalently, variance ∝ mean²).
- **Aggregation null, b = −0.5:** a denser token is a sum of k independent smaller pieces; mean ∝ k, variance ∝ k, so CV ∝ 1/√k (variance ∝ mean).
- **Predictions:**
  - P2a: ρ(U2, D1) ≥ 0.7 (spread is strongly coupled to density in raw units — the confound is real).
  - P2b: OLS log CV = a + b·log D1 gives −0.5 < b < 0, with the 95% CI excluding both nulls (pieces inside a token are not independent, so merging smooths less than the aggregation null; but it does smooth).
  - P2c: CV does not track token premium: |ρ(CV, premium)| < 0.3.
- Robustness: repeat in the Latin-script subset; repeat at word level.
- Every outcome is reportable: b near 0 = only scale; b near −0.5 = tokens behave like independent pieces; b > 0 = denser tokens are genuinely less uniform.

## 6. Experiment 3 — vocabulary sweep (parallelm, core)
Per language × algorithm (30 cells), across the 5 vocab sizes:
- **P3a:** D1 (bits/token) rises monotonically with V in ≥ 27 of 30 cells.
- **P3b:** Q1 (sentence bits) does NOT keep improving: its minimum sits at V ≤ 49152 in ≥ 23/30 cells (3 of the 5 sizes are ≤ 49152, so chance alone gives about 18/30; 23 is the first count with one-sided binomial p < 0.05).
- **P3c:** CV falls as V grows (Spearman ρ over the 5 V < 0) in ≥ 20/30 cells — larger vocabularies merge pieces, which smooths per-token surprisal (aggregation, §5). T2 is reported descriptively (its threshold log₂V moves with V).
- **P3d (key):** across adjacent-vocab steps (10 langs × 3 algos × 4 steps = 120), regress ΔQ1 on ΔD1 and ΔCV with language fixed effects; ΔCV has a positive coefficient (p < 0.05) beyond ΔD1, i.e. quality losses go with lost uniformity, not only with density.
- **P3e:** at matched V, SuperBPE has higher D1 than BPE and lower CV than BPE in the majority of language×V cells (cross-lingual test of Liu et al. 2025's "more uniform per-token difficulty").
- Tests: P3a, P3b, P3c and P3e are cell counts, each tested with a one-sided exact binomial test against its chance rate: P3a 1/120 (one ordering of five is monotone), P3b 3/5, P3c 1/2, P3e 1/2 (conservative, since both conditions must hold in the same cell; 50 cells). P3d uses the two-sided p-value of the ΔCV coefficient, which must also be positive. Cells share languages, so the binomial p-values are approximate.
- Multiple comparisons: Holm correction across P3a–P3e. A prediction counts as supported only if its stated threshold is met and its Holm-adjusted p < 0.05.

## 7. Pilot and timing disclosure
- Before posting, the pipeline was validated on two models: Goldfish `eng_latn_1000mb` and `parallelm` DE BPE 32768 (timing + sanity; viewed: bits/byte 1.225 and 1.688). Tokenizer-only token counts for all 150 parallelm tokenizers were computed to find context overflows (§2).
- Because of a deadline, the full scoring jobs (raw per-token surprisal files) were started on 2026-12-11 before this document was posted, and all 226 models had finished by 22:29 IST that day. The job logs record only settings, timing and sentence counts. No metric in §3 was computed or viewed for any model other than the two pilots before posting. All analysis code is written after posting.

## 8. Deviations
Any change to data, models, metrics or tests after posting is reported in the paper with its reason.
