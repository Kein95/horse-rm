# Main results

Plate recognition rate (%), intra-dataset ground-truth-crop. `Single` = single
embeddable model (per-dataset headline decode: AR-refine for RodoSol / LP-2025 / LRLPR-26,
NAR for LPLC / UFPR-VeSV). `Ensemble` = k-fold soft-vote (unweighted mean
of per-fold post-softmax probabilities, no test-set temperature/weight tuning; the
soft-vote temperature is fixed at 1.0 on every benchmark) - valid only
on shared-fixed-test sets. Rotating-test sets report cross-validation mean ± std and
never combine folds. `±` spans n=3 seeds (LRLPR-26, RodoSol, LP-2025, LPLC) or n=10
splits (UFPR-VeSV).

The `Single` and `Ensemble` columns each report the best-tying decode mode per dataset,
so they can differ for one dataset (the modes tie ≤ 0.4 - see the per-mode table below):
e.g. RodoSol `Single` is AR-refine (98.99) while `Ensemble` is NAR (99.23); the AR-refine
soft-vote is 99.15, within the tie.

| Dataset    | Single        | Ensemble / CV   | Best published reference            | Protocol            |
|------------|---------------|-----------------|-------------------------------------|---------------------|
| RodoSol    | 98.99 ± 0.03  | **99.23 ± 0.03**| 97.90 (Holistic-CNN)                | 3-fold, shared test |
| UFPR-VeSV  | **98.56 ± 0.33** (CV)          || 98.00 (PARSeq-tiny)             | 10 splits, CV mean  |
| LPLC       | 93.76 ± 0.03 (CV, same-domain) || 91.37 (PARSeq-tiny, cross-domain ref)| double 5-fold CV    |
| LP-2025    | 86.25 ± 0.07  | **87.02 ± 0.10**| 86.32 (SPG-best)                    | 5-fold, shared test |
| LRLPR-26   | 80.20 ± 0.28  | **82.40 ± 0.27**| 82.13 (competition winner)          | 5-fold, shared test |

> LPLC caveat: the 93.76 headline is **same-domain** (double 5-fold); the 91.37
> (PARSeq-tiny) reference is a **cross-domain** figure, so the two are not protocol-matched.
> The like-for-like LPLC comparison is the cross-domain table below (94.68 vs 91.37).

The picture is competitive, not a uniform sweep: the single model leads on RodoSol,
edges UFPR-VeSV, trails the best single on LP-2025 / LRLPR-26 (the
ensemble then edges both), and is ahead of the only protocol-matched LPLC reference.

## Decode modes (same trained model, headline estimator per dataset)

The three modes tie within ≤ 0.4 points on every dataset - the permutation head buys
layout flexibility, not accuracy. Each row is that dataset's **headline estimator**:
shared-test rows (RodoSol, LP-2025, LRLPR-26) are the **k-fold soft-vote ensemble**;
rotating-test rows (UFPR-VeSV, LPLC) are the **single-model CV mean** (these have no
cross-fold ensemble). The single-model per-mode numbers for the shared-test sets are in
`results/provenance/aggregates.json`; the ensemble cells need the per-fold logits
released on acceptance.

| Dataset (estimator)         | AR            | NAR           | AR-refine     |
|-----------------------------|---------------|---------------|---------------|
| RodoSol (soft-vote ens.)    | 99.22 ± 0.01  | 99.23 ± 0.03  | 99.15 ± 0.02  |
| UFPR-VeSV (single CV mean)  | 98.55 ± 0.37  | 98.56 ± 0.33  | 98.51 ± 0.35  |
| LPLC (single CV mean)       | 93.63 ± 0.02  | 93.76 ± 0.03  | 93.45 ± 0.00  |
| LP-2025 (soft-vote ens.)    | 86.96 ± 0.10  | 87.00 ± 0.12  | 87.02 ± 0.10  |
| LRLPR-26 (soft-vote ens.)   | 82.41 ± 0.22  | 82.12 ± 0.26  | 82.40 ± 0.27  |

## Cross-domain transfer onto LPLC (zero-shot)

Trained on the source, tested zero-shot on LPLC (`scripts/transfer_zeroshot.py`).
Per-legibility (Perfect / Good / Poor) whole-plate accuracy mirrors the dataset
paper's OCR breakdown; our recognizer leads at every stratum, widest on the hardest
Poor plates, with no super-resolution stage. Cross-domain single/ensemble use the
source-validated decode mode (UFPR-VeSV → NAR, RodoSol → AR); AR-refine degrades
under domain shift (e.g. RodoSol → single drops to 78.70), unlike the ≤0.4-point
in-domain tie.

| Source → LPLC | Perfect | Good  | Poor  | Overall (single) | Ensemble      | Reference                 |
|---------------|---------|-------|-------|------------------|---------------|---------------------------|
| UFPR-VeSV →   | 99.41   | 95.36 | 78.65 | **94.68 ± 0.22** | 95.53         | 91.37 (PARSeq-tiny, ref)  |
| RodoSol →     | 90.69   | 84.33 | 55.64 | 82.85 ± 1.64     | 85.76 ± 1.14  | 66.84 (GP-LPR, leak-free) |

Dataset-paper recognizers, per legibility (their OCR table): PARSeq-tiny
98.07 / 92.32 / 72.34 (overall 91.37); GP-LPR 80.74 / 62.37 / 30.30 (overall 66.84).
The dataset paper also reports super-resolution does not reliably improve recognition
(it can hallucinate glyphs), matching this work's restoration-free design.

## Capture-stratum cuts

- LPLC legibility (same-domain): Perfect 98.50 / Good 93.84 / Poor 78.95 - tracks degradation.
- UFPR-VeSV: infrared subset ≈ 97.1 trails visible ≈ 98.9.
- RodoSol strata: two-row Brazilian motorcycles are the weak point (≈ 97.73);
  car strata saturated.

> Reproduce with the per-dataset commands in [docs/REPRODUCIBILITY.md](../docs/REPRODUCIBILITY.md).
> Numbers transcribed from the paper tables; ensemble/CV figures are recomputed from
> the saved per-fold logits / summaries by `scripts/eval.py`.
