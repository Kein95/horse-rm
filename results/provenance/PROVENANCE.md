# Results provenance

Every reported recognition rate is reproducible from the raw per-fold run artifacts.
Each trained checkpoint emits a `summary` file (per-fold test accuracy for all three
decode modes), `test_logits_*.npy`, and `test_predictions_*.txt`. This folder bundles
the compact evidence so the numbers can be checked without the multi-GB logits/weights
(released separately on acceptance).

## Files

- **`per_fold_metrics.tsv`** - one row per fold/run (118 total): `dataset, arm
  (edge/noedge), seed, fold, best_epoch, best_val, seq_{ar,nar,ar_refine},
  char_{ar,nar,ar_refine}`, extracted verbatim from each `summary` file.
- **`aggregates.json`** - per (dataset, arm) single-model aggregate per decode mode
  (mean, population + sample std, basis).
- **`runs/<run-slug>/`** - the lightweight per-fold artifacts from each training run
  (644 files): `summary.{txt,json}`, `test_predictions_*.txt` (per-track **OK/NG
  correctness flag** - the ground-truth plate strings are **redacted**), `error_cases_*.tsv`
  (length / error-type / hamming, no strings), `error_analysis_*.{txt,json}` (aggregate
  char-confusion / per-length stats), `fold_results.json`, `fold_indices*.json`,
  `history.json`. Run slugs drop the storage timestamp. No dataset's ground-truth labels
  are shipped (the gated datasets forbid redistributing any part of the data); the heavy
  `test_logits_*.npy` (logits) and `*_best.pth` (weights) are **not** bundled - released
  separately. The OK/NG flags + summaries certify every single-model number on their own.

## Single-model number = the paper table (recomputed from these artifacts)

Single = per-seed fold-mean of the headline decode mode, then mean ± **population**
std across seeds (across the 10 splits for UFPR-VeSV, which is single-seed). Mirrors
`results/main_results.md` / the paper `tab:main`.

| Dataset | Mode | Mean | Std (pop) | Basis | Paper |
|---------|------|------|-----------|-------|-------|
| RodoSol   | ar-refine | 98.99 | 0.03 | n=3 seeds   | 98.99 ± 0.03 |
| LP-2025   | ar-refine | 86.25 | 0.07 | n=3 seeds   | 86.25 ± 0.07 |
| LRLPR-26  | ar-refine | 80.20 | 0.28 | n=3 seeds   | 80.20 ± 0.28 |
| LPLC      | nar       | 93.76 | 0.03 | n=3 seeds   | 93.76 ± 0.03 |
| UFPR-VeSV | nar       | 98.56 | 0.33 | n=10 splits | 98.56 ± 0.33 |

All five **single-model** headlines reproduce exactly from these artifacts. The
ensemble / decode-mode cells (the `Ens.` column and the per-mode table) need the
per-fold `test_logits_*.npy`, which are released on acceptance, so they are recomputed
by `scripts/eval.py` but not re-derivable from this review bundle alone. (Edge-off arms
are in `per_fold_metrics.tsv` for the regime map: LRLPR-26 noedge ar-refine 79.81,
RodoSol noedge 98.97.)

## Ensemble / decode-mode numbers

The `Ens.` column (soft-vote: unweighted mean of per-fold post-softmax probabilities)
is recomputed by the shipped `scripts/eval.py` + `horse_rm.engine.ensemble` directly
from the per-fold `test_logits_*.npy` (checksummed above) - no separate manifest, so
the released eval code is the single source of the ensemble aggregation.

## Regenerate / verify

```bash
python scripts/certify_results.py --results-root <PATH-TO-RESULTS>                                   # manifest + aggregates
python scripts/certify_results.py --results-root <PATH-TO-RESULTS> --mirror results/provenance/runs  # + copy per-fold artifacts
```

`<PATH-TO-RESULTS>` is the run tree whose per-fold dirs are `fold_k/` (LRLPR-26,
RodoSol), `run_f{k}_{iter}/` (LPLC, LP-2025), or `run_split{n}/` (UFPR-VeSV). Run
directory names are anonymized slugs; they carry no author or storage paths.
