# Regime map - when the structural (edge) prior helps

The contribution is an honest operating-regime map, not a headline boost. In a paired
edge-on/off control (same recipe, same folds/seeds; toggle only the 4th channel and
the edge loss) the prior's margin is **regime-dependent**: a small single-model gain in
the degraded multi-frame regime that vanishes under soft-vote ensembling, a
within-noise wash on non-degraded benchmarks.

Reproduce the edge-off arm with the matching `*_noedge` config
(`configs/ablation_noedge.yaml` for LRLPR-26, `configs/rodosol_noedge.yaml`,
`configs/lp2025_noedge.yaml`) - or `--override model.use_edge=false` - then compare to
the edge-on run with `scripts/regime_sweep.py` (per-dataset ladder from `regime.ladder`).

## Edge channel on → off, per dataset (single embeddable model, decode-mode average)

| Dataset (regime)                | off → on        | Δ      |
|---------------------------------|-----------------|--------|
| LRLPR-26 (degraded multi-frame) | 79.71 → 79.99   | **+0.28** |
| LP-2025 (mid-quality)           | 86.16 → 86.15   | −0.01  |
| RodoSol (near-saturated)        | 99.01 → 99.03   | +0.02  |

The +0.28 is positive in all three decode modes (+0.18 / +0.26 / +0.39) and borderline at
the checkpoint level (paired t over 15 checkpoints: p = 0.0496, 10/15 positive;
recomputable from `provenance/per_fold_metrics.tsv`). It does **not** survive 5-fold
soft-vote averaging (per-mode deltas −0.03 / +0.23 / −0.18, a wash). Hard-vote is
likewise within noise (+0.09 / +0.32 / −0.01, from the per-fold test logits) and changes
sign across runs in AR and AR-refine, so the single-model +0.28 is not a robust
ensemble-level gain.

## Dominant lever

Degradation-aware synthetic training dominates the edge term (**+1.58 vs +0.43**,
prior single-frame ablation). We do not claim the prior as the main accuracy source.
(The +1.58/+0.43 pair is from an earlier-generation single-frame prior ablation;
those raw run artifacts are not bundled in this release.)

## LRLPR-26 operating-regime sweep (paired edge-on/off, full 3,000-track test)

NAR decode, mean over n=15 pairs (3 seeds × 5 folds).

- Edge-on clean 79.8 ± 0.4; edge-off twins 79.5 ± 0.5; clean Δ = +0.25 ± 0.63.
- The margin Δ = on − off stays within **+0.4** points wherever strokes survive
  (negative only at the collapsed occlusion cells, −0.9 to −1.9) and **never moves the
  collapse boundary** (the 50%
  crossing stays within one severity step).
- No cell survives Bonferroni correction across the 13 degraded cells (Δ std 0.6–3.2;
  95% CIs up to ±1.8), and the paired t-test over the 15 per-checkpoint deltas, each
  averaged over those 13 cells, is not significant (t = −0.55, 6/15 positive): the map
  is a point-estimate envelope, not a boost.
- Robust to illumination; collapses once character information is destroyed (heavy
  blur, down-scaling, occlusion).

A second paired sweep on RodoSol (single-frame, saturated; mean over n=9 pairs, 3 seeds
× 3 folds) is a statistical wash at every cell (within ±0.04 on clean / down-scale;
±0.12 under glare / heavy blur; occlusion is the only collapse, 99→74.7→44.4→23.7; never
meaningfully positive). The two datasets agree: weakly positive only in the degraded
multi-frame regime, a wash on saturated single-frame, never moving a collapse boundary
by more than one severity step.

Severity ladders are per-dataset (`configs/<ds>.yaml` → `regime.ladder`). LRLPR-26
(~96-wide): blur = Gaussian kernel 3/5/7/9, glare radius 15/25/35 px. RodoSol / LP-2025
(256-wide crop): blur = 9/13/19/25, glare 40/67/93 px. Shared across datasets: down-scale
= factor 0.7/0.55/0.4 (cubic up); occlusion = thin vertical strips (4 px, Bernoulli
mask-prob 0.2/0.35/0.5, gray-128 fill). Single-frame sweeps degrade the HR crop first,
then down-sample to LR (matching the source notebooks).
