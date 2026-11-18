# Reproducibility

Everything trains **from scratch** - no external data, no pretrained weights. The model
is small (~20.6M params), so a single GPU suffices: a G4-class GPU is enough; an A100
only trains faster. We ran on G4 and A100. Seeds are fixed (base seed 42; `--seed`) and
cuDNN runs deterministically, but point estimates still vary with the GPU model / cuDNN /
driver - reproduce within the reported ± band, not bitwise-identically. From-scratch
training is GPU-days per dataset (one G4 or A100; the full 5-dataset suite is GPU-weeks).

## Shared recipe

One backbone, loss, and core optimizer across all datasets; only the schedule, input
resolution, and the LP-2025 dash-vocabulary patch differ.

- Encoder SVTRv2-Base (4-channel: RGB + imagined edge), STN rectifier, edge imaginator
  (~94K params), Full-PARSeq PLM head (K=6 orderings; AR / NAR / AR-refine tie ≤ 0.4).
- Loss `L = L_recog + 0.1 · L_edge`; deterministic Canny target trains the imaginator
  at training only (at test the edge channel is the model's own prediction).
- Batch size 64. AdamW + one-cycle (peak LR 3e-4, one-cycle warmup fraction
  pct_start 0.1 single-frame / 0.3 multi-frame, weight decay 1e-4, gradient clip 5.0),
  weight EMA (decay 0.99, warmup 10 single-frame / 5 multi-frame) for evaluation,
  drop-path 0.2. Soft-vote temperature 1.0 on every benchmark.
  Full per-dataset values in `configs/*.yaml`.
- 4× degradation-aware synthetic expansion on the RGB stream only (the dominant lever).
  All five datasets use the same `fold3` augmentation family (db_lighting / blur_fn /
  challenge_mix; config key `data.synthetic`), matching the source training notebooks.
  Mild strip occlusion (4-px strips, p=0.2) is applied on every dataset.
- ≈20.6M params at 64×256 (≈20.5M at 36×96 for LRLPR-26); this counts the active path
  after pruning SVTRv2's unused CTC head. The paper reports ≈24M (the full SVTRv2-Base
  including that inactive head); the forward pass is identical. Single forward pass per frame.

| Dataset    | Resolution | Frames | Epochs | Charset | Decode-time model |
|------------|------------|--------|--------|---------|-------------------|
| RodoSol    | 64×256     | 1      | 50     | 36      | single-frame      |
| UFPR-VeSV  | 64×256     | 1      | 50     | 36      | single-frame      |
| LPLC       | 64×256     | 1      | 50     | 36      | single-frame      |
| LP-2025    | 64×256     | 1      | 50     | 37 (+ `-`) | single-frame   |
| LRLPR-26   | 36×96      | 5      | 30     | 36      | multi-frame       |

Early-stopping patience 5 (LRLPR-26) to 15 (single-frame).

## Dataset sources

All five are public/third-party; obtain each from its official source and point the
config's `data.data_root` at it (`scripts/prepare_data.py` validates the layout). No
author-hosted data is used.

- **RodoSol-ALPR** - <https://github.com/raysonlaroca/rodosol-alpr-dataset> (license
  agreement required: sign and return the dataset release form before download).
- **LPLC** - <https://github.com/lmlwojcik/lplc-dataset> (usage agreement required:
  sign the dataset commitment/release form before download).
- **UFPR-VeSV** - <https://github.com/Lima001/UFPR-VeSV-Dataset> (license-gated:
  request access with an institutional/`.edu` email; UFPR vehicle-surveillance ALPR).
- **LP-2025** - <https://github.com/AvLab-CV/LP2025> (license agreement required;
  released with the Style-Preserving Generator / SPG, IEEE TCSVT 2025).
- **LRLPR-26** - ICPR 2026 LR-LPR competition: <https://icpr26lrlpr.github.io/>;
  Scenario-A is built from UFPR-SR-Plates
  (<https://github.com/valfride/UFPR-SR-Plates>); we use the competition release as provided.

Expected on-disk layout per dataset is described inline in `data/parsers.py`
(single-frame) and `data/datasets.py` (multi-frame).

## k-fold / split protocols

Two evaluation regimes, selected automatically per dataset:

**Shared fixed test → k-fold soft-vote ensemble** (LRLPR-26, RodoSol, LP-2025). All
folds share one official test set; we report the single model and, separately, the
unweighted mean of per-fold post-softmax probabilities (no test-set temperature or
weight tuning; the soft-vote temperature is fixed at 1.0 on every benchmark).

- **LRLPR-26 - 5-fold Scenario-B CV.** Scenario-A is always in train. The Scenario-B
  pool (10,000 tracks = 2,000 Brazilian + 8,000 Mercosur) is split into 5 folds; each
  fold's validation draws a fixed layout quota of 400 Brazilian + 1,600 Mercosur =
  2,000, so validation matches the Scenario-B test distribution. The partition is
  built once and cached to `<ckpt_dir>/fold_indices.json` (auditable, not merely
  seed-deterministic). Code: `utils/folds.make_scenario_b_val_kfold_splits`.
- **RodoSol - 3-fold, fold 0 = official split.** Pool = official train (8K) + official
  val (4K). Fold 0 keeps the official train/val. Folds 1–2 split the official train in
  half with a seeded partition (the RodoSol parser does not read type/layout, so the
  split is a plain seeded 50/50, not attribute-stratified); each half rotates as
  validation with the other half + official val as train, so every official-train
  sample is validated exactly once. Code: `utils/folds.make_rodosol_3fold`.
- **LP-2025 - custom 5-fold, fold 0 = official split.** Fold 0 = official train (13.6K)
  / official val (3.4K) (these are this parser's raw fold-0 counts: n_train=13,605 /
  n_val=3,410 / n_test=17,107; the paper's 13.2K / 16.7K are the dataset authors'
  readable-filtered figures). Folds 1–4 use a 4-way seeded partition of the official train:
  fold k validates on part (k−1), trains on the other three parts + the official val.
  Test (17.1K) is shared → soft-vote. Code: `utils/folds.make_lp2025_5fold`.

**Rotating test → cross-validation mean ± std** (LPLC, UFPR-VeSV). Each fold/split has
its own test; folds are **never** combined.

- **LPLC - official double 5-fold (40/20/40, 10 folds).** On the readable subset
  (11,083 plates across three OCR-annotated legibility levels; the cross-domain transfer
  target N=10,720 is the union of one fold's train/val/test, a deduped subset of this set). Each `folds/<scenario>/
  fold_<k>_<iter>.json` lists train/val/test paths; we keep raw paths only (no `_c_X`
  pre-augmented variants) so each LP appears in exactly one split, and filter by
  legibility (`min_readable`), validity, occlusion, 7-char OCR, and a filename-OCR
  cross-check. Code: `data/parsers.parse_lplc_fold`.
- **UFPR-VeSV - 10 official splits.** `splits/<n>/{train,val,test}.txt` joined with
  `annotations.json`; the 10 splits are the dataset's official stratification with each
  vehicle confined to one fold, and we report results by the infrared flag (≈ 21.5%).
  Code: `data/parsers.parse_vesv_split`.

Seeds: 3 seeds for the shared-test sets and LPLC; the 10 UFPR-VeSV splits are one run.
(The paper's 3 reruns shared one seed - their spread is hardware nondeterminism;
`scripts/reproduce.py` instead trains distinct seeds 42/43/44, giving a reproducible
± band of comparable magnitude. Same protocol, comparable width, not identical numbers.)

## Commands

```bash
pip install -r requirements.txt && pip install -e .

# LRLPR-26 (multi-frame, 5-fold ScenB)
python scripts/train.py --config configs/lrlpr.yaml --all-folds --data-root <DATA>/LRLPR-26
python scripts/eval.py  --config configs/lrlpr.yaml --data-root <DATA>/LRLPR-26

# Edge-off regime-map arm (same recipe, prior disabled)
python scripts/train.py --config configs/ablation_noedge.yaml --all-folds --data-root <DATA>/LRLPR-26

# RodoSol / LP-2025 (shared test -> ensemble)
python scripts/train.py --config configs/rodosol.yaml --all-folds --data-root <DATA>/RodoSol-ALPR
python scripts/eval.py  --config configs/rodosol.yaml --data-root <DATA>/RodoSol-ALPR
python scripts/train.py --config configs/lp2025.yaml  --all-folds --data-root <DATA>/LP2025
python scripts/eval.py  --config configs/lp2025.yaml  --data-root <DATA>/LP2025

# LPLC / UFPR-VeSV (rotating test -> CV mean +/- std)
python scripts/train.py --config configs/lplc.yaml --all-folds --data-root <DATA>/LPLC
python scripts/eval.py  --config configs/lplc.yaml --data-root <DATA>/LPLC
python scripts/train.py --config configs/ufpr.yaml --all-folds --data-root <DATA>/UFPR-VeSV
python scripts/eval.py  --config configs/ufpr.yaml --data-root <DATA>/UFPR-VeSV

# Zero-shot transfer onto the full LPLC legible set (N=10,720); operating-regime map
# (paired edge-on/off severity sweep -> results/regime_map.md); edge-channel equivalence
# control; edge-map figure. Pass one --src-run per training run (RodoSol 3, UFPR-VeSV 1);
# single-model + soft-vote + per-legibility strata; headline mode AR / NAR per source.
python scripts/transfer_zeroshot.py --src-config configs/ufpr.yaml \
    --src-run checkpoints/ufpr_run0 \
    --target-config configs/lplc.yaml --target-data-root <DATA>/LPLC \
    --out results/crossdata_ufpr_to_lplc.json
#  provenance + the N=10,720 target oracle: results/provenance/crossdata/
python scripts/regime_sweep.py --config configs/lrlpr.yaml \
    --ckpt-on checkpoints/lrlpr --ckpt-off checkpoints/lrlpr_noedge --out results/regime_lrlpr.json
python scripts/edge_invariance_control.py --config configs/lp2025.yaml --ckpt checkpoints/lp2025/fold_0_best.pth
python scripts/edgemap_export.py --config configs/lrlpr.yaml --ckpt checkpoints/lrlpr/fold_0_best.pth
```

`scripts/prepare_data.py` reports parsed track/sample counts so the split is visible
before training. Each dataset's expected layout is described inline in `data/parsers.py`
(single-frame) and `data/datasets.py` (multi-frame).

## Reproduce a headline number end-to-end

`scripts/reproduce.py` runs the training runs and aggregates to the paper headline row
(mean +/- population std; per-dataset headline decode mode), with no private data and no
shipped weights:

```bash
python scripts/reproduce.py --config configs/rodosol.yaml --data-root <DATA>/RodoSol-ALPR --runs 3
python scripts/reproduce.py --config configs/lplc.yaml    --data-root <DATA>/LPLC        --runs 3
python scripts/reproduce.py --config configs/ufpr.yaml    --data-root <DATA>/UFPR-VeSV   --runs 1
python scripts/reproduce.py --config configs/lrlpr.yaml   --run-dir checkpoints/lrlpr --aggregate-only  # after train.py --all-folds wrote checkpoints/lrlpr/fold_*/
```

Each run trains into `checkpoints/<dataset>_run<i>` with seed `42+i`; `--aggregate-only`
skips training and aggregates existing run dirs. Shared-test sets and LPLC use 3 runs (the
+/- spans runs); UFPR-VeSV uses 1 run over its 10 official splits (the +/- spans splits).
The official dataset releases already include the required splits/folds (UFPR-VeSV `splits/`,
LPLC `folds/` + `annotations_formatted.json`); RodoSol and LP-2025 folds are built in-code, so
no split-generator is needed.

## Expected numbers

See [results/main_results.md](../results/main_results.md) (per-dataset single / ensemble
/ CV, decode modes, cross-domain) and [results/regime_map.md](../results/regime_map.md)
(edge-on/off Δ). Datasets and trained weights are released separately (see README).

Provenance: [results/provenance/](../results/provenance/) bundles the per-fold metrics
manifest (all 118 runs), the recomputed single-model aggregates (matching the paper
table), and the lightweight per-fold artifacts (summaries, per-track predictions,
histories, fold indices) under `runs/` - the heavy logits/weights are released
separately. Regenerate with
`python scripts/certify_results.py --results-root <PATH-TO-RESULTS> --mirror results/provenance/runs`.
