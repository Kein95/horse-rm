# HORSE-RM: Recognition-First License Plate Recognition under Degradation for Smart-City Traffic

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE) ![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg) ![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg) ![From scratch](https://img.shields.io/badge/training-from%20scratch-success.svg)

Reference implementation for **"HORSE-RM: Recognition-First License Plate Recognition under Degradation for Smart-City Traffic"**, accepted at RIVF 2026 - The 20th International Conference on Computing and Communication Technologies.

<p align="center"><img src="assets/arch_fig1.png" width="640" alt="HORSE-RM architecture: single-frame and multi-frame pipelines"></p>

## Overview

Degraded license plates are commonly handled by a super-resolution / restoration
stage that rebuilds pixels before recognition - but optimizing pixel quality can
invent characters that were never there. HORSE-RM instead feeds the recognizer a
**structural cue**: a binary **Canny** edge map (with non-maximum suppression and
hysteresis) imagined from the low-resolution input and routed straight to the reader.
At test the predicted channel is nearly input-invariant, so it acts as a training-time
regularizer, not per-image structure read at inference.

The contribution is not a single accuracy number but an **operating-regime map**: a
characterization of *where* the recognizer resists degradation and *where* it collapses,
across degradation type and severity, five benchmarks, and plate layouts. The edge prior
is one component on that map - largest (still within-noise) margin on degraded multi-frame
inputs, a wash on near-saturated or mid-quality single-frame benchmarks.

Everything is **trained from scratch** - no external data and no pretrained backbones.
The full model is ~20.6M parameters at 64×256 (the edge imaginator is ~94K, ≈0.5%).
This is the active path: the release prunes SVTRv2's unused CTC head, so the full
SVTRv2-Base forward count (which includes that inactive head) is ~24M on an identical
forward pass.

## Contents

- [Project structure](#project-structure)
- [Installation](#installation)
- [Datasets](#datasets)
- [Data and ethics](#data-and-ethics)
- [Training (from scratch)](#training-from-scratch)
- [Evaluation](#evaluation)
- [Pre-trained models](#pre-trained-models)
- [Results](#results)
- [Reproducibility](#reproducibility)
- [Citation](#citation)
- [License](#license)

<details>
<summary><h2>Project structure</h2></summary>

```
horse-rm/
├── src/horse_rm/                 # importable package (pip install -e .)
│   ├── constants.py              # base recipe + charset / PARSeq-vocab defaults (configs override)
│   ├── charset.py                # Charset: char<->idx encode/decode (36, or 37 with dash for LP-2025)
│   ├── models/
│   │   ├── stn.py                # spatial-transformer rectifier (aligns the plate before reading)
│   │   ├── edge_imaginator.py    # ~94K-param head imagining a Canny edge map from the LR input
│   │   ├── encoder.py            # SVTRv2-Base visual encoder, 4-channel (RGB+edge), random init
│   │   ├── fusion.py             # attention fusion over frames (num_frames=1 -> weighted identity)
│   │   ├── decoder_parseq.py     # Full-PARSeq PLM head; NAR / AR / AR-refine decode
│   │   └── model.py              # end-to-end wiring: STN -> edge -> encoder -> fusion -> decoder
│   ├── data/
│   │   ├── datasets.py           # multi-frame dataset, track parser, collate, strip-mask occlusion
│   │   ├── augment.py            # 4x degradation-aware synthetic expansion (multi-frame; RGB only)
│   │   ├── single_frame.py       # single-frame crop dataset + 4x synthetic wrapper + lr_aug
│   │   ├── parsers.py            # per-dataset readers (RodoSol/LPLC/LP-2025/UFPR-VeSV): corners, labels, splits
│   │   ├── transforms.py         # albumentations factories (train / val / HR streams)
│   │   ├── build.py              # multi-frame: parse -> fold-cache -> DataLoaders
│   │   └── single_build.py       # single-frame: per-dataset folds -> loaders (eval_kind ensemble/cv_mean)
│   ├── engine/
│   │   ├── losses.py             # L = L_recog + 0.1 * L_edge (PLM cross-entropy + edge term)
│   │   ├── train.py              # one-cycle AdamW + weight EMA + warmup-gated early stop
│   │   ├── evaluate.py           # decode in ar/nar/ar_refine; plate + char accuracy
│   │   └── ensemble.py           # k-fold soft / hard / layout vote; CV mean +/- population std
│   └── utils/
│       ├── config.py             # YAML config load + merge over constants.py
│       ├── folds.py              # fold builders: ScenB 5-fold, RodoSol 3-fold, LP-2025 5-fold
│       ├── ema.py                # exponential-moving-average weight tracker
│       ├── metrics.py            # seq / char accuracy + confusion-pair tallies
│       ├── seed.py               # deterministic seeding (Python / NumPy / Torch / workers)
│       └── checkpoint.py         # state-dict save / load
├── configs/                      # base.yaml (shared recipe) + one YAML per dataset/regime: lrlpr, rodosol, lplc, lp2025, ufpr, ablation_noedge
├── scripts/
│   ├── reproduce.py              # end-to-end: N runs -> aggregate -> paper headline row (mean +/- pop-std)
│   ├── prepare_data.py           # parse + report split counts before training
│   ├── train.py / eval.py        # train all folds / score (auto soft-vote vs CV-mean per dataset)
│   ├── transfer_zeroshot.py      # zero-shot cross-domain transfer (e.g. UFPR/RodoSol -> LPLC)
│   ├── regime_sweep.py           # paired edge-on/off severity sweep -> results/regime_map.md
│   ├── regime_eval.py            # single-arm per-augment robustness probe (regime_sweep is canonical)
│   ├── edge_invariance_control.py# edge-channel control (real / zero / mean / shuffle)
│   ├── edgemap_export.py         # export imagined edge maps for the figure
│   └── certify_results.py        # walk RESULTS -> per-fold manifest + aggregates (+ --mirror)
├── notebooks/                    # 01_reproduce_lrlpr.ipynb (thin; just wires paths and calls scripts)
├── results/                      # main_results.md · regime_map.md · provenance/ (per-fold manifest + artifacts)
├── tests/                        # test_smoke.py (CPU: imports · 4-regime model build+forward · all configs)
└── docs/                         # REPRODUCIBILITY.md (seeds, hardware, dataset sources, exact commands)
```

</details>

<details>
<summary><h2>Installation</h2></summary>

```bash
git clone https://github.com/Kein95/horse-rm && cd horse-rm
pip install -r requirements.txt
pip install -e .
python tests/test_smoke.py          # CPU sanity check - no data/weights/GPU needed
```
Tested with Python ≥ 3.9, PyTorch ≥ 2.1, CUDA 11.8+. A single GPU is sufficient.

</details>

<details>
<summary><h2>Datasets</h2></summary>

Five public datasets across two countries and three Latin-script layouts (Brazilian,
Mercosur, Taiwanese): **RodoSol**, **UFPR-VeSV**, **LPLC**, **LP-2025** (single-frame),
and **LRLPR-26** (multi-frame). Each has its own config in `configs/`. Download from the
official public source and point the config at it - no author-hosted data is required;
see [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for per-dataset sources, layout,
and the exact k-fold / split protocols.

```bash
python scripts/prepare_data.py --config configs/lrlpr.yaml --data-root /path/to/LRLPR-26
```

</details>

<details>
<summary><h2>Data and ethics</h2></summary>

All five datasets are obtained from their official, access-gated sources under each
dataset's own license - 4 of the 5 require a signed agreement or institutional request
(see [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)) and are for academic,
non-commercial research only. This repository redistributes **no dataset pixels and no
ground-truth labels**: the provenance bundle ships aggregate metrics, per-track OK/NG
correctness flags (plate strings redacted), and a cross-domain target manifest carrying
only plate identifiers and legibility levels. Obtain each dataset from its own source.

</details>

<details>
<summary><h2>Training (from scratch)</h2></summary>

```bash
# multi-frame, 5-fold (LRLPR-26)
python scripts/train.py --config configs/lrlpr.yaml --all-folds

# single-frame (RodoSol / LP-2025 / LPLC / UFPR-VeSV)
python scripts/train.py --config configs/rodosol.yaml --all-folds

# edge-off regime-map arm (same recipe, structural prior disabled)
python scripts/train.py --config configs/ablation_noedge.yaml --all-folds
```

</details>

<details>
<summary><h2>Evaluation</h2></summary>

```bash
# shared-test datasets -> k-fold soft / hard / layout vote
python scripts/eval.py --config configs/lrlpr.yaml --ckpt-dir checkpoints/lrlpr
# rotating-test datasets -> cross-validation mean +/- std
python scripts/eval.py --config configs/ufpr.yaml  --ckpt-dir checkpoints/ufpr
```
Decode modes `ar` / `nar` / `ar_refine` tie within 0.4 points. The scoring mode
(ensemble vs CV mean) is selected automatically per dataset.

</details>

<details>
<summary><h2>Pre-trained models</h2></summary>

None, by design: this release reproduces every result from scratch rather than shipping
weights. All numbers below reproduce with the commands above **given dataset access and
compute**; 4 of the 5 datasets are license-gated and from-scratch training is GPU-days per
dataset. Seeds are fixed, but point estimates vary with GPU/cuDNN/driver: reproduce within
the reported ± band, not bitwise-identically.

</details>

<details>
<summary><h2>Results</h2></summary>

Plate recognition rate (%, intra-dataset ground-truth crop). `Single` = single
embeddable model; `Ens./CV` = k-fold soft-vote on shared-test sets, or cross-validation
mean ± std on rotating-test sets.

| Dataset    | Single        | Ens. / CV       | Protocol            |
|------------|---------------|-----------------|---------------------|
| RodoSol    | 98.99 ± 0.03  | **99.23 ± 0.03**| 3-fold, shared test |
| UFPR-VeSV  | 98.56 ± 0.33 (CV)              || 10 splits, CV mean  |
| LPLC       | 93.76 ± 0.03 (CV)              || double 5-fold CV    |
| LP-2025    | 86.25 ± 0.07  | **87.02 ± 0.10**| 5-fold, shared test |
| LRLPR-26   | 80.20 ± 0.28  | **82.40 ± 0.27**| 5-fold, shared test |

**Regime map (edge on − off, single model):** LRLPR-26 **+0.28** (degraded), LP-2025
−0.01 (mid-quality), RodoSol +0.02 (saturated). The +0.28 is a small single-model gain
that vanishes under 5-fold soft-vote; across the 13-cell synthetic degradation sweep the
paired effect is not significant, and it is a wash on the other datasets.
Degradation-aware synthetic training is the dominant lever (+1.58 vs +0.43, from the
prior single-frame LVT-EG ablation).

<p align="center"><img src="assets/regime_map.png" width="460" alt="Regime map: edge on−off (Δ, points) vs degradation severity across datasets and corruption types"></p>

Full tables (decode modes, cross-domain transfer, strata, the LRLPR-26 sweep) in
[results/main_results.md](results/main_results.md) and
[results/regime_map.md](results/regime_map.md).

</details>

<details>
<summary><h2>Reproducibility</h2></summary>

Seeds, hardware, the compute envelope, the nondeterminism caveat, and exact per-result
commands are in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

</details>

<details open>
<summary><h2>Citation</h2></summary>

```bibtex
@inproceedings{kienho2026horserm,
  title     = {{HORSE-RM}: Recognition-First License Plate Recognition under Degradation for Smart-City Traffic},
  author    = {Kien Ho Trung and Truong-Binh Duong},
  booktitle = {RIVF 2026 - The 20th International Conference on Computing and Communication Technologies},
  year      = {2026}
}
```

</details>

## License

Released under the **Apache License 2.0** - see [LICENSE](LICENSE). The copyright holder
is Kien Ho Trung and Truong-Binh Duong. The SVTRv2 encoder
architecture is derived from OpenOCR (also Apache-2.0); see [NOTICE](NOTICE).
