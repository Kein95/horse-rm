# Cross-domain zero-shot provenance (source -> LPLC)

Evidence for the cross-domain rows: source-trained checkpoints (RodoSol, UFPR-VeSV)
evaluated **untouched** on the LPLC legible set (weights frozen, never trained on LPLC).
Reproduce with `scripts/transfer_zeroshot.py` (see its `--help`).

## Target set (the oracle)

`target_manifest.tsv` lists the **N = 10,720** plates of the shared target: the union of
the `train`/`val`/`test` splits of `folds/scen0/fold_0_1.json`, deduped by
`(image_id, lp_idx)`, keeping `readable >= 1` (Poor/Good/Perfect; Illegible dropped).

| readable | class   | count |
|----------|---------|-------|
| 3        | Perfect | 5,449 |
| 2        | Good    | 3,510 |
| 1        | Poor    | 1,761 |
| —        | **Total** | **10,720** |

Columns: `image_id`, `lp_idx`, `readable` — identifiers and legibility only, **no pixels
or plate strings** (the LPLC dataset is access-gated). Use it to verify your build of the
target before training: `scripts/transfer_zeroshot.py` builds the same set and prints `N`;
it must equal 10,720 with the same per-class counts.

## Result JSONs

`crossdata_lplc_results_split.json` is the shipped variant (`refine_iters = 2`, the value
in `configs/rodosol.yaml` / `configs/ufpr.yaml`) and the one `transfer_zeroshot.py`
reproduces. `crossdata_lplc_results.json` is the companion run; its `ar` / `nar` numbers
are identical (only `ar_refine` differs marginally), kept for completeness.

Per source: `single_and_softvote_per_mode` (for `ar` / `nar` / `ar_refine`) with
`single_B` = single-model pooled mean ± **population** std, `softvote_A` = per-run
soft-vote mean ± std; `combined_LP_acc` = the all-checkpoint combined vote;
`headline_mode` = the reported decode mode. Each mode also carries `single_B_strata`
and `softvote_A_strata` = the per-legibility breakdown (`Perfect` / `Good` / `Poor`,
each `{lp, char}` mean ± std) that backs the per-stratum columns of the paper's
cross-domain table. `scripts/transfer_zeroshot.py --out` regenerates this schema.

- **RodoSol -> LPLC**, headline **AR**: single-model 82.85 ± 1.64, soft-vote 85.76 ± 1.14
  (9 checkpoints = 3 runs × 3 folds).
- **UFPR-VeSV -> LPLC**, headline **NAR**: single-model 94.68 ± 0.22, soft-vote 95.53
  (10 checkpoints = 1 run × 10 splits).

`ar_refine` degrades out-of-domain, so the headline is the strongest stable mode per
source — **not** the in-domain headline. The single-model row is the apples-to-apples
comparison vs single-model baselines; soft-vote is the stronger ensemble (prose).
