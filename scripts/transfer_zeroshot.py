#!/usr/bin/env python
"""Cross-domain zero-shot recognition: source-trained checkpoints evaluated UNTOUCHED on
the LPLC legible set (no retraining, weights frozen, the model never saw LPLC).

Reproduces the cross-domain rows (RodoSol -> LPLC, UFPR-VeSV -> LPLC): single-model and
ensemble accuracy, overall and per-legibility (Perfect / Good / Poor), on the correct
target set, with the correct per-source decode mode, failing loudly on any setup error.

Target set
  The shared target is the FULL LPLC legible set, N = 10,720 plates: the union of the
  train/val/test splits of one fold file (``folds/<scenario>/fold_0_1.json``), deduped by
  (image_id, lp_idx), keeping readable >= 1 (Poor/Good/Perfect; Illegible dropped). The
  legibility level rides along each sample and drives the per-class breakdown. ``--target
  fold0-test`` instead scores only that fold's test split (the in-domain-style ~4.3k subset).

Estimators (per decode mode)
  [B] single-model : mean +/- population std over every checkpoint -- the apples-to-apples
                     row vs single-model baselines.
  [A] soft-vote    : per-run soft-vote over that run's units (plain softmax, T=1), then
                     mean +/- population std over runs (run-to-run reproducibility).
  [C] combined     : one soft/hard vote over every checkpoint across all runs.

Headline decode mode is PER SOURCE: ar_refine is fragile out-of-domain, so the headline is
the strongest stable mode -- AR for RodoSol, NAR for UFPR-VeSV. (This differs from the
in-domain headline; do not reuse the in-domain mode here.) Override with ``--mode``.

A "run" is one training run's directory of unit checkpoints. RodoSol = 3 runs x 3 folds
(9 models); UFPR-VeSV = 1 run x 10 splits (10 models). With the repo trainer, a run dir is
``checkpoints/<ds>_run<i>`` holding ``fold_*_best.pth`` (the layout scripts/reproduce.py
trains into).

Example (RodoSol -> LPLC; train 3 runs first with scripts/reproduce.py):
    python scripts/transfer_zeroshot.py \
        --src-config configs/rodosol.yaml \
        --src-run checkpoints/rodosol_run0 \
        --src-run checkpoints/rodosol_run1 \
        --src-run checkpoints/rodosol_run2 \
        --target-config configs/lplc.yaml --target-data-root data/LPLC \
        --out results/crossdata_rodosol_to_lplc.json
"""
import argparse
import statistics as st
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from horse_rm.charset import build_charset
from horse_rm.data.datasets import collate_fn
from horse_rm.data.parsers import parse_lplc_fold, load_lplc_annotations
from horse_rm.data.single_frame import LPCropDataset
from horse_rm.engine.evaluate import run_test_modes
from horse_rm.engine.losses import decode_parseq_ids
from horse_rm.models.model import model_from_config
from horse_rm.utils.checkpoint import load_checkpoint
from horse_rm.utils.config import load_config

# ar_refine degrades out-of-domain (RodoSol ar_refine ~4 pts under ar); the cross-domain
# headline is the strongest stable mode per source, NOT the in-domain headline mode.
XDOM_HEADLINE_MODE = {'rodosol': 'ar', 'ufpr': 'nar'}
DECODE_MODES = ('ar', 'nar', 'ar_refine')
LEG_NAME = {3: 'Perfect', 2: 'Good', 1: 'Poor'}


def _charset(cfg):
    cs = build_charset(cfg['data'].get('charset_extra', ''), max_len=cfg['model'].get('max_len', 7))
    cfg['model']['num_chars'] = cs.num_chars
    return cs


# ----------------------------- target set --------------------------------------------
def _build_target(tgt_cfg, which):
    """Build the LPLC target samples + their legibility levels (loader order, shuffle=False).

    which='full-legible' -> union of fold_0_1 train/val/test, deduped by (image_id, lp_idx).
    which='fold0-test'   -> only that fold's test split.
    """
    d = tgt_cfg['data']
    root = Path(d['data_root'])
    scenario = d.get('scenario', 'scen0')
    min_readable = d.get('min_readable', 1)
    ann = load_lplc_annotations(root / 'annotations_formatted.json')
    images = root / 'images'
    fold = root / 'folds' / scenario / 'fold_0_1.json'
    if not fold.exists():
        sys.exit(f'ERROR: LPLC fold file not found: {fold} (check --target-data-root / scenario).')

    splits = ('train', 'val', 'test') if which == 'full-legible' else ('test',)
    seen, samples = set(), []
    for sp in splits:
        for s in parse_lplc_fold(fold, ann, images, sp, min_readable):
            key = (s['image_id'], s['lp_idx'])
            if key not in seen:
                seen.add(key)
                samples.append(s)
    levels = [s['readable'] for s in samples]
    return samples, levels


def _target_loader(samples, src_cfg, charset, batch_size):
    d = src_cfg['data']
    img = (d['img_height'], d['img_width'])
    hr = (d.get('hr_height', d['img_height']), d.get('hr_width', d['img_width']))
    ds = LPCropDataset(samples, img_size=img, hr_size=hr, charset=charset,
                       augment=False, use_occlusion=False)            # eval: no aug, no occlusion
    return DataLoader(ds, batch_size, shuffle=False, collate_fn=collate_fn,
                      num_workers=0, pin_memory=True)                 # workers=0: stable order, post-train safe


# ----------------------------- scoring (ported from the source eval) -----------------
def _score(preds, gts, levels):
    """Exact-match LP-acc + char-acc, overall and per-legibility (1=Poor..3=Perfect).

    char-acc = matched positions / max(len(pred), len(gt)), summed within each class -- this
    positional/max-length convention (the LPLC Table-VI convention) is what the cross-domain
    table reports; it intentionally supersedes run_test_modes' min-zip char-acc.
    """
    seq = 0
    sp = {1: [0, 0], 2: [0, 0], 3: [0, 0]}    # [seq_correct, count]
    cp = {1: [0, 0], 2: [0, 0], 3: [0, 0]}    # [char_correct, char_total]
    ct = [0, 0]
    for p, g, lev in zip(preds, gts, levels):
        ok = int(p == g)
        seq += ok
        sp[lev][1] += 1
        sp[lev][0] += ok
        cc = sum(1 for a, b in zip(p, g) if a == b)
        tt = max(len(p), len(g))
        cp[lev][0] += cc
        cp[lev][1] += tt
        ct[0] += cc
        ct[1] += tt
    n = max(1, len(gts))
    return {'overall': 100 * seq / n, 'char': 100 * ct[0] / max(1, ct[1]),
            'seqleg': {l: 100 * sp[l][0] / max(1, sp[l][1]) for l in (1, 2, 3)},
            'charleg': {l: 100 * cp[l][0] / max(1, cp[l][1]) for l in (1, 2, 3)}}


def _softmax_np(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))      # plain softmax (T=1), matching the source vote
    return e / e.sum(axis=-1, keepdims=True)


def _soft_hard(unit_logits, gts, levels, charset):
    """Per-run soft- and hard-vote over a run's units (folds/splits). Returns (soft, hard) score dicts."""
    stacked = np.stack(unit_logits, axis=0).astype(np.float32)       # [U, N, L, V]
    probs = _softmax_np(stacked)
    mean_probs = probs.mean(axis=0)
    n, length, _ = mean_probs.shape
    soft_ids = mean_probs.argmax(axis=-1)
    fold_ids = stacked.argmax(axis=-1)
    soft_preds = [decode_parseq_ids(soft_ids[i].tolist(), charset=charset) for i in range(n)]
    hard_preds = []
    for i in range(n):
        voted = []
        for pos in range(length):
            cnt = Counter(fold_ids[:, i, pos].tolist())
            top = cnt.most_common(2)
            voted.append(top[0][0] if (len(top) == 1 or top[0][1] > top[1][1])
                         else int(mean_probs[i, pos].argmax()))
        hard_preds.append(decode_parseq_ids(voted, charset=charset))
    return _score(soft_preds, gts, levels), _score(hard_preds, gts, levels)


def _vote_accum(prob_sum, argmax_list, gts, levels, charset):
    """All-checkpoint combined soft/hard vote from an accumulated softmax-sum + per-ckpt argmax."""
    mean_probs = prob_sum / max(1, len(argmax_list))
    n, length, _ = mean_probs.shape
    soft_ids = mean_probs.argmax(axis=-1)
    soft_preds = [decode_parseq_ids(soft_ids[i].tolist(), charset=charset) for i in range(n)]
    stack_am = np.stack(argmax_list, axis=0)
    hard_preds = []
    for i in range(n):
        voted = []
        for pos in range(length):
            cnt = Counter(stack_am[:, i, pos].tolist())
            top = cnt.most_common(2)
            voted.append(top[0][0] if (len(top) == 1 or top[0][1] > top[1][1])
                         else int(mean_probs[i, pos].argmax()))
        hard_preds.append(decode_parseq_ids(voted, charset=charset))
    return _score(soft_preds, gts, levels), _score(hard_preds, gts, levels)


def _ms(values):
    return (st.mean(values), st.pstdev(values) if len(values) > 1 else 0.0)   # population std (paper convention)


# ----------------------------- checkpoints -------------------------------------------
def _run_ckpts(run_path):
    """Unit checkpoints for one run dir: repo trainer ``fold_*_best.pth`` and the
    notebook layouts ``run_split*/best.pth`` / ``run_f*/best.pth``. A .pth path = a 1-unit run."""
    p = Path(run_path)
    if p.is_file():
        return [p]
    if not p.is_dir():
        sys.exit(f'ERROR: --src-run path does not exist: {p}')
    cks = sorted(p.glob('fold_*_best.pth'))
    for pat in ('run_split*/best.pth', 'run_split*/*_best.pth', 'run_f*/best.pth', 'run_f*/*_best.pth'):
        cks += sorted(p.glob(pat))
    if not cks:
        sys.exit(f'ERROR: no checkpoints under run dir {p} '
                 f'(expected fold_*_best.pth or run_split*/best.pth). Train the source first.')
    return cks


def _load_model(src_cfg, ck, device):
    """Build the source model and load the checkpoint, failing loudly on any architecture mismatch."""
    model = model_from_config(src_cfg).to(device)
    state = load_checkpoint(ck, map_location=device)
    sd = state['model'] if isinstance(state, dict) and 'model' in state else state
    incompat = model.load_state_dict(sd, strict=False)
    if incompat.missing_keys or incompat.unexpected_keys:
        sys.exit(
            f'ERROR: checkpoint {ck} does not match the source model architecture.\n'
            f'  missing keys (model has, ckpt lacks): {list(incompat.missing_keys)[:8]}\n'
            f'  unexpected keys (ckpt has, model lacks): {list(incompat.unexpected_keys)[:8]}\n'
            f'  Check --src-config matches how it was trained (use_edge / refine_iters / charset).')
    model.train(False)
    return model


# ----------------------------- main --------------------------------------------------
def _table(label, get):
    """Print Perfect/Good/Poor/Overall as 'Char +/-  LP +/-' from get(field, lev)->(mean, std)."""
    print(f'   [{label}]            Char Acc          LP Acc')
    for lev in (3, 2, 1):
        cm, cs = get('charleg', lev)
        lm, ls = get('seqleg', lev)
        print(f'        {LEG_NAME[lev]:8s}   {cm:6.2f}+/-{cs:4.2f}   {lm:6.2f}+/-{ls:4.2f}')
    cm, cs = get('char', None)
    lm, ls = get('overall', None)
    print(f'        {"Overall":8s}   {cm:6.2f}+/-{cs:4.2f}   {lm:6.2f}+/-{ls:4.2f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src-config', required=True, help='source dataset config (e.g. configs/rodosol.yaml)')
    ap.add_argument('--src-run', action='append', required=True, metavar='DIR',
                    help='one training run dir of unit checkpoints; repeat per run (RodoSol x3, UFPR x1)')
    ap.add_argument('--target-config', required=True, help='LPLC config (configs/lplc.yaml)')
    ap.add_argument('--target-data-root', default=None, help='override the LPLC data root')
    ap.add_argument('--target', choices=['full-legible', 'fold0-test'], default='full-legible',
                    help='full-legible = N=10,720 (paper); fold0-test = the fold-0 test subset')
    ap.add_argument('--mode', default=None, help='override the per-source headline decode mode')
    ap.add_argument('--out', default=None, help='write the full per-mode results to this JSON')
    args = ap.parse_args()

    src = load_config(args.src_config)
    tgt = load_config(args.target_config)
    if args.target_data_root:
        tgt['data']['data_root'] = args.target_data_root
    src_cs = _charset(src)
    tgt_cs = build_charset(tgt['data'].get('charset_extra', ''), max_len=tgt['model'].get('max_len', 7))
    if tgt_cs.num_chars != src_cs.num_chars:
        sys.exit(f'ERROR: charset mismatch (source {src_cs.num_chars} vs target {tgt_cs.num_chars} symbols); '
                 f'zero-shot transfer needs a shared charset.')

    src_ds = src['dataset']
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    bs = src['data']['batch_size']

    samples, levels = _build_target(tgt, args.target)
    cnt = Counter(levels)
    print(f'LPLC target [{args.target}]: N={len(samples)} '
          f'(Perfect={cnt.get(3, 0)}, Good={cnt.get(2, 0)}, Poor={cnt.get(1, 0)})')
    if args.target == 'full-legible' and len(samples) != 10720:
        print(f'  NOTE: expected N=10,720 for the full legible set; got {len(samples)} '
              f'(dataset version differs?). Numbers will not match the paper exactly.')
    loader = _target_loader(samples, src, src_cs, bs)

    # Per-source aggregation over runs and units.
    pool = {m: {'overall': [], 'char': [], 'seqleg': {1: [], 2: [], 3: []},
                'charleg': {1: [], 2: [], 3: []}} for m in DECODE_MODES}     # [B] single-model pool
    run_soft = {m: [] for m in DECODE_MODES}                                 # [A] per-run soft-vote dicts
    all_prob = {m: None for m in DECODE_MODES}                               # [C] running softmax sum
    all_argmax = {m: [] for m in DECODE_MODES}                              # [C] per-ckpt argmax
    gts_ref = None
    n_models = 0

    for run_i, run_path in enumerate(args.src_run, 1):
        ckpts = _run_ckpts(run_path)
        print(f'\n[run {run_i}] {Path(run_path).name}: {len(ckpts)} unit(s)')
        flog = {m: [] for m in DECODE_MODES}
        for ck in ckpts:
            model = _load_model(src, ck, device)
            res, gts = run_test_modes(model, loader, device, modes=list(DECODE_MODES), charset=src_cs)
            if gts_ref is None:
                gts_ref = gts
                if len(gts) != len(levels):
                    sys.exit(f'ERROR: target gts ({len(gts)}) != levels ({len(levels)}); loader order broke.')
            n_models += 1
            line = []
            for m in DECODE_MODES:
                logits_np, preds, _seq, _char = res[m]
                f16 = logits_np.astype(np.float16)                          # store half, vote in float32 (source-faithful)
                flog[m].append(f16)
                sc = _score(preds, gts, levels)
                pool[m]['overall'].append(sc['overall'])
                pool[m]['char'].append(sc['char'])
                for l in (1, 2, 3):
                    pool[m]['seqleg'][l].append(sc['seqleg'][l])
                    pool[m]['charleg'][l].append(sc['charleg'][l])
                lf = f16.astype(np.float32)
                p = _softmax_np(lf)
                all_prob[m] = p if all_prob[m] is None else all_prob[m] + p
                all_argmax[m].append(lf.argmax(axis=-1).astype(np.int16))
                line.append(f'{m} {sc["overall"]:.2f}')
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print('      ' + ' | '.join(line))
        # per-run ensemble: soft-vote the run's units (single-unit run -> that unit's score)
        for m in DECODE_MODES:
            if len(flog[m]) >= 2:
                soft_sc, _hard = _soft_hard(flog[m], gts_ref, levels, src_cs)
            else:
                idx = len(pool[m]['overall']) - 1                           # the single unit just scored
                soft_sc = {'overall': pool[m]['overall'][idx], 'char': pool[m]['char'][idx],
                           'seqleg': {l: pool[m]['seqleg'][l][idx] for l in (1, 2, 3)},
                           'charleg': {l: pool[m]['charleg'][l][idx] for l in (1, 2, 3)}}
            run_soft[m].append(soft_sc)

    if n_models == 0:
        sys.exit('ERROR: no checkpoints scored (every --src-run was empty).')

    # ---- Report ----
    n_runs = len(args.src_run)
    headline = args.mode or XDOM_HEADLINE_MODE.get(src_ds, 'nar')
    print('\n' + '=' * 70)
    print(f'{src_ds} -> LPLC zero-shot : {n_models} checkpoints = {n_runs} run(s)')
    print('  ZERO-SHOT: weights frozen, trained only on the source, never saw LPLC.')
    print('=' * 70)

    print(f'\n[B] SINGLE-MODEL, pooled over all {n_models} checkpoints (mean +/- population std):')
    for m in DECODE_MODES:
        _table(m, lambda f, l, _m=m: _ms(pool[_m][f] if l is None else pool[_m][f][l]))

    print(f'\n[A] PER-RUN soft-vote, mean +/- std over {n_runs} run(s):')
    for m in DECODE_MODES:
        _table(m, lambda f, l, _m=m: _ms([(d[f] if l is None else d[f][l]) for d in run_soft[_m]]))

    print(f'\n[C] ALL-{n_models} COMBINED soft/hard vote (single strongest number):')
    combined = {}
    for m in DECODE_MODES:
        soft_sc, hard_sc = _vote_accum(all_prob[m], all_argmax[m], gts_ref, levels, src_cs)
        combined[m] = {'lp_soft': soft_sc['overall'], 'lp_hard': hard_sc['overall'], 'char_soft': soft_sc['char']}
        print(f'   [{m:9s}] LP soft {soft_sc["overall"]:6.2f}  hard {hard_sc["overall"]:6.2f}  char {soft_sc["char"]:6.2f}')

    sb = _ms(pool[headline]['overall'])
    sa = _ms([d['overall'] for d in run_soft[headline]])
    print('\n' + '-' * 70)
    print(f'[HEADLINE] {src_ds} -> LPLC, decode mode = {headline}')
    print(f'   single-model [B] = {sb[0]:.2f} +/- {sb[1]:.2f}   (the table row)')
    print(f'   soft-vote    [A] = {sa[0]:.2f} +/- {sa[1]:.2f}   (prose)')
    print('   NOTE: cross-domain mode != in-domain mode; ar_refine degrades out-of-domain.')

    if args.out:
        import json

        def _strata(get):     # get(field, lev) -> (mean, std); per-legibility LP + char
            return {LEG_NAME[l]: {'lp': list(get('seqleg', l)), 'char': list(get('charleg', l))}
                    for l in (3, 2, 1)}

        paper = {}
        for m in DECODE_MODES:
            paper[m] = {
                'single_B': list(_ms(pool[m]['overall'])),
                'softvote_A': list(_ms([d['overall'] for d in run_soft[m]])),
                'char_single_B': list(_ms(pool[m]['char'])),
                'single_B_strata': _strata(lambda f, l, _m=m: _ms(pool[_m][f][l])),
                'softvote_A_strata': _strata(lambda f, l, _m=m: _ms([d[f][l] for d in run_soft[_m]])),
            }
        out = {f'{src_ds} -> LPLC': {
            'src': src_ds, 'nmodels': n_models, 'nruns': n_runs,
            'target': args.target, 'target_N': len(samples), 'headline_mode': headline,
            'single_and_softvote_per_mode': paper, 'combined_LP_acc': combined}}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2))
        print(f'\nWrote {args.out}')


if __name__ == '__main__':
    main()
