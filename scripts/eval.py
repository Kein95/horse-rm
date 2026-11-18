#!/usr/bin/env python
"""Evaluate HORSE-RM.

Two scoring modes are selected automatically from the dataset:
  - ensemble : shared test set ensembled across folds (LRLPR / RodoSol / LP2025)
               -> soft / hard / layout vote per decode mode;
  - cv_mean  : per-fold test averaged across folds (LPLC / UFPR)
               -> mean +/- std of per-fold accuracy per decode mode.

Examples:
    python scripts/eval.py --config configs/lrlpr.yaml  --ckpt-dir checkpoints/lrlpr
    python scripts/eval.py --config configs/ufpr.yaml    --ckpt-dir checkpoints/ufpr
    python scripts/eval.py --config configs/rodosol.yaml --ckpt checkpoints/rodosol/fold_0_best.pth
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from horse_rm.charset import build_charset
from horse_rm.data.build import parse_split, build_test_loader
from horse_rm.data.single_build import build_single_folds, single_fold_loaders, EVAL_KIND
from horse_rm.engine.ensemble import ensemble_modes
from horse_rm.engine.evaluate import run_test_modes
from horse_rm.models.model import model_from_config
from horse_rm.utils.checkpoint import load_checkpoint
from horse_rm.utils.config import load_config


def _charset(cfg):
    cs = build_charset(cfg['data'].get('charset_extra', ''), max_len=cfg['model'].get('max_len', 7))
    cfg['model']['num_chars'] = cs.num_chars
    return cs


def _filter(plate, charset):
    return ''.join(c for c in plate.upper() if c in charset.char2idx)


def _cv_mean(ckpt_dir, modes):
    """Mean +/- std of per-fold test accuracy from saved summary.json files."""
    summaries = [json.loads(p.read_text()) for p in sorted(Path(ckpt_dir).glob('fold_*/summary.json'))]
    if not summaries:
        return None
    out = {}
    for m in modes:
        seq = [s[f'test_seq_{m}'] for s in summaries if f'test_seq_{m}' in s]
        if seq:
            std = float(np.std(seq, ddof=0)) if len(seq) > 1 else 0.0  # population std (matches the paper CV convention + certify_results.py)
            out[m] = {'mean': float(np.mean(seq)), 'std': std, 'n': len(seq)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--data-root', default=None)
    ap.add_argument('--ckpt-dir', default=None)
    ap.add_argument('--ckpt', default=None, help='evaluate a single checkpoint instead of aggregating')
    ap.add_argument('--mode', default=None)
    ap.add_argument('--override', nargs='*', default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, overrides=args.override)
    if args.data_root:
        cfg['data']['data_root'] = args.data_root
    charset = _charset(cfg)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    d, e = cfg['data'], cfg['eval']
    img = (d['img_height'], d['img_width'])
    track = d.get('type', 'multi')
    ckpt_dir = args.ckpt_dir or f"checkpoints/{cfg['dataset']}"

    # --- single-checkpoint evaluation ---
    if args.ckpt:
        model = model_from_config(cfg).to(device)
        model.load_state_dict(load_checkpoint(args.ckpt, map_location=device)['model'], strict=False)
        if track == 'multi':
            _, test_samples = parse_split(d['data_root'])
            te = build_test_loader(test_samples, img_size=img, batch_size=d['batch_size'])
        else:
            folds, _ = build_single_folds(cfg)
            _, _, te = single_fold_loaders(folds[0], cfg, charset)
        modes = [args.mode] if args.mode else e['modes']
        results, _ = run_test_modes(model, te, device, modes=modes, charset=charset)
        for m, (_, _, seq_acc, char_acc) in results.items():
            print(f'[{m:10}] seq={seq_acc:.2f}% char={char_acc:.2f}%')
        return

    # --- aggregate evaluation ---
    eval_kind = 'ensemble' if track == 'multi' else EVAL_KIND.get(cfg['dataset'], 'ensemble')
    if eval_kind == 'cv_mean':
        out = _cv_mean(ckpt_dir, e['modes'])
        if not out:
            print(f'No per-fold summaries under {ckpt_dir}. Train first.')
            return
        for m, r in out.items():
            print(f"[{m:10}] {r['mean']:.2f} +/- {r['std']:.2f}  (n={r['n']} folds)")
        Path(ckpt_dir, 'cv_mean_results.json').write_text(json.dumps(out, indent=2))
        return

    # ensemble: collect ground-truth in the shared-test order
    if track == 'multi':
        _, test_samples = parse_split(d['data_root'])
        gts = [s['label'] for s in test_samples]
        n_folds = cfg['folds']['n_folds']
    else:
        folds, _ = build_single_folds(cfg)
        gts = [_filter(s['plate'], charset) for s in folds[0]['test']]
        n_folds = len(folds)
    summary = ensemble_modes(ckpt_dir, gts, modes=e['modes'], temp=e['ensemble_temp'],
                             use_layout=e['use_layout'], n_folds=n_folds, charset=charset)
    if not summary:
        print(f'No per-fold logits under {ckpt_dir}. Train first.')
        return
    for m, r in summary.items():
        line = (f"[{m:10}] soft(T={e['ensemble_temp']})={r['soft']:.2f}%  "
                f"hard={r['hard']:.2f}%")
        if e['use_layout']:
            line += f"  +layout={r['layout']:.2f}%"
        print(line)
    Path(ckpt_dir, 'ensemble_results.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
