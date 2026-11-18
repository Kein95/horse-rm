#!/usr/bin/env python
"""Verify a dataset is laid out correctly and report fold/sample counts.

Multi-frame (LRLPR-26):
    <data_root>/{train,test}/<Scenario>/<Layout>/<track>/{annotations.json, lr-*, hr-*}
Single-frame (RodoSol/LP2025/LPLC/UFPR-VeSV): see data/parsers.py for each layout.

Example:
    python scripts/prepare_data.py --config configs/lrlpr.yaml --data-root /path/to/LRLPR-26
    python scripts/prepare_data.py --config configs/rodosol.yaml --data-root /path/to/RodoSol-ALPR
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from horse_rm.data.build import parse_split
from horse_rm.data.single_build import build_single_folds
from horse_rm.utils.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--data-root', default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.data_root:
        cfg['data']['data_root'] = args.data_root
    root = Path(cfg['data']['data_root'])
    if not root.exists():
        print(f'ERROR: data root not found: {root}')
        sys.exit(1)

    if cfg['data'].get('type', 'multi') == 'multi':
        train_samples, test_samples = parse_split(root)
        print(f'Train tracks: {len(train_samples)} | Test tracks: {len(test_samples)}')
        for k, v in sorted(Counter((s['scenario'], s['layout']) for s in train_samples).items()):
            print(f'  {k}: {v}')
        ok = bool(train_samples)
    else:
        folds, eval_kind = build_single_folds(cfg)
        print(f"Dataset '{cfg['data']['dataset']}': {len(folds)} folds ({eval_kind})")
        for f in folds:
            print(f"  fold {f['fold']}: train={len(f['train'])} val={len(f['val'])} test={len(f['test'])}")
        ok = bool(folds) and all(f['train'] for f in folds)

    if not ok:
        print('No samples parsed - check the directory layout (see data/parsers.py).')
        sys.exit(1)


if __name__ == '__main__':
    main()
