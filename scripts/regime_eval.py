#!/usr/bin/env python
"""Quick per-augment robustness probe: evaluate one checkpoint on the clean test set
and under each synthetic-augment family (db_lighting / blur_fn / challenge_mix).

NOTE: this is a single-arm convenience probe. The paper's operating-regime map
(results/regime_map.md) is reproduced by ``scripts/regime_sweep.py``, which runs the
paired edge-on/off severity ladder (clean/blur/down-scale/glare/occlusion).

Example:
    python scripts/regime_eval.py --config configs/lrlpr.yaml \
        --ckpt checkpoints/lrlpr/fold_0_best.pth --mode ar_refine
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from horse_rm.constants import CHAR2IDX
from horse_rm.data.augment import DEGRADE_LEVELS, DEGRADE_NAMES
from horse_rm.data.build import parse_split
from horse_rm.data.datasets import collate_fn, seed_worker
from horse_rm.data.transforms import get_val_transforms
from horse_rm.engine.evaluate import run_test_modes
from horse_rm.models.model import model_from_config
from horse_rm.utils.checkpoint import load_checkpoint
from horse_rm.utils.config import load_config


class _DegradedTest(Dataset):
    """Test tracks re-read from disk, optionally passed through a degradation op."""

    def __init__(self, samples, img_size, degrade=None):
        self.samples = samples
        self.degrade = degrade
        self.tf = get_val_transforms(img_size[0], img_size[1])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        lr_imgs = []
        for p in item['lr_paths']:
            raw = cv2.imread(str(p))
            if raw is None:
                raise RuntimeError(f'Failed to read LR image: {p}')
            img = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            if self.degrade is not None:
                img = self.degrade(image=img)['image']
            lr_imgs.append(self.tf(image=img)['image'])
        target = [CHAR2IDX.get(c, 0) for c in item['label'] if c in CHAR2IDX] or [1]
        lr_stack = torch.stack(lr_imgs)
        return lr_stack, lr_stack, torch.tensor(target, dtype=torch.long), len(target), item['label']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data-root', default=None)
    ap.add_argument('--mode', default='ar_refine')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.data_root:
        cfg['data']['data_root'] = args.data_root
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    d = cfg['data']
    img_size = (d['img_height'], d['img_width'])

    model = model_from_config(cfg).to(device)
    ck = load_checkpoint(args.ckpt, map_location=device)
    model.load_state_dict(ck['model'], strict=False)

    _, test_samples = parse_split(cfg['data']['data_root'])

    regimes = [('clean', None)] + list(zip(DEGRADE_NAMES, DEGRADE_LEVELS))
    results = {}
    for name, degrade in regimes:
        ds = _DegradedTest(test_samples, img_size, degrade=degrade)
        loader = DataLoader(ds, d['batch_size'], shuffle=False, collate_fn=collate_fn,
                            num_workers=0, pin_memory=True, worker_init_fn=seed_worker)
        mode_results, _ = run_test_modes(model, loader, device, modes=[args.mode])
        seq_acc = mode_results[args.mode][2]
        results[name] = seq_acc
        print(f'[{name:14}] {args.mode}: seq={seq_acc:.2f}%')

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
