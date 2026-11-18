#!/usr/bin/env python
"""Operating-regime map: paired edge-on/off robustness sweep over a severity ladder.

Reproduces the regime map (results/regime_map.md): take matched edge-ON and edge-OFF
checkpoints (same recipe, same folds/seeds), degrade the test set at test time along a
fixed severity ladder, and report per-cell accuracy for each arm plus the paired
delta (on - off). NAR decode, deterministic per-(item, kind, severity) corruption so
the two arms see identical inputs.

Severity ladder is PER-DATASET (config key ``regime.ladder``; falls back to the
~96-wide default below). For the 256-wide single-frame sets (RodoSol / LP-2025) the
ladder widens to match the source regime sweeps, e.g. blur kernel 9/13/19/25 and glare
radius 40/67/93; the occlusion fraction 0.2/0.35/0.5 (severity-1 = the training strip
density) is the same across datasets.

Corruption fidelity matches the source regime notebooks:
  - single-frame: the severity is applied to the HR crop FIRST, then the HR->LR step
    (blur+resize) follows -- blurring the HR crop then down-sampling is not the same as
    blurring the already-LR image;
  - glare: an elliptical bright spot drawn with the per-item python RNG;
  - occlusion: 4-px vertical gray (128) strips, kept/dropped by a Bernoulli draw from a
    fixed Generator so every item sees the same strip pattern at a given severity.

Usage:
    python scripts/regime_sweep.py --config configs/lrlpr.yaml \
        --ckpt-on  checkpoints/lrlpr/        \
        --ckpt-off checkpoints/lrlpr_noedge/ --out results/regime_lrlpr.json
``--ckpt-on/--ckpt-off`` may be a single .pth or a dir; folds are paired and averaged.
A dir is scanned for ``fold_*_best.pth`` (repo trainer layout) and ``run_f*/best.pth`` /
``run_split*/best.pth`` (notebook layout). Point at each seed's dir and pool the JSONs
for the n=15 map (RodoSol pools to n=9: 3 folds x 3 seeds).
"""
import argparse
import json
import random
import statistics
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from horse_rm.charset import build_charset
from horse_rm.data.build import parse_split
from horse_rm.data.datasets import collate_fn, seed_worker
from horse_rm.data.single_frame import crop_plate, degrade_image, _read_rgb, _normalize
from horse_rm.data.transforms import get_val_transforms
from horse_rm.engine.evaluate import run_test_modes
from horse_rm.models.model import model_from_config
from horse_rm.utils.checkpoint import load_checkpoint
from horse_rm.utils.config import load_config

# Default severity ladder (~96-wide, matches the LRLPR regime sweep). 256-wide datasets
# override via cfg['regime']['ladder']. kind -> list of severity values (index = level 1..).
DEFAULT_LADDER = {
    'blur': [3, 5, 7, 9],          # Gaussian kernel size
    'lowres': [0.7, 0.55, 0.4],    # down-scale factor (area down, cubic up)
    'glare': [15, 25, 35],         # glare radius
    'occlusion': [0.2, 0.35, 0.5], # fraction of 4-px strips masked (gray 128)
}


def _cells(ladder):
    return [('clean', 0)] + [(k, s) for k, vals in ladder.items() for s in range(1, len(vals) + 1)]


def _stable_seed(idx, kind, sev):
    return (idx * 1000003 + sev * 9176 + (zlib.crc32(kind.encode()) & 0xFFFF)) % (2 ** 31 - 1)


def degrade_crop(img, kind, sev, ladder):
    """Apply one severity cell to an RGB uint8 image (deterministic per the seeds set in
    the dataset). Mirrors the source regime-sweep degrade_crop (blur/lowres/glare/occ)."""
    if kind == 'clean' or sev == 0:
        return img
    h, w = img.shape[:2]
    if kind == 'blur':
        k = ladder['blur'][sev - 1]
        return cv2.GaussianBlur(img, (k, k), 0)
    if kind == 'lowres':
        f = ladder['lowres'][sev - 1]
        small = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    if kind == 'glare':
        out = img.copy().astype(np.float32)
        mr = ladder['glare'][sev - 1]
        cx = random.randint(w // 4, 3 * w // 4); cy = random.randint(h // 4, 3 * h // 4)
        rx = random.randint(mr // 2, mr); ry = random.randint(max(4, mr // 4), max(6, mr // 2))
        yy, xx = np.ogrid[:h, :w]
        mask = ((xx - cx) ** 2 / max(rx ** 2, 1) + (yy - cy) ** 2 / max(ry ** 2, 1)) <= 1.0
        out[mask] = out[mask] * 0.3 + 255 * 0.7
        return np.clip(out, 0, 255).astype(np.uint8)
    if kind == 'occlusion':
        out = img.copy()
        sw, frac = 4, ladder['occlusion'][sev - 1]
        rng = np.random.default_rng(0)                    # fixed seed -> same strip pattern every item
        for k in range(max(1, w // sw)):
            if rng.random() < frac:
                out[:, k * sw:(k + 1) * sw] = 128         # gray = the train strip-mask fill value
        return out
    return img


class _RegimeTest(Dataset):
    """Test set re-read from disk and degraded at a fixed (kind, severity) cell."""

    def __init__(self, samples, cfg, charset, kind, sev, ladder):
        self.samples, self.charset, self.kind, self.sev, self.ladder = samples, charset, kind, sev, ladder
        d = cfg['data']
        self.single = d.get('type') == 'single'
        self.lr = (d['img_height'], d['img_width'])
        self.hr = (d.get('hr_height', d['img_height']), d.get('hr_width', d['img_width']))
        self.tf = get_val_transforms(self.lr[0], self.lr[1])

    def __len__(self):
        return len(self.samples)

    def _target(self, label):
        ids = [self.charset.char2idx[c] for c in label.upper() if c in self.charset.char2idx] or [1]
        return torch.tensor(ids, dtype=torch.long), label

    def __getitem__(self, idx):
        s = self.samples[idx]
        sd = _stable_seed(idx, self.kind, self.sev)
        random.seed(sd); np.random.seed(sd % (2 ** 32 - 1))   # per-item, both RNG streams (matches the source notebook)
        if self.single:
            img = _read_rgb(s['image_path'])
            hr_crop = crop_plate(img, s.get('corners'), self.hr[0], self.hr[1])
            hr_deg = degrade_crop(hr_crop, self.kind, self.sev, self.ladder)   # degrade the HR crop FIRST
            lr_img = degrade_image(hr_deg, self.lr[0], self.lr[1])             # then HR->LR (blur 5/1.5 + resize)
            lr = _normalize(image=lr_img)['image'].unsqueeze(0)
            label = ''.join(c for c in s['plate'].upper() if c in self.charset.char2idx)
        else:
            frames = []
            for p in s['lr_paths']:
                img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
                img = degrade_crop(img, self.kind, self.sev, self.ladder)
                frames.append(self.tf(image=img)['image'])
            lr = torch.stack(frames)
            label = s['label']
        tgt, label = self._target(label)
        return lr, lr, tgt, len(tgt), label


def _fold_ckpts(path):
    """Checkpoints under a run dir. Supports the repo trainer layout (fold_*_best.pth)
    and the notebook layout (run_f*/best.pth, run_split*/best.pth)."""
    p = Path(path)
    if not p.is_dir():
        return [p]
    cks = sorted(p.glob('fold_*_best.pth'))
    for pat in ('run_f*/best.pth', 'run_f*/*_best.pth', 'run_split*/best.pth', 'run_split*/*_best.pth'):
        cks += sorted(p.glob(pat))
    return cks or [p]


def _eval_arm(ckpts, cfg, samples, charset, device, mode, bs, cells, ladder):
    """Per-cell seq accuracy averaged over the arm's fold checkpoints."""
    per_cell = {f'{k}|{s}': [] for k, s in cells}
    for ck in ckpts:
        model = model_from_config(cfg).to(device)
        model.load_state_dict(load_checkpoint(ck, map_location=device)['model'], strict=False)
        for kind, sev in cells:
            ds = _RegimeTest(samples, cfg, charset, kind, sev, ladder)
            loader = DataLoader(ds, bs, shuffle=False, collate_fn=collate_fn,
                                num_workers=0, pin_memory=True, worker_init_fn=seed_worker)
            res, _ = run_test_modes(model, loader, device, modes=[mode], charset=charset)
            per_cell[f'{kind}|{sev}'].append(res[mode][2])
    return per_cell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--ckpt-on', required=True, help='edge-ON checkpoint (.pth) or dir of fold_*_best.pth / run_*/best.pth')
    ap.add_argument('--ckpt-off', required=True, help='matched edge-OFF checkpoint or dir')
    ap.add_argument('--data-root', default=None)
    ap.add_argument('--mode', default='nar')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.data_root:
        cfg['data']['data_root'] = args.data_root
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    charset = build_charset(cfg['data'].get('charset_extra', ''), max_len=cfg['model'].get('max_len', 7))
    cfg['model']['num_chars'] = charset.num_chars
    bs = cfg['data']['batch_size']
    ladder = cfg.get('regime', {}).get('ladder', DEFAULT_LADDER)   # per-dataset severity ladder
    cells = _cells(ladder)

    if cfg['data'].get('type') == 'single':
        from horse_rm.data.single_build import build_single_folds
        folds, _ = build_single_folds(cfg)
        samples = folds[0]['test']
    else:
        _, samples = parse_split(cfg['data']['data_root'])

    cfg_off = json.loads(json.dumps(cfg)); cfg_off['model']['use_edge'] = False
    on = _eval_arm(_fold_ckpts(args.ckpt_on), cfg, samples, charset, device, args.mode, bs, cells, ladder)
    off = _eval_arm(_fold_ckpts(args.ckpt_off), cfg_off, samples, charset, device, args.mode, bs, cells, ladder)

    acc, delta = {'edge_on': {}, 'edge_off': {}}, {}
    print(f"{'cell':16} {'on':8} {'off':8} delta")
    for k, s in cells:
        cell = f'{k}|{s}'
        on_v, off_v = on[cell], off[cell]
        acc['edge_on'][cell], acc['edge_off'][cell] = on_v, off_v
        n = min(len(on_v), len(off_v))
        deltas = [on_v[i] - off_v[i] for i in range(n)]
        d_mean = sum(deltas) / n if n else 0.0
        d_std = statistics.stdev(deltas) if n > 1 else 0.0  # sample std (matches the regime-sweep source / paper)
        delta[cell] = {'mean': d_mean, 'std': d_std, 'n': n,
                       'on_mean': sum(on_v) / len(on_v) if on_v else 0.0,
                       'off_mean': sum(off_v) / len(off_v) if off_v else 0.0}
        print(f'{cell:16} {delta[cell]["on_mean"]:7.2f} {delta[cell]["off_mean"]:7.2f} {d_mean:+.2f}')

    out = {'meta': {'config': args.config, 'mode': args.mode, 'ladder': ladder,
                    'n_ckpt_on': len(_fold_ckpts(args.ckpt_on)), 'n_ckpt_off': len(_fold_ckpts(args.ckpt_off))},
           'acc': acc, 'delta': delta}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1))
        print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
