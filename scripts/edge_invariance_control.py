#!/usr/bin/env python
"""Test-time edge-channel invariance / equivalence control.

Uses ONE edge-ON checkpoint (same weights, same decoder) and only changes the *content*
of the imagined edge channel at inference:

    real     imaginator(x)            the paper's edge-ON output (baseline)
    zero     all zeros                does the reader use the channel at all?
    mean     dataset-mean edge map    does a fixed valid edge help?
    shuffle  edge of a DIFFERENT image same distribution, wrong per-image content

If |acc(mode) - acc(real)| stays within a small margin, the recognizer does not read
per-image structure from the channel: it is input-invariant, i.e. a training-time
auxiliary regularizer rather than a per-image reconstruction signal (paper claim
"nearly input-invariant at test", "equivalence-test evidence").

Usage:
    python scripts/edge_invariance_control.py --config configs/lp2025.yaml \
        --ckpt checkpoints/lp2025/fold_0_best.pth --margin 0.5
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from horse_rm.charset import build_charset
from horse_rm.data.build import parse_split, build_test_loader
from horse_rm.data.single_build import build_single_folds, single_fold_loaders
from horse_rm.engine.evaluate import run_test_modes
from horse_rm.models.model import model_from_config
from horse_rm.utils.checkpoint import load_checkpoint
from horse_rm.utils.config import load_config

MODES = ['real', 'zero', 'mean', 'shuffle']


class EdgeOverride(nn.Module):
    """Wraps the imaginator; replaces its output with a controlled edge channel.

    ``real`` passes through (and, when ``collect`` is on, accumulates the dataset-mean
    edge for the ``mean`` arm). ``zero`` / ``mean`` / ``shuffle`` substitute the channel.
    """

    def __init__(self, base, mode='real', mean_edge=None, seed=0):
        super().__init__()
        self.base, self.mode, self.mean_edge = base, mode, mean_edge
        self.collect = False
        self.edge_sum, self.edge_n = None, 0
        self._gen = torch.Generator().manual_seed(seed)

    def forward(self, x):
        real = self.base(x)
        if self.collect:
            s = real.detach().float().sum(dim=0, keepdim=True).cpu()
            self.edge_sum = s if self.edge_sum is None else self.edge_sum + s
            self.edge_n += real.size(0)
        if self.mode == 'zero':
            return torch.zeros_like(real)
        if self.mode == 'mean':
            return self.mean_edge.to(real.device, real.dtype).expand_as(real)
        if self.mode == 'shuffle':
            perm = torch.randperm(real.size(0), generator=self._gen).to(real.device)
            return real[perm]
        return real                                      # 'real'

    def mean_map(self):
        return (self.edge_sum / max(1, self.edge_n))     # [1, 1, H, W]

    def get_gt_edge(self, hr):                           # unused at eval (hr=None)
        return self.base.get_gt_edge(hr)


def build_test_loader_any(cfg, charset):
    d = cfg['data']
    if d.get('type') == 'single':
        folds, _ = build_single_folds(cfg)
        _, _, te = single_fold_loaders(folds[0], cfg, charset)
        return te
    _, test_samples = parse_split(d['data_root'])
    return build_test_loader(test_samples, img_size=(d['img_height'], d['img_width']),
                             batch_size=d['batch_size'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--ckpt', required=True, help='an edge-ON checkpoint (.pth)')
    ap.add_argument('--data-root', default=None)
    ap.add_argument('--mode', default='nar', help='decode mode to score')
    ap.add_argument('--margin', type=float, default=0.5, help='equivalence margin (points)')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.data_root:
        cfg['data']['data_root'] = args.data_root
    assert cfg['model'].get('use_edge', True), 'control requires an edge-ON model/config'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    charset = build_charset(cfg['data'].get('charset_extra', ''), max_len=cfg['model'].get('max_len', 7))
    cfg['model']['num_chars'] = charset.num_chars

    model = model_from_config(cfg).to(device)
    model.load_state_dict(load_checkpoint(args.ckpt, map_location=device)['model'], strict=False)
    override = EdgeOverride(model.imaginator, mode='real', seed=args.seed).to(device)
    model.imaginator = override

    def score():
        res, _ = run_test_modes(model, build_test_loader_any(cfg, charset), device,
                                modes=[args.mode], charset=charset)
        return res[args.mode][2]

    # 'real' pass also collects the dataset-mean edge for the 'mean' arm.
    override.mode, override.collect = 'real', True
    acc = {'real': score()}
    override.collect, override.mean_edge = False, override.mean_map()

    for m in ['zero', 'mean', 'shuffle']:
        override.mode = m
        acc[m] = score()

    print(f"decode={args.mode}  margin=+/-{args.margin}\n{'edge channel':10} {'seq%':8} {'d vs real':10} equiv")
    for m in MODES:
        d = acc[m] - acc['real']
        eq = '' if m == 'real' else ('yes' if abs(d) <= args.margin else 'NO')
        print(f'{m:10} {acc[m]:7.2f}  {d:+8.2f}   {eq}')
    span = max(acc.values()) - min(acc.values())
    print(f'\nmax|delta| across swaps = {span:.2f} pts -> '
          f'{"input-invariant (equivalence holds)" if span <= args.margin else "input-sensitive"}')


if __name__ == '__main__':
    main()
