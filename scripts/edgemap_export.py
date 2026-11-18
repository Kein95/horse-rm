#!/usr/bin/env python
"""Export qualitative edge-map panels: input LR | Canny GT (from HR) | imagined edge.

Example:
    python scripts/edgemap_export.py --config configs/lrlpr.yaml \
        --ckpt checkpoints/lrlpr/fold_0_best.pth --num 8 --out assets/edgemaps.png
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from horse_rm.data.build import parse_split, build_test_loader
from horse_rm.models.model import model_from_config
from horse_rm.utils.checkpoint import load_checkpoint
from horse_rm.utils.config import load_config


def _denorm_bgr(img):
    """[3,H,W] normalized by 0.5/0.5 -> uint8 BGR for cv2."""
    x = (img.cpu().numpy().transpose(1, 2, 0) * 0.5 + 0.5) * 255.0
    return np.clip(x, 0, 255).astype('uint8')[:, :, ::-1]


def _edge_bgr(e):
    """[1,H,W] in [0,1] -> uint8 BGR."""
    g = (e.cpu().numpy()[0] * 255.0).clip(0, 255).astype('uint8')
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data-root', default=None)
    ap.add_argument('--num', type=int, default=8)
    ap.add_argument('--out', default='assets/edgemaps.png')
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.data_root:
        cfg['data']['data_root'] = args.data_root
    if not cfg['model']['use_edge']:
        print('use_edge is false in this config - no imagined edge to export.')
        return
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    d = cfg['data']
    img_size = (d['img_height'], d['img_width'])

    model = model_from_config(cfg).to(device)
    ck = load_checkpoint(args.ckpt, map_location=device)
    model.load_state_dict(ck['model'], strict=False)
    model.train(False)

    _, test_samples = parse_split(cfg['data']['data_root'])
    loader = build_test_loader(test_samples[:args.num], img_size=img_size, batch_size=args.num)

    rows = []
    with torch.no_grad():
        for lr, hr, _, _, labels in loader:
            lr, hr = lr.to(device), hr.to(device)
            _, pred_edge, gt_edge = model(lr, hr_images=hr, mode='nar', return_all=True)
            n_frames = lr.shape[1]
            for i in range(lr.shape[0]):
                f0 = i * n_frames  # first frame in the flattened [B*F] edge tensors
                inp = _denorm_bgr(lr[i, 0])
                ge = _edge_bgr(gt_edge[f0]) if gt_edge is not None else np.zeros_like(inp)
                pe = _edge_bgr(pred_edge[f0]) if pred_edge is not None else np.zeros_like(inp)
                rows.append(np.hstack([inp, ge, pe]))
            break

    panel = np.vstack(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), panel)
    print(f'Wrote {out}  (columns: input | Canny GT | imagined edge)')


if __name__ == '__main__':
    main()
