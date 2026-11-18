"""Datasets and the dataset parser for the multi-frame track.

``MultiFrameDataset`` returns a stack of frames per plate track; the parser walks
a dataset root, reads the per-track ``annotations.json`` plus ``lr-*`` / ``hr-*``
frames, and records group metadata (scenario, layout) for stratified splitting.
"""
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..constants import (CHAR2IDX, NUM_FRAMES, USE_OCCLUSION_MASK,
                         OCCLUSION_MASK_PROB, OCCLUSION_STRIP_WIDTH)
from .transforms import get_train_transforms, get_val_transforms, get_hr_transforms

def parse_tracks(root: Path, is_test: bool = False):
    """Walk a dataset split and return one dict per plate track.

    Each track dict carries: ``lr_paths`` / ``hr_paths`` (<= NUM_FRAMES, HR falls
    back to LR when missing), ``label``, ``track_id`` (unique relative key), and
    ``scenario`` / ``layout`` group metadata used for stratified splitting.
    """
    samples = []
    hr_fallback_count = parse_drop_count = 0   # per-call counters so the warnings are per-split
    for ann in sorted(Path(root).rglob('annotations.json')):
        try:
            with open(ann) as f:
                data = json.load(f)
            if isinstance(data, list):
                data = data[0]
            raw_label = (data.get('plate_text', '') or '').upper()
            label = ''.join(c for c in raw_label if c in CHAR2IDX)
            if not label:
                continue
            layout = data.get('plate_layout', 'Unknown')
            track_dir = ann.parent
            lr = sorted(track_dir.glob('lr-*.png')) + sorted(track_dir.glob('lr-*.jpg'))
            hr = sorted(track_dir.glob('hr-*.png')) + sorted(track_dir.glob('hr-*.jpg'))
            if len(lr) < NUM_FRAMES:
                continue
            rel_parts = track_dir.relative_to(root).parts
            scenario = rel_parts[0] if (not is_test and len(rel_parts) >= 3) else 'test'
            hr_fallback = len(hr) < NUM_FRAMES
            if hr_fallback:
                hr_fallback_count += 1
            samples.append({
                'lr_paths': lr[:NUM_FRAMES],
                'hr_paths': hr[:NUM_FRAMES] if not hr_fallback else lr[:NUM_FRAMES],
                'label': label,
                'track_id': '/'.join(rel_parts),
                'scenario': scenario,
                'layout': layout,
                'hr_fallback': hr_fallback,
            })
        except Exception:
            # A corrupt annotations.json / missing field / IO error drops one track. The
            # behavior (skip and continue) matches the source notebook; the counter makes the
            # drop visible so a partial parse can't masquerade as a clean run.
            parse_drop_count += 1
            continue
    if hr_fallback_count > 0:
        print(f'  WARNING: {hr_fallback_count} tracks fell back to LR as HR '
              f'(edge GT will be from LR - degraded supervision)')
    if parse_drop_count > 0:
        print(f'  WARNING: {parse_drop_count} track(s) failed to parse and were skipped '
              f'(corrupt annotations.json / missing field / IO error) - effective N is reduced')
    return samples


def random_strip_mask(image_tensor, mask_prob=0.2, strip_width=4):
    """Randomly zero vertical or horizontal strips of an RGB frame [3, H, W]."""
    _, H, W = image_tensor.shape
    masked = image_tensor.clone()
    if random.random() < 0.5:  # vertical strips
        n_strips = W // strip_width
        for i in range(n_strips):
            if random.random() < mask_prob:
                x0 = i * strip_width
                masked[:, :, x0:x0 + strip_width] = 0.0
    else:  # horizontal strips
        n_strips = H // strip_width
        for i in range(n_strips):
            if random.random() < mask_prob:
                y0 = i * strip_width
                masked[:, y0:y0 + strip_width, :] = 0.0
    return masked


class MultiFrameDataset(Dataset):
    """Returns (lr_stack [F,3,H,W], hr_stack [F,3,H,W], target, length, label)."""

    def __init__(self, samples=None, root=None, mode='train', img_size=(32, 128), is_test=False):
        self.mode = mode
        self.img_h, self.img_w = img_size
        if mode == 'train':
            self.transform = get_train_transforms(self.img_h, self.img_w)
        else:
            self.transform = get_val_transforms(self.img_h, self.img_w)
        self.hr_transform = get_hr_transforms(self.img_h, self.img_w)

        base_samples = samples if samples is not None else parse_tracks(Path(root), is_test=is_test)
        self.samples = list(base_samples)
        suffix = '(x4 after synthetic wrapper)' if mode == 'train' else '(no synthetic)'
        print(f'[{mode}] {len(self.samples)} samples {suffix}')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        lr_imgs, hr_imgs = [], []
        for i, lr_path in enumerate(item['lr_paths']):
            raw = cv2.imread(str(lr_path))
            if raw is None:
                raise RuntimeError(f'Failed to read LR image: {lr_path}')
            img = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            img = self.transform(image=img)['image']
            lr_imgs.append(img)
            hr_path = item['hr_paths'][i] if i < len(item['hr_paths']) else lr_path
            raw_hr = cv2.imread(str(hr_path))
            if raw_hr is None:
                raise RuntimeError(f'Failed to read HR image: {hr_path}')
            hr_img = cv2.cvtColor(raw_hr, cv2.COLOR_BGR2RGB)
            hr_img = self.hr_transform(image=hr_img)['image']
            hr_imgs.append(hr_img)
        target = [CHAR2IDX.get(c, 0) for c in item['label'] if c in CHAR2IDX]
        if not target:
            target = [1]  # avoid blank (idx 0) in the target

        lr_stack = torch.stack(lr_imgs)
        if USE_OCCLUSION_MASK and self.mode == 'train':
            lr_stack = torch.stack([
                random_strip_mask(lr_stack[fi], OCCLUSION_MASK_PROB, OCCLUSION_STRIP_WIDTH)
                for fi in range(lr_stack.size(0))
            ])
        return (lr_stack, torch.stack(hr_imgs),
                torch.tensor(target, dtype=torch.long),
                len(target), item['label'])


def collate_fn(batch):
    lr_imgs, hr_imgs, tgts, tgt_lens, labels = zip(*batch)
    return (torch.stack(lr_imgs), torch.stack(hr_imgs),
            torch.cat(tgts), torch.tensor(tgt_lens, dtype=torch.long), labels)


def seed_worker(worker_id):
    """Reproducible per-worker seeding for albumentations / numpy / random."""
    worker_seed = (torch.initial_seed() + worker_id) % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
