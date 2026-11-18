"""Single-frame datasets (corner-cropped plate images) for RodoSol/LPLC/UFPR/LP2025.

Each item is emitted as the same 5-tuple as the multi-frame dataset but with a
frame dimension of 1 - ``(lr [1,3,H,W], hr [1,3,H,W], target, length, label)`` - so
the shared collate, training/eval engine, and ensembling work unchanged. The plate
is perspective-warped from the source image using its corner annotation; the LR
view is a blurred/down-sampled HR crop.

All single-frame datasets use the shared ``fold3`` degradation family
(db_lighting / blur_fn / challenge_mix), matching the source single-frame notebooks
(RodoSol, LPLC, LP-2025, UFPR-VeSV).
"""
import random

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from ..charset import CHARSET_36
from .augment import DEGRADE_LEVELS as DEGRADE_LEVELS_FOLD3
from .augment import _add_fog_overlay, _add_glare_spot
from .datasets import random_strip_mask

# LR-image augmentation, applied to the real crop and on top of each synthetic level.
# Matches the source notebooks' ``lr_aug`` (geometry + photometric + channel-shuffle + coarse dropout).
_lr_aug = A.Compose([
    A.Affine(scale=(0.95, 1.05), translate_percent=(0.05, 0.05),
             rotate=(-5, 5), fill=128, p=0.5),
    A.Perspective(scale=(0.02, 0.05), p=0.3),
    A.RandomBrightnessContrast(p=0.5),
    A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=0.3),
    A.Rotate(limit=10, p=0.3),
    A.ChannelShuffle(p=0.3),
    A.CoarseDropout(num_holes_range=(2, 5), hole_height_range=(7, 14),
                    hole_width_range=(11, 21), p=0.3),
])
_normalize = A.Compose([A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)), ToTensorV2()])


def crop_plate(img, corners, out_h, out_w):
    """Perspective-warp the plate region (4 corners) to a rectangle, or resize whole."""
    if corners is None or len(corners) != 4:
        return cv2.resize(img, (out_w, out_h))
    src = np.float32(corners)
    dst = np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (out_w, out_h))


def degrade_image(hr_image, lr_h, lr_w):
    """HR -> LR: Gaussian blur + down-sample."""
    blurred = cv2.GaussianBlur(hr_image, (5, 5), 1.5)
    return cv2.resize(blurred, (lr_w, lr_h))


def _read_rgb(path):
    img = cv2.imread(str(path))
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def process_one_frame(image_path, corners, hr_h, hr_w, lr_h, lr_w, augment=False):
    """Load -> perspective crop -> HR -> degrade -> LR; returns (lr_tensor, hr_tensor)."""
    img = _read_rgb(image_path)
    if img is None:
        lr_img = np.zeros((lr_h, lr_w, 3), dtype=np.uint8)
        hr_img = lr_img.copy()
    else:
        hr_crop = crop_plate(img, corners, hr_h, hr_w)
        lr_img = degrade_image(hr_crop, lr_h, lr_w)
        hr_img = cv2.resize(hr_crop, (lr_w, lr_h))
    if augment:
        lr_img = _lr_aug(image=lr_img)['image']
    return _normalize(image=lr_img)['image'], _normalize(image=hr_img)['image']


class LPCropDataset(Dataset):
    """Single-frame plate dataset. Samples are dicts with image_path/plate/corners."""

    def __init__(self, samples, img_size=(64, 256), hr_size=(64, 256),
                 charset=CHARSET_36, augment=False, use_occlusion=True,
                 occ_prob=0.2, occ_width=4):
        self.samples = samples
        self.lr_h, self.lr_w = img_size
        self.hr_h, self.hr_w = hr_size
        self.charset = charset
        self.augment = augment
        self.use_occlusion = use_occlusion
        self.occ_prob = occ_prob
        self.occ_width = occ_width

    def __len__(self):
        return len(self.samples)

    def _label(self, plate):
        return ''.join(c for c in plate.upper() if c in self.charset.char2idx)

    def __getitem__(self, idx):
        s = self.samples[idx]
        lr, hr = process_one_frame(s['image_path'], s.get('corners'),
                                   self.hr_h, self.hr_w, self.lr_h, self.lr_w, self.augment)
        if self.use_occlusion and self.augment:
            lr = random_strip_mask(lr, self.occ_prob, self.occ_width)
        label = self._label(s['plate'])
        target = self.charset.encode(label) or [1]
        return (lr.unsqueeze(0), hr.unsqueeze(0),
                torch.tensor(target, dtype=torch.long), len(target), label)


class SingleFrameSyntheticDataset(Dataset):
    """4x wrapper over LPCropDataset: 1 real + 3 synthetic-from-HR degradation levels.

    All single-frame datasets use the shared ``fold3`` family (db_lighting / blur_fn /
    challenge_mix) with fog p=0.3 on every level and glare on levels >=1, matching the
    source single-frame notebooks.
    """

    def __init__(self, base, use_synthetic=True):
        self.base = base
        self.use_synthetic = use_synthetic and base.augment
        self.n_real = len(base)
        self.levels = DEGRADE_LEVELS_FOLD3

    def __len__(self):
        return self.n_real * 4 if self.use_synthetic else self.n_real

    def _post_fog_glare(self, lr_img, level):
        if random.random() < 0.3:
            lr_img = _add_fog_overlay(lr_img, intensity=0.2 if level == 0 else (0.35 if level == 1 else 0.45))
        if level >= 1 and random.random() < (0.2 if level == 1 else 0.5):
            lr_img = _add_glare_spot(lr_img, max_radius=20 if level == 1 else 30)
        return lr_img

    def __getitem__(self, idx):
        b = self.base
        if idx < self.n_real or not self.use_synthetic:
            return b[idx % self.n_real]
        synth_idx = idx - self.n_real
        level = min(synth_idx // self.n_real, len(self.levels) - 1)
        s = b.samples[synth_idx % self.n_real]
        img = _read_rgb(s['image_path'])
        if img is None:
            return b[synth_idx % self.n_real]
        hr_crop = crop_plate(img, s.get('corners'), b.hr_h, b.hr_w)
        hr_img = cv2.resize(hr_crop, (b.lr_w, b.lr_h))
        lr_img = self.levels[level](image=hr_img)['image']
        lr_img = self._post_fog_glare(lr_img, level)
        lr_img = _lr_aug(image=lr_img)['image']
        lr_t = _normalize(image=lr_img)['image']
        hr_t = _normalize(image=hr_img)['image']
        if b.use_occlusion and b.augment:
            lr_t = random_strip_mask(lr_t, b.occ_prob, b.occ_width)
        label = b._label(s['plate'])
        target = b.charset.encode(label) or [1]
        return (lr_t.unsqueeze(0), hr_t.unsqueeze(0),
                torch.tensor(target, dtype=torch.long), len(target), label)
