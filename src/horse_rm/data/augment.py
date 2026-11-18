"""Degradation-aware synthetic augmentation (the dominant accuracy contributor).

Wraps a base multi-frame dataset to produce 4x samples: 1 real + 3 targeted
synthetic levels (``db_lighting`` / ``blur_fn`` / ``challenge_mix``). Edge-safe:
the ground-truth edge always comes from the clean HR frame; only the RGB stream
is degraded. Each frame in a track is degraded independently.
"""
import random

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..constants import (CHAR2IDX, USE_OCCLUSION_MASK,
                         OCCLUSION_MASK_PROB, OCCLUSION_STRIP_WIDTH)
from .datasets import random_strip_mask


def _clip_uint8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def _apply_gamma_uint8(image, gamma):
    x = image.astype(np.float32) / 255.0
    return _clip_uint8(np.power(np.clip(x, 0, 1), gamma) * 255.0)


def _linear_uint8(image, alpha=1.0, beta=0.0):
    return _clip_uint8(image.astype(np.float32) * alpha + beta)


def _add_sensor_noise(image, sigma=10.0):
    noise = np.random.normal(0.0, sigma, image.shape).astype(np.float32)
    return _clip_uint8(image.astype(np.float32) + noise)


def _add_fog_overlay(image, intensity=0.3):
    fog = np.ones_like(image, dtype=np.float32) * 255
    alpha = random.uniform(0.05, intensity)
    blended = cv2.addWeighted(image.astype(np.float32), 1 - alpha, fog, alpha, 0)
    return _clip_uint8(blended)


def _add_glare_spot(image, max_radius=30):
    h, w = image.shape[:2]
    cx = random.randint(w // 4, 3 * w // 4)
    cy = random.randint(h // 4, 3 * h // 4)
    rx = random.randint(10, max_radius)
    ry = random.randint(5, max(max_radius // 2, 6))
    overlay = image.copy().astype(np.float32)
    yy, xx = np.ogrid[:h, :w]
    mask = ((xx - cx) ** 2 / max(rx ** 2, 1) + (yy - cy) ** 2 / max(ry ** 2, 1)) <= 1.0
    overlay[mask] = overlay[mask] * 0.3 + 255 * 0.7
    return _clip_uint8(overlay)


def _add_illumination_gradient(image, min_gain=0.28, max_gain=1.18):
    h, w = image.shape[:2]
    if random.random() < 0.5:
        g0 = random.uniform(min_gain, 0.75)
        g1 = random.uniform(0.80, max_gain)
        grad = np.linspace(g0, g1, w, dtype=np.float32)[None, :, None]
    else:
        g0 = random.uniform(min_gain, 0.75)
        g1 = random.uniform(0.80, max_gain)
        grad = np.linspace(g0, g1, h, dtype=np.float32)[:, None, None]
    if random.random() < 0.5:
        grad = np.flip(grad, axis=random.choice([0, 1]))
    return _clip_uint8(image.astype(np.float32) * grad)


def _add_vignette(image, strength=None):
    h, w = image.shape[:2]
    strength = random.uniform(0.40, 0.82) if strength is None else strength
    sigma_x = max(w / random.uniform(1.5, 2.8), 1.0)
    sigma_y = max(h / random.uniform(1.5, 2.8), 1.0)
    kx = cv2.getGaussianKernel(w, sigma_x)
    ky = cv2.getGaussianKernel(h, sigma_y)
    mask = ky @ kx.T
    mask = mask / (mask.max() + 1e-6)
    gain = (1.0 - strength) + strength * mask
    return _clip_uint8(image.astype(np.float32) * gain[:, :, None])


_db_post = A.Compose([
    A.OneOf([
        A.GaussNoise(std_range=(0.04, 0.12), p=1.0),
        A.MultiplicativeNoise(multiplier=(0.60, 1.40), p=1.0),
        A.ISONoise(color_shift=(0.06, 0.20), intensity=(0.30, 0.65), p=1.0),
    ], p=0.85),
    A.ImageCompression(quality_range=(5, 25), p=0.90),
    A.ToGray(p=0.15),
    A.HueSaturationValue(hue_shift_limit=25, sat_shift_limit=45, val_shift_limit=45, p=0.70),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.3, p=0.60),
])


def _degrade_db(image):
    img = image.copy()
    if random.random() < 0.75:
        img = _apply_gamma_uint8(img, random.uniform(1.60, 3.50))
        img = _linear_uint8(img, alpha=random.uniform(0.45, 0.85), beta=random.uniform(-55, -12))
    else:
        img = _apply_gamma_uint8(img, random.uniform(0.25, 0.70))
        img = _linear_uint8(img, alpha=random.uniform(1.10, 1.50), beta=random.uniform(10, 50))
        if random.random() < 0.70:
            img = _add_glare_spot(img, max_radius=35)
    if random.random() < 0.85:
        img = _add_illumination_gradient(img, min_gain=0.20, max_gain=1.25)
    if random.random() < 0.65:
        img = _add_vignette(img, strength=random.uniform(0.50, 0.90))
    if random.random() < 0.80:
        img = _add_sensor_noise(img, sigma=random.uniform(8, 28))
    if random.random() < 0.40:
        img = _add_fog_overlay(img, intensity=random.uniform(0.20, 0.40))
    return _db_post(image=img)['image']


_blur_aug = A.Compose([
    A.OneOf([
        A.GaussianBlur(blur_limit=(7, 13), p=1.0),
        A.MotionBlur(blur_limit=(9, 17), p=1.0),
        A.Defocus(radius=(4, 8), alias_blur=(0.20, 0.50), p=1.0),
    ], p=0.98),
    A.Downscale(scale_range=(0.15, 0.35), p=0.85),
    A.ImageCompression(quality_range=(5, 25), p=0.85),
    A.OneOf([
        A.GaussNoise(std_range=(0.02, 0.08), p=1.0),
        A.MultiplicativeNoise(multiplier=(0.75, 1.25), p=1.0),
    ], p=0.75),
    A.RandomBrightnessContrast(brightness_limit=0.35, contrast_limit=0.35, p=0.75),
    A.HueSaturationValue(hue_shift_limit=18, sat_shift_limit=32, val_shift_limit=32, p=0.60),
])


def _degrade_blur(image):
    img = _blur_aug(image=image)['image']
    if random.random() < 0.40:
        img = _add_illumination_gradient(img, min_gain=0.35, max_gain=1.20)
    return img


_mix_aug = A.Compose([
    A.Perspective(scale=(0.04, 0.12), p=0.80),
    A.Affine(scale=(0.85, 1.10), translate_percent=(-0.06, 0.06), rotate=(-18, 18), shear=(-10, 10), fill=128, p=0.85),
    A.OneOf([
        A.GaussianBlur(blur_limit=(3, 9), p=1.0),
        A.MotionBlur(blur_limit=(5, 11), p=1.0),
    ], p=0.75),
    A.Downscale(scale_range=(0.25, 0.60), p=0.65),
    A.ImageCompression(quality_range=(8, 35), p=0.80),
    A.RandomBrightnessContrast(brightness_limit=0.42, contrast_limit=0.42, p=0.85),
    A.HueSaturationValue(hue_shift_limit=25, sat_shift_limit=50, val_shift_limit=50, p=0.70),
    A.CoarseDropout(num_holes_range=(2, 6), hole_height_range=(4, 10), hole_width_range=(6, 20), p=0.45),
])


def _degrade_mix(image):
    img = _mix_aug(image=image)['image']
    if random.random() < 0.50:
        img = _add_fog_overlay(img, intensity=random.uniform(0.20, 0.40))
    if random.random() < 0.35:
        img = _add_glare_spot(img, max_radius=30)
    return img


class _CV2Degradation:
    def __init__(self, name, fn):
        self.name = name
        self.fn = fn

    def __call__(self, image, **kwargs):
        return {'image': self.fn(image)}


DEGRADE_LEVELS = [
    _CV2Degradation('db_lighting', _degrade_db),
    _CV2Degradation('blur_fn', _degrade_blur),
    _CV2Degradation('challenge_mix', _degrade_mix),
]
DEGRADE_NAMES = ['db_lighting', 'blur_fn', 'challenge_mix']


class MultiLevelSyntheticDataset(Dataset):
    """Wraps a multi-frame dataset to yield 4x: 1 real + 3 synthetic-from-HR levels."""

    def __init__(self, base_dataset, use_synthetic=True):
        self.base = base_dataset
        self.use_synthetic = use_synthetic and base_dataset.mode == 'train'
        self.n_real = len(base_dataset)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.n_real * 4 if self.use_synthetic else self.n_real

    def __getitem__(self, idx):
        if idx < self.n_real or not self.use_synthetic:
            return self.base[idx % self.n_real]
        synth_idx = idx - self.n_real
        level = min(synth_idx // self.n_real, len(DEGRADE_LEVELS) - 1)
        real_idx = synth_idx % self.n_real
        item = self.base.samples[real_idx]
        lr_imgs, hr_imgs = [], []
        for i, lr_path in enumerate(item['lr_paths']):
            hr_path = item['hr_paths'][i] if i < len(item['hr_paths']) else lr_path
            raw_hr = cv2.imread(str(hr_path))
            if raw_hr is None:
                raise RuntimeError(f'Failed to read HR image: {hr_path}')
            hr_img = cv2.cvtColor(raw_hr, cv2.COLOR_BGR2RGB)
            lr_img = DEGRADE_LEVELS[level](image=hr_img)['image']
            if random.random() < 0.3:
                lr_img = _add_fog_overlay(lr_img, intensity=0.2 if level == 0 else (0.35 if level == 1 else 0.45))
            if level >= 1 and random.random() < (0.2 if level == 1 else 0.5):
                lr_img = _add_glare_spot(lr_img, max_radius=20 if level == 1 else 30)
            lr_img = self.base.transform(image=lr_img)['image']
            lr_imgs.append(lr_img)
            hr_img = self.base.hr_transform(image=hr_img)['image']
            hr_imgs.append(hr_img)
        target = [CHAR2IDX.get(c, 0) for c in item['label'] if c in CHAR2IDX]
        if not target:
            target = [1]  # avoid blank (idx 0) in the target
        lr_stack = torch.stack(lr_imgs)
        if USE_OCCLUSION_MASK:
            lr_stack = torch.stack([
                random_strip_mask(lr_stack[fi], OCCLUSION_MASK_PROB, OCCLUSION_STRIP_WIDTH)
                for fi in range(lr_stack.size(0))
            ])
        return (lr_stack, torch.stack(hr_imgs),
                torch.tensor(target, dtype=torch.long),
                len(target), item['label'])
