"""Data-loading orchestration: parse a dataset, build/cache folds, make loaders."""
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..constants import (IMG_HEIGHT, IMG_WIDTH, BATCH_SIZE, USE_SYNTHETIC,
                         SEED, NUM_FOLDS)
from ..utils.folds import make_scenario_b_val_kfold_splits
from .datasets import parse_tracks, MultiFrameDataset, collate_fn, seed_worker
from .augment import MultiLevelSyntheticDataset


def parse_split(data_root):
    """Parse train + test tracks from ``data_root/{train,test}``."""
    data_root = Path(data_root)
    train = parse_tracks(data_root / 'train', is_test=False)
    test = parse_tracks(data_root / 'test', is_test=True)
    return train, test


def build_or_load_folds(train_samples, cache_path, seed=SEED, n_folds=NUM_FOLDS):
    """Return ``[(train_idx, val_idx), ...]``, loading a cached split if present."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        with open(cache_path, 'r', encoding='utf-8') as f:
            saved = json.load(f)
        return [(saved[f'fold_{i}']['train'], saved[f'fold_{i}']['val']) for i in range(n_folds)]
    pack = make_scenario_b_val_kfold_splits(train_samples, n_folds=n_folds, seed=seed)
    folds = pack['folds']
    saved = {
        'seed': seed, 'n_tracks': len(train_samples), 'n_folds': n_folds,
        'scenario_a_idx': pack['scenario_a_idx'],
        'scenario_b_pool_idx': pack['scenario_b_pool_idx'],
        'scenario_b_rest_idx': pack['scenario_b_rest_idx'],
    }
    for i, (tr, va) in enumerate(folds):
        saved[f'fold_{i}'] = {'train': tr, 'val': va}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, 'w', encoding='utf-8') as f:
        json.dump(saved, f)
    return folds


def _loader_kwargs(num_workers):
    """DataLoader kwargs that stay valid when num_workers == 0."""
    if num_workers > 0:
        return dict(num_workers=num_workers, persistent_workers=True, prefetch_factor=2)
    return dict(num_workers=0)


def build_fold_loaders(fold_idx, train_samples, folds, img_size=(IMG_HEIGHT, IMG_WIDTH),
                       batch_size=BATCH_SIZE, use_synthetic=USE_SYNTHETIC, seed=SEED,
                       num_workers=4):
    tr_idx, va_idx = folds[fold_idx]
    tr_samples = [train_samples[i] for i in tr_idx]
    va_samples = [train_samples[i] for i in va_idx]
    tr_base = MultiFrameDataset(samples=tr_samples, mode='train', img_size=img_size)
    va_base = MultiFrameDataset(samples=va_samples, mode='val', img_size=img_size)
    tr_ds = MultiLevelSyntheticDataset(tr_base, use_synthetic=use_synthetic)
    g = torch.Generator()
    g.manual_seed(seed + fold_idx)
    tr_loader = DataLoader(tr_ds, batch_size, shuffle=True, collate_fn=collate_fn,
                           pin_memory=True, drop_last=True, worker_init_fn=seed_worker,
                           generator=g, **_loader_kwargs(num_workers))
    va_loader = DataLoader(va_base, batch_size, shuffle=False, collate_fn=collate_fn,
                           pin_memory=True, worker_init_fn=seed_worker,
                           **_loader_kwargs(num_workers))
    return tr_loader, va_loader


def build_test_loader(test_samples, img_size=(IMG_HEIGHT, IMG_WIDTH), batch_size=BATCH_SIZE):
    """Test loader with num_workers=0 (post-training DataLoader worker stability)."""
    test_base = MultiFrameDataset(samples=test_samples, mode='val', img_size=img_size, is_test=True)
    return DataLoader(test_base, batch_size, shuffle=False, collate_fn=collate_fn,
                      num_workers=0, pin_memory=True, worker_init_fn=seed_worker)
