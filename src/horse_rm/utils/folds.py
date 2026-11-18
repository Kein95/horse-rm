"""Cross-validation fold construction.

Two schemes:
- ``make_kfold_splits``: generic stratified k-fold on track-level groups.
- ``make_scenario_b_val_kfold_splits``: scenario-balanced protocol where one
  scenario is always in train and the other forms a layout-quota'd CV pool, so
  each validation fold matches the test distribution.
"""
import random
from collections import defaultdict

import numpy as np

from ..constants import (NUM_FOLDS, SCENARIO_B_POOL, VAL_PER_FOLD,
                         VAL_BRA_QUOTA, VAL_MER_QUOTA)


def make_kfold_splits(train_samples, n_folds=NUM_FOLDS, seed=42):
    """Stratified k-fold by (scenario, layout); every track is validated once."""
    groups = defaultdict(list)
    for i, s in enumerate(train_samples):
        groups[(s['scenario'], s['layout'])].append(i)
    min_group_size = min((len(v) for v in groups.values()), default=0)
    if min_group_size < n_folds:
        print(f'WARNING: smallest group has {min_group_size} tracks (<{n_folds} folds) '
              f'-- stratification degraded')
    rng = random.Random(seed)
    chunks = [[] for _ in range(n_folds)]
    for g, idxs in sorted(groups.items()):
        idxs_sorted = sorted(idxs)
        rng.shuffle(idxs_sorted)
        for j, idx in enumerate(idxs_sorted):
            chunks[j % n_folds].append(idx)
    all_idx = set(range(len(train_samples)))
    folds = []
    for i in range(n_folds):
        val = sorted(chunks[i])
        tr = sorted(all_idx - set(val))
        folds.append((tr, val))
    return folds


def make_scenario_b_val_kfold_splits(train_samples, n_folds=NUM_FOLDS, seed=42,
                                     pool_size=SCENARIO_B_POOL,
                                     val_size=VAL_PER_FOLD,
                                     val_bra_quota=VAL_BRA_QUOTA,
                                     val_mer_quota=VAL_MER_QUOTA):
    """Scenario-B CV pool with fixed per-fold layout quotas.

    Scenario-A is always in train; Scenario-B forms the CV pool. Each fold's
    validation set draws ``val_bra_quota`` Brazilian + ``val_mer_quota`` Mercosur
    tracks so it matches the (Scenario-B) test distribution.
    """
    assert val_size == val_bra_quota + val_mer_quota, f'{val_size} != {val_bra_quota}+{val_mer_quota}'
    assert pool_size == n_folds * val_size, f'{pool_size} != {n_folds}*{val_size}'

    pool_bra_total = n_folds * val_bra_quota
    pool_mer_total = n_folds * val_mer_quota
    rng = random.Random(seed)
    scen_a_idx = []
    scen_b_by_layout = {'Brazilian': [], 'Mercosur': []}
    other_b = []
    for i, sample in enumerate(train_samples):
        scen = str(sample.get('scenario', ''))
        layout = str(sample.get('layout', 'Unknown'))
        if scen == 'Scenario-B':
            if layout in scen_b_by_layout:
                scen_b_by_layout[layout].append(i)
            else:
                other_b.append(i)
        else:
            scen_a_idx.append(i)
    for layout in scen_b_by_layout:
        rng.shuffle(scen_b_by_layout[layout])
    assert len(scen_b_by_layout['Brazilian']) >= pool_bra_total, \
        f'Need {pool_bra_total} Sec-B Brazilian, got {len(scen_b_by_layout["Brazilian"])}'
    assert len(scen_b_by_layout['Mercosur']) >= pool_mer_total, \
        f'Need {pool_mer_total} Sec-B Mercosur, got {len(scen_b_by_layout["Mercosur"])}'
    pool_bra = scen_b_by_layout['Brazilian'][:pool_bra_total]
    pool_mer = scen_b_by_layout['Mercosur'][:pool_mer_total]
    rest_b = (scen_b_by_layout['Brazilian'][pool_bra_total:]
              + scen_b_by_layout['Mercosur'][pool_mer_total:]
              + other_b)
    bra_chunks = [pool_bra[i * val_bra_quota:(i + 1) * val_bra_quota] for i in range(n_folds)]
    mer_chunks = [pool_mer[i * val_mer_quota:(i + 1) * val_mer_quota] for i in range(n_folds)]
    val_folds = [sorted(bra_chunks[i] + mer_chunks[i]) for i in range(n_folds)]
    selected_b_pool = sorted(pool_bra + pool_mer)
    remaining_b = sorted(rest_b)

    for i, vf in enumerate(val_folds):
        assert len(vf) == val_size, f'Fold {i} val size {len(vf)} != {val_size}'
    for i in range(n_folds):
        for j in range(i + 1, n_folds):
            assert set(val_folds[i]).isdisjoint(set(val_folds[j])), f'Folds {i},{j} overlap'

    train_common = set(scen_a_idx) | set(remaining_b)
    folds_out = []
    for vf in val_folds:
        tr_fold = sorted(train_common | (set(selected_b_pool) - set(vf)))
        folds_out.append((tr_fold, vf))
    return {
        'scenario_a_idx': sorted(scen_a_idx),
        'scenario_b_pool_idx': selected_b_pool,
        'scenario_b_rest_idx': remaining_b,
        'fold_layout_quota': {'val_brazilian': val_bra_quota, 'val_mercosur': val_mer_quota},
        'folds': folds_out,
    }


def make_rodosol_3fold(train_samples, val_samples, seed=42):
    """3-fold where fold 0 = the official train/val split.

    Pool = official train + official val. Fold 0 keeps them as-is. Folds 1-2 split
    the official train in half with a seeded partition; each half rotates as
    val with the other half + official val as train. Every official-train sample is
    validated exactly once across folds 1-2. The group key below falls back to a
    single bucket because the RodoSol parser does not populate type/layout, so the
    split is seeded, not attribute-stratified.
    """
    groups = defaultdict(list)
    for i, s in enumerate(train_samples):
        groups[(s.get('type', 'unknown'), s.get('layout', 'unknown'))].append(i)
    rng = random.Random(seed)
    t1, t2 = [], []
    for _key, idxs in sorted(groups.items()):
        idxs = sorted(idxs)
        rng.shuffle(idxs)
        half = len(idxs) // 2
        t1.extend(idxs[:half])
        t2.extend(idxs[half:])
    t1, t2 = sorted(t1), sorted(t2)
    return [
        {'fold': 0, 'train': list(train_samples), 'val': list(val_samples)},
        {'fold': 1, 'train': list(val_samples) + [train_samples[i] for i in t2],
         'val': [train_samples[i] for i in t1]},
        {'fold': 2, 'train': list(val_samples) + [train_samples[i] for i in t1],
         'val': [train_samples[i] for i in t2]},
    ]


def make_lp2025_5fold(train_samples, val_samples, seed=42):
    """5-fold train-rotation: fold 0 = official train/val; folds 1-4 use a 4-way
    seeded partition of the official train as val (one part each), with train = the
    other three parts + the official val. Test is the official test (shared)."""
    n = len(train_samples)
    rng = np.random.RandomState(seed)
    parts = [p.tolist() for p in np.array_split(rng.permutation(n), 4)]
    folds = [{'fold': 0, 'train': list(train_samples), 'val': list(val_samples)}]
    for k in range(4):
        held = set(parts[k])
        folds.append({
            'fold': k + 1,
            'train': [train_samples[i] for i in range(n) if i not in held] + list(val_samples),
            'val': [train_samples[i] for i in parts[k]],
        })
    return folds
