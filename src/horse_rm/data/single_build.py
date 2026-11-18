"""Single-frame data orchestration: per-dataset fold construction + loaders.

Datasets differ in two ways the rest of the pipeline cares about:
  - charset: 36 symbols (rodosol/lplc/ufpr) or 37 with a dash (lp2025);
  - test protocol: a shared test set ensembled across folds (rodosol/lp2025), or a
    per-fold test averaged across folds (lplc/ufpr).

``build_single_folds`` returns ``(folds, eval_kind)`` where each fold carries its own
``train``/``val``/``test`` sample lists and ``eval_kind`` is ``'ensemble'`` or
``'cv_mean'``.
"""
from pathlib import Path

from torch.utils.data import DataLoader

from ..utils.folds import make_rodosol_3fold, make_lp2025_5fold
from .build import _loader_kwargs
from .datasets import collate_fn, seed_worker
from .parsers import (parse_rodosol_split, parse_lp2025_split, parse_lplc_fold,
                      load_lplc_annotations, parse_vesv_split, load_vesv_annotations)
from .single_frame import LPCropDataset, SingleFrameSyntheticDataset

# How each single-frame dataset's folds are scored at eval time.
EVAL_KIND = {'rodosol': 'ensemble', 'lp2025': 'ensemble', 'lplc': 'cv_mean', 'ufpr': 'cv_mean'}


def build_single_folds(cfg):
    d = cfg['data']
    root = Path(d['data_root'])
    name = d['dataset']
    seed = cfg['seed']

    if name == 'rodosol':
        tr = parse_rodosol_split(root, 'training')
        va = parse_rodosol_split(root, 'validation')
        te = parse_rodosol_split(root, 'testing')
        folds = make_rodosol_3fold(tr, va, seed)
        for f in folds:
            f['test'] = te
        return folds, 'ensemble'

    if name == 'lp2025':
        tr = parse_lp2025_split(root, 'train')
        va = parse_lp2025_split(root, 'val')
        te = parse_lp2025_split(root, 'test')
        folds = make_lp2025_5fold(tr, va, seed)
        for f in folds:
            f['test'] = te
        return folds, 'ensemble'

    if name == 'lplc':
        scenario = d.get('scenario', 'default')
        min_readable = d.get('min_readable', 1)
        ann = load_lplc_annotations(root / 'annotations_formatted.json')
        images = root / 'images'
        fold_dir = root / 'folds' / scenario
        folds = []
        for k in range(d.get('n_folds', 5)):
            for it in d.get('iters', [1, 2]):
                fp = fold_dir / f'fold_{k}_{it}.json'
                if not fp.exists():
                    continue
                folds.append({
                    'fold': f'{k}_{it}',
                    'train': parse_lplc_fold(fp, ann, images, 'train', min_readable),
                    'val': parse_lplc_fold(fp, ann, images, 'val', min_readable),
                    'test': parse_lplc_fold(fp, ann, images, 'test', min_readable),
                })
        return folds, 'cv_mean'

    if name == 'ufpr':
        ann = load_vesv_annotations(root / 'annotations.json')
        images = root / 'images'
        folds = []
        for n in range(d.get('n_splits', 10)):
            sp = root / 'splits' / str(n)
            if not (sp / 'train.txt').exists():
                continue
            folds.append({
                'fold': str(n),
                'train': parse_vesv_split(sp / 'train.txt', ann, images),
                'val': parse_vesv_split(sp / 'val.txt', ann, images),
                'test': parse_vesv_split(sp / 'test.txt', ann, images),
            })
        return folds, 'cv_mean'

    raise ValueError(f'unknown single-frame dataset: {name}')


def single_fold_loaders(fold_rec, cfg, charset):
    d = cfg['data']
    img = (d['img_height'], d['img_width'])
    hr = (d.get('hr_height', d['img_height']), d.get('hr_width', d['img_width']))
    use_occ = d.get('use_occlusion', True)
    nw, bs = d['num_workers'], d['batch_size']

    def _ds(samples, augment):
        return LPCropDataset(samples, img_size=img, hr_size=hr, charset=charset,
                             augment=augment, use_occlusion=use_occ)

    tr_ds = SingleFrameSyntheticDataset(_ds(fold_rec['train'], True),
                                        use_synthetic=d['use_synthetic'])
    # No explicit generator= here (the multi-frame loader has one): the single-frame source
    # notebooks shuffle from the global RNG, and train.py calls set_seed(cfg['seed']+i) right
    # before this, so the shuffle is already deterministic. Adding a generator would change
    # the permutation and drift from the byte-faithful port -- leave it out on purpose.
    tr = DataLoader(tr_ds, bs, shuffle=True, collate_fn=collate_fn, pin_memory=True,
                    drop_last=True, worker_init_fn=seed_worker, **_loader_kwargs(nw))
    va = DataLoader(_ds(fold_rec['val'], False), bs, shuffle=False, collate_fn=collate_fn,
                    pin_memory=True, worker_init_fn=seed_worker, **_loader_kwargs(nw))
    te = DataLoader(_ds(fold_rec['test'], False), bs, shuffle=False, collate_fn=collate_fn,
                    num_workers=0, pin_memory=True, worker_init_fn=seed_worker)
    return tr, va, te
