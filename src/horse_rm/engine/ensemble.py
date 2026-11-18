"""Cross-fold ensembling: soft-vote, hard-vote, layout-constrained vote, and
confidence-gap / temperature-sweep diagnostics.

Operates on per-fold test logits ([N, L, V] arrays). ``load_fold_logits`` reads the
``fold_*/test_logits_{mode}.npy`` files written during evaluation; the voting
functions take the arrays directly so they are independent of file layout. An
optional ``charset`` selects the vocabulary (defaults to the 36-symbol set).
"""
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from ..constants import (PARSEQ_DECODE_MODES, ENSEMBLE_TEMP, MAX_PLATE_LEN,
                         USE_LAYOUT_CONSTRAINT, NUM_FOLDS)
from ..models.decoder_parseq import PARSEQ_EOS_ID
from .losses import decode_parseq_ids, build_layout_masks, decode_parseq_layout


def _softmax(x, temp=1.0):
    z = x / temp
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def load_fold_logits(ckpt_dir, mode, n_folds=NUM_FOLDS):
    ckpt_dir = Path(ckpt_dir)
    arrs = []
    for f in range(n_folds):
        p = ckpt_dir / f'fold_{f}' / f'test_logits_{mode}.npy'
        if p.exists():
            arrs.append(np.load(p))
    return arrs


def soft_vote(fold_logits, gts, temp=ENSEMBLE_TEMP, charset=None):
    """Mean of per-fold softmax probabilities, then argmax decode."""
    stacked = np.stack(fold_logits, axis=0)
    mean_probs = _softmax(stacked, temp).mean(axis=0)
    N = mean_probs.shape[0]
    ids = mean_probs.argmax(axis=-1)
    correct = sum(decode_parseq_ids(ids[i].tolist(), charset=charset) == gts[i] for i in range(N))
    return 100.0 * correct / max(1, N), mean_probs


def hard_vote(fold_logits, gts, mean_probs=None, charset=None):
    """Per-position majority vote over per-fold argmax (ties broken by mean prob)."""
    stacked = np.stack(fold_logits, axis=0)
    if mean_probs is None:
        mean_probs = _softmax(stacked, 1.0).mean(axis=0)
    N, L, _ = mean_probs.shape
    fold_ids = stacked.argmax(axis=-1)
    hard = 0
    for i in range(N):
        voted = []
        for pos in range(L):
            cnt = Counter(fold_ids[:, i, pos].tolist())
            top = cnt.most_common(2)
            voted.append(top[0][0] if (len(top) == 1 or top[0][1] > top[1][1])
                         else int(mean_probs[i, pos].argmax()))
        if decode_parseq_ids(voted, charset=charset) == gts[i]:
            hard += 1
    return 100.0 * hard / max(1, N)


def layout_vote(mean_probs, gts, layout_masks=None, charset=None):
    if layout_masks is None:
        layout_masks = build_layout_masks(device='cpu', charset=charset)
    lay_logits = torch.tensor(np.log(mean_probs + 1e-12))
    preds, _, _ = decode_parseq_layout(lay_logits, layout_masks=layout_masks, charset=charset)
    N = len(gts)
    return 100.0 * sum(1 for p, g in zip(preds, gts) if p == g) / max(1, N)


def per_sample_conf(probs, pred_ids, max_len=MAX_PLATE_LEN):
    N, L, _ = probs.shape
    confs = np.zeros(N)
    for i in range(N):
        valid = [p for p in range(min(L, max_len + 1)) if int(pred_ids[i, p]) != PARSEQ_EOS_ID]
        if valid:
            confs[i] = float(np.mean([probs[i, p, int(pred_ids[i, p])] for p in valid]))
        else:
            confs[i] = float(probs[i].max(axis=-1).mean())
    return confs


def conf_gap(preds, confs, gts):
    """Mean confidence on correct vs wrong predictions, and their gap."""
    ok_c = [c for p, c, g in zip(preds, confs, gts) if p == g]
    ng_c = [c for p, c, g in zip(preds, confs, gts) if p != g]
    mc = float(np.mean(ok_c)) if ok_c else float('nan')
    mw = float(np.mean(ng_c)) if ng_c else float('nan')
    gap = (mc - mw) if (ok_c and ng_c) else float('nan')
    return mc, mw, gap, len(ok_c), len(ng_c)


def temperature_sweep(fold_logits, gts, temps, charset=None):
    """Soft-vote accuracy across a grid of temperatures (diagnostic only).

    Picking T on the test set is optimistically biased; report T=1.0 or a T fixed
    on validation, not the test-argmax T.
    """
    stacked = np.stack(fold_logits, axis=0)
    out = {}
    for T in temps:
        mean_probs = _softmax(stacked, T).mean(axis=0)
        ids = mean_probs.argmax(axis=-1)
        N = ids.shape[0]
        out[T] = 100.0 * sum(decode_parseq_ids(ids[i].tolist(), charset=charset) == gts[i]
                             for i in range(N)) / max(1, N)
    return out


def ensemble_modes(ckpt_dir, gts, modes=PARSEQ_DECODE_MODES, temp=ENSEMBLE_TEMP,
                   use_layout=USE_LAYOUT_CONSTRAINT, n_folds=NUM_FOLDS, charset=None):
    """Soft/hard/layout vote per decode mode from saved per-fold logits."""
    summary = {}
    masks = build_layout_masks(device='cpu', charset=charset) if use_layout else None
    for mode in modes:
        fold_logits = load_fold_logits(ckpt_dir, mode, n_folds)
        if not fold_logits:
            continue
        soft, mean_probs = soft_vote(fold_logits, gts, temp=temp, charset=charset)
        hard = hard_vote(fold_logits, gts, mean_probs=mean_probs, charset=charset)
        lay = layout_vote(mean_probs, gts, layout_masks=masks, charset=charset) if use_layout else float('nan')
        summary[mode] = {'soft': soft, 'hard': hard, 'layout': lay}
    return summary
