"""Test-time evaluation across the three decode modes (NAR / AR / AR+refine)."""
import numpy as np
import torch
from torch.amp import autocast
from tqdm.auto import tqdm

from ..constants import PARSEQ_DECODE_MODES
from .losses import decode_parseq


def run_test_modes(model, test_loader, device, modes=PARSEQ_DECODE_MODES, charset=None):
    """Run each decode mode over the test set.

    Returns ``(out, gts)`` where ``out[mode] = (logits[N,L+1,V], preds, seq_acc, char_acc)``.
    """
    model.train(False)
    results = {m: {'logits': [], 'preds': [], 'c': 0, 'cc': 0, 'ct': 0} for m in modes}
    gts = []
    with torch.no_grad():
        for lr_imgs, hr_imgs, tgts, tgt_lens, labels in tqdm(test_loader, desc='Test'):
            lr_imgs = lr_imgs.to(device)
            gts.extend(list(labels))
            for m in modes:
                with autocast('cuda'):
                    logits = model(lr_imgs, mode=m).float()
                results[m]['logits'].append(logits.cpu().numpy())
                preds = decode_parseq(logits, charset=charset)
                for i, pred in enumerate(preds):
                    g = labels[i]
                    if pred == g:
                        results[m]['c'] += 1
                    mm = min(len(pred), len(g))
                    results[m]['cc'] += sum(1 for a, b in zip(pred[:mm], g[:mm]) if a == b)
                    results[m]['ct'] += max(len(g), 1)
                    results[m]['preds'].append(pred)
    out = {}
    N = len(gts)
    for m in modes:
        logits_np = np.concatenate(results[m]['logits'], axis=0)
        out[m] = (logits_np, results[m]['preds'],
                  100 * results[m]['c'] / max(1, N),
                  100 * results[m]['cc'] / max(1, results[m]['ct']))
    return out, gts
