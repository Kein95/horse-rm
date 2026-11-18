"""Sequence / character accuracy and confusion-pair tallies."""
from collections import Counter


def seq_accuracy(preds, gts):
    """Exact full-string match accuracy (%)."""
    n = max(1, len(gts))
    return 100.0 * sum(p == g for p, g in zip(preds, gts)) / n


def char_accuracy(preds, gts):
    """Position-aligned character accuracy (%)."""
    cc = ct = 0
    for p, g in zip(preds, gts):
        mm = min(len(p), len(g))
        cc += sum(1 for a, b in zip(p[:mm], g[:mm]) if a == b)
        ct += max(len(g), 1)
    return 100.0 * cc / max(1, ct)


def confusion_pairs(preds, gts, top=20):
    """Most frequent (gt_char -> pred_char) substitutions at aligned positions."""
    pairs = Counter()
    for p, g in zip(preds, gts):
        for a, b in zip(g, p):
            if a != b:
                pairs[(a, b)] += 1
    return pairs.most_common(top)
