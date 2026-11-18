"""Loss terms, PLM target construction, and (optionally layout-constrained) decoding.

The recognition CE is computed inside ``FullPARSeqHead.forward_train`` (PLM); here
we build its target tensor, decode logits back to strings, combine the CE with the
edge-imagination L1 term, and provide layout-constrained decoding.

All charset-dependent helpers accept an optional ``charset`` (a ``horse_rm.charset
.Charset``). When omitted they fall back to the default 36-symbol vocabulary, so
the multi-frame path needs no changes.
"""
import torch
import torch.nn.functional as F

from ..constants import MAX_PLATE_LEN, IDX2CHAR, LAMBDA_EDGE
from ..models.decoder_parseq import (PARSEQ_EOS_ID, PARSEQ_BOS_ID,
                                     PARSEQ_PAD_ID, PARSEQ_HEAD_OUT)


def _ids(charset):
    if charset is not None:
        return charset.eos_id, charset.bos_id, charset.pad_id, charset.head_out
    return PARSEQ_EOS_ID, PARSEQ_BOS_ID, PARSEQ_PAD_ID, PARSEQ_HEAD_OUT


def _max_len(max_len, charset):
    if max_len is not None:
        return max_len
    return charset.max_len if charset is not None else MAX_PLATE_LEN


def build_parseq_tgt(targets_ctc, tgt_lens, max_len=None, charset=None):
    """Pack per-track char ids into PLM targets [B, max_len+2] = BOS, c1..cL, EOS, PAD..."""
    max_len = _max_len(max_len, charset)
    eos, bos, pad, _ = _ids(charset)
    B = len(tgt_lens)
    device = targets_ctc.device
    out = torch.full((B, max_len + 2), pad, dtype=torch.long, device=device)
    out[:, 0] = bos
    cursor = 0
    for i, ln_t in enumerate(tgt_lens.tolist()):
        ln = min(ln_t, max_len)
        if ln > 0:
            out[i, 1:1 + ln] = targets_ctc[cursor:cursor + ln_t][:ln]
        out[i, 1 + ln] = eos
        cursor += ln_t
    return out


def decode_parseq_ids(pred_ids, max_len=None, charset=None, **_unused):
    max_len = _max_len(max_len, charset)
    eos = charset.eos_id if charset is not None else PARSEQ_EOS_ID
    idx2char = charset.idx2char if charset is not None else IDX2CHAR
    chars = []
    for i in pred_ids[:max_len + 1]:
        i = int(i)
        if i == eos:
            break
        ch = idx2char.get(i, '')
        if ch:
            chars.append(ch)
    return ''.join(chars)


def decode_parseq(logits, charset=None, **kw):
    pred_ids = logits.argmax(-1).cpu().numpy()
    return [decode_parseq_ids(ids.tolist(), charset=charset) for ids in pred_ids]


def combine_loss(ce_loss, pred_edge=None, gt_edge=None, lambda_edge=LAMBDA_EDGE):
    """Total = PLM CE (precomputed) + lambda_edge * edge L1. Returns (total, ce, edge)."""
    device = ce_loss.device
    edge_loss = torch.tensor(0.0, device=device)
    if pred_edge is not None and gt_edge is not None:
        edge_loss = F.l1_loss(pred_edge, gt_edge)
    total = ce_loss + lambda_edge * edge_loss
    return total, float(ce_loss.item()), float(edge_loss.item())


def build_layout_masks(max_len=None, vocab_size=None, device='cpu', charset=None):
    """Per-position digit/letter masks for Brazilian and Mercosur plate layouts."""
    max_len = _max_len(max_len, charset)
    if vocab_size is None:
        vocab_size = charset.head_out if charset is not None else PARSEQ_HEAD_OUT
    masks = {}
    for name, pattern in [('brazilian', [False] * 3 + [True] * 4),
                          ('mercosur', [False] * 3 + [True, False, True, True])]:
        mask = torch.zeros(max_len, vocab_size, device=device)
        for pos, is_digit in enumerate(pattern):
            if is_digit:
                mask[pos, 1:11] = 1.0    # digits 0-9 (head idx 1..10)
            else:
                mask[pos, 11:37] = 1.0   # letters A-Z (head idx 11..36)
        masks[name] = mask
    return masks


def decode_parseq_layout(logits, layout_masks=None, fallback_free=True, charset=None):
    """Layout-constrained decode for PLM logits [B, max_len+1, V] (first max_len positions)."""
    max_len = charset.max_len if charset is not None else MAX_PLATE_LEN
    if layout_masks is None:
        layout_masks = build_layout_masks(device=logits.device, charset=charset)
    B = logits.size(0)
    log_probs = F.log_softmax(logits[:, :max_len, :], dim=-1)
    results = []
    for b in range(B):
        best_str, best_conf, best_layout = '', -1e9, 'free'
        if fallback_free:
            max_lp, pred_ids = log_probs[b].max(dim=-1)
            free_str = decode_parseq_ids(pred_ids.tolist(), charset=charset)
            free_conf = max_lp.sum().item()
            if free_conf > best_conf:
                best_str, best_conf, best_layout = free_str, free_conf, 'free'
        for name, mask in layout_masks.items():
            masked = log_probs[b] + (mask + 1e-9).log()
            max_lp, pred_ids = masked.max(dim=-1)
            s = decode_parseq_ids(pred_ids.tolist(), charset=charset)
            conf = max_lp.sum().item()
            if conf > best_conf:
                best_str, best_conf, best_layout = s, conf, name
        results.append((best_str, best_conf, best_layout))
    strings, confs, layouts = zip(*results)
    return list(strings), list(confs), list(layouts)
