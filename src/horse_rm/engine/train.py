"""Training and validation loops.

Training: PLM cross-entropy (inside the model) + edge L1, one-cycle schedule, AMP,
EMA for evaluation, gradient clipping, with a non-finite-loss skip guard.
Validation: non-autoregressive decode for the early-stopping metric.
"""
import torch
import torch.nn.functional as F
from torch.amp import autocast
from tqdm.auto import tqdm

from ..constants import GRAD_CLIP, LAMBDA_EDGE
from ..models.decoder_parseq import PARSEQ_PAD_ID
from .losses import build_parseq_tgt, decode_parseq, combine_loss


def _seq_char_acc(pred_strs, labels, correct, total, char_correct, char_total):
    for i, ps in enumerate(pred_strs):
        gt = labels[i]
        if ps == gt:
            correct += 1
        total += 1
        mm = min(len(ps), len(gt))
        char_correct += sum(1 for a, b in zip(ps[:mm], gt[:mm]) if a == b)
        char_total += max(len(gt), 1)
    return correct, total, char_correct, char_total


def train_epoch(model, loader, optimizer, scheduler, scaler, device,
                ema=None, grad_clip=GRAD_CLIP, lambda_edge=LAMBDA_EDGE, charset=None):
    model.train()
    total_loss = total_ce = total_edge = 0.0
    correct = total = char_correct = char_total = 0
    for lr_imgs, hr_imgs, tgts, tgt_lens, labels in tqdm(loader, desc="Train"):
        lr_imgs = lr_imgs.to(device)
        hr_imgs = hr_imgs.to(device)
        tgts = tgts.to(device)
        tgt = build_parseq_tgt(tgts, tgt_lens, charset=charset)
        optimizer.zero_grad(set_to_none=True)
        with autocast('cuda'):
            ce_loss, pred_edge, gt_edge, logits_m = model(
                lr_imgs, hr_images=hr_imgs, tgt=tgt, return_all=True)
            loss, ce_v, edge_v = combine_loss(ce_loss, pred_edge, gt_edge, lambda_edge=lambda_edge)
        scaler.scale(loss).backward()
        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            continue  # non-finite loss: skip step (no scaler.update without a step per GradScaler contract)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale_before:
            scheduler.step()
            if ema is not None:
                ema.update(model)
        total_loss += loss.item()
        total_ce += ce_v
        total_edge += edge_v
        with torch.no_grad():
            pred_strs = decode_parseq(logits_m.float(), charset=charset)
        correct, total, char_correct, char_total = _seq_char_acc(
            pred_strs, labels, correct, total, char_correct, char_total)
    n = len(loader)
    return (total_loss / n, total_ce / n, total_edge / n,
            100 * correct / max(1, total), 100 * char_correct / max(1, char_total))


def validate(model, loader, device, lambda_edge=LAMBDA_EDGE, charset=None):
    pad_id = charset.pad_id if charset is not None else PARSEQ_PAD_ID
    model.train(False)
    total_loss = total_ce = total_edge = 0.0
    correct = total = char_correct = char_total = 0
    with torch.no_grad():
        for lr_imgs, hr_imgs, tgts, tgt_lens, labels in tqdm(loader, desc="Val"):
            lr_imgs = lr_imgs.to(device)
            hr_imgs = hr_imgs.to(device)
            tgts = tgts.to(device)
            tgt = build_parseq_tgt(tgts, tgt_lens, charset=charset)
            tgt_out = tgt[:, 1:]
            with autocast('cuda'):
                logits, pred_edge, gt_edge = model(lr_imgs, hr_images=hr_imgs, mode='nar', return_all=True)
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1),
                                     ignore_index=pad_id)
                edge = F.l1_loss(pred_edge, gt_edge) if gt_edge is not None else torch.tensor(0.0, device=device)
                loss = ce + lambda_edge * edge
            total_loss += loss.item()
            total_ce += ce.item()
            total_edge += edge.item()
            pred_strs = decode_parseq(logits.float(), charset=charset)
            correct, total, char_correct, char_total = _seq_char_acc(
                pred_strs, labels, correct, total, char_correct, char_total)
    n = len(loader)
    return (total_loss / n, total_ce / n, total_edge / n,
            100 * correct / max(1, total), 100 * char_correct / max(1, char_total))
