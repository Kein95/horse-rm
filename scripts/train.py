#!/usr/bin/env python
"""Train HORSE-RM on one fold (or all folds) of a dataset, then run the 3-mode test.

Works for both tracks (the config's ``data.type`` selects it):
  - multi  : multi-frame LRLPR (index folds + shared test, ensembled at eval);
  - single : single-frame RodoSol/LP2025/LPLC/UFPR (sample-list folds).

Examples:
    python scripts/train.py --config configs/lrlpr.yaml --all-folds
    python scripts/train.py --config configs/rodosol.yaml --fold 0
    python scripts/train.py --config configs/ablation_noedge.yaml --all-folds
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.amp import GradScaler
from torch.optim.lr_scheduler import OneCycleLR

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from horse_rm.charset import build_charset
from horse_rm.data.build import (parse_split, build_or_load_folds,
                                 build_fold_loaders, build_test_loader)
from horse_rm.data.single_build import build_single_folds, single_fold_loaders
from horse_rm.engine.evaluate import run_test_modes
from horse_rm.engine.losses import build_parseq_tgt, combine_loss
from horse_rm.engine.train import train_epoch, validate
from horse_rm.models.model import model_from_config
from horse_rm.utils.checkpoint import save_checkpoint, load_checkpoint
from horse_rm.utils.config import load_config
from horse_rm.utils.ema import EMA
from horse_rm.utils.seed import set_seed


def make_charset(cfg):
    cs = build_charset(cfg['data'].get('charset_extra', ''), max_len=cfg['model'].get('max_len', 7))
    cfg['model']['num_chars'] = cs.num_chars
    return cs


def train_test(model, tr, va, te, cfg, charset, fold_id, ckpt_dir, device):
    t, e = cfg['train'], cfg['eval']
    optimizer = optim.AdamW(model.parameters(), lr=t['lr'], weight_decay=t['weight_decay'])
    scheduler = OneCycleLR(optimizer, max_lr=t['lr'], epochs=t['epochs'],
                           steps_per_epoch=len(tr), pct_start=t.get('pct_start', 0.3))
    scaler = GradScaler('cuda', enabled=(device == 'cuda'))   # avoid the no-CUDA warning on CPU runs
    ema = EMA(decay=t['ema_decay'])
    ckpt_path = Path(ckpt_dir) / f'fold_{fold_id}_best.pth'
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    # Single-frame PLM uses a warmup early-stop gate: while val seq-acc is still 0,
    # patience does not count (a val=0 epoch must not register as "best" or kill the
    # run mid-warmup). Multi-frame counts patience from the first epoch.
    warmup_gate = t.get('warmup_gate', False)
    best_acc, best_epoch, patience = (0.0 if warmup_gate else -1.0), 0, 0

    for epoch in range(1, t['epochs'] + 1):
        cur_ema = ema if epoch > t['ema_warmup'] else None
        tr_stats = train_epoch(model, tr, optimizer, scheduler, scaler, device,
                               ema=cur_ema, grad_clip=t['grad_clip'],
                               lambda_edge=t['lambda_edge'], charset=charset)
        use_ema = epoch > t['ema_warmup'] and ema.initialized
        if use_ema:
            orig = {k: v.clone() for k, v in model.state_dict().items()}
            ema.apply(model)
        v = validate(model, va, device, lambda_edge=t['lambda_edge'], charset=charset)
        if use_ema:
            model.load_state_dict(orig)
        v_acc = v[3]
        print(f'[fold {fold_id}] E{epoch}/{t["epochs"]} train_acc={tr_stats[3]:.2f} '
              f'val_acc={v_acc:.2f} val_char={v[4]:.2f}')
        if v_acc > best_acc:
            best_acc, best_epoch, patience = v_acc, epoch, 0
            save_weights = ema.state_dict() if ema.initialized else model.state_dict()
            save_checkpoint(ckpt_path, save_weights, fold=fold_id, epoch=epoch, val_acc=v_acc)
            print(f'  -> new best {best_acc:.2f}% @E{epoch}')
        elif (not warmup_gate) or best_acc > 0.0:
            patience += 1
            if patience >= t['patience']:
                print(f'  -> early stop (best {best_acc:.2f}% @E{best_epoch})')
                break

    ck = load_checkpoint(ckpt_path, map_location=device)
    test_model = model_from_config(cfg).to(device)
    test_model.load_state_dict(ck['model'], strict=False)
    mode_results, _ = run_test_modes(test_model, te, device, modes=e['modes'], charset=charset)

    fold_dir = Path(ckpt_dir) / f'fold_{fold_id}'
    fold_dir.mkdir(parents=True, exist_ok=True)
    summary = {'fold': fold_id, 'best_epoch': best_epoch, 'best_val_acc': best_acc}
    for m, (logits_np, _preds, seq_acc, char_acc) in mode_results.items():
        np.save(fold_dir / f'test_logits_{m}.npy', logits_np)
        summary[f'test_seq_{m}'] = seq_acc
        summary[f'test_char_{m}'] = char_acc
        print(f'[fold {fold_id}] {m}: seq={seq_acc:.2f}% char={char_acc:.2f}%')
    (fold_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    del test_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def run_smoke(cfg, charset, device, steps=30, batch=4):
    """Overfit one fixed synthetic batch for a few steps; assert the loss drops.

    No dataset, weights, or GPU needed -- it exercises the real training path
    (model.forward_train -> PLM CE + edge L1 -> optimizer step) so an outsider can
    confirm the recipe trains before committing GPU-days. Plain fp32 (no AMP) so it
    runs identically on CPU. Returns the loss trajectory.
    """
    nf = cfg['data']['num_frames']
    h, w = cfg['data']['img_height'], cfg['data']['img_width']
    hr_h, hr_w = cfg['data'].get('hr_height', h), cfg['data'].get('hr_width', w)
    plates = ['ABC1234', 'XYZ5678', 'KLM9021', 'QRS3456']     # all symbols in the 36-char set
    torch.manual_seed(0)
    lr = torch.randn(batch, nf, 3, h, w, device=device)
    hr = torch.randn(batch, nf, 3, hr_h, hr_w, device=device)
    targets = [charset.encode(plates[i % len(plates)]) or [1] for i in range(batch)]
    tgt_lens = torch.tensor([len(t) for t in targets], dtype=torch.long)
    tgts_cat = torch.tensor([c for t in targets for c in t], dtype=torch.long, device=device)
    tgt = build_parseq_tgt(tgts_cat, tgt_lens, charset=charset)

    model = model_from_config(cfg).to(device)
    model.train()
    optimizer = optim.AdamW(model.parameters(), lr=1.0e-3)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        ce_loss, pred_edge, gt_edge, _ = model(lr, hr_images=hr, tgt=tgt, return_all=True)
        loss, _, _ = combine_loss(ce_loss, pred_edge, gt_edge, lambda_edge=cfg['train']['lambda_edge'])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['train']['grad_clip'])
        optimizer.step()
        losses.append(loss.item())
    first, last = sum(losses[:3]) / 3, sum(losses[-3:]) / 3
    print(f'[smoke] overfit-one-batch loss {losses[0]:.3f} -> {losses[-1]:.3f} '
          f'(first-3 mean {first:.3f} -> last-3 mean {last:.3f}, {steps} steps)')
    assert last < first, (f'overfit-one-batch did not reduce the loss '
                          f'({first:.3f} -> {last:.3f}); training path is broken')
    print('[smoke] OK: training path reduces the loss on a fixed batch.')
    return losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--all-folds', action='store_true')
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--data-root', default=None)
    ap.add_argument('--ckpt-dir', default=None)
    ap.add_argument('--smoke', action='store_true',
                    help='overfit one synthetic batch (~30 steps, CPU, no data) and assert the loss drops')
    ap.add_argument('--override', nargs='*', default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, overrides=args.override)
    if args.seed is not None:
        cfg['seed'] = args.seed
    if args.data_root:
        cfg['data']['data_root'] = args.data_root
    charset = make_charset(cfg)
    if args.smoke:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        set_seed(cfg['seed'])
        run_smoke(cfg, charset, device)
        return
    suffix = '_noedge' if not cfg['model']['use_edge'] else ''
    ckpt_dir = Path(args.ckpt_dir or f"checkpoints/{cfg['dataset']}{suffix}")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    set_seed(cfg['seed'])

    if cfg['data'].get('type', 'multi') == 'multi':
        d = cfg['data']
        img = (d['img_height'], d['img_width'])
        train_samples, test_samples = parse_split(d['data_root'])
        fidx = build_or_load_folds(train_samples, ckpt_dir / 'fold_indices.json',
                                   seed=cfg['seed'], n_folds=cfg['folds']['n_folds'])
        sel = range(cfg['folds']['n_folds']) if args.all_folds else [args.fold]
        for i in sel:
            set_seed(cfg['seed'] + i)
            tr, va = build_fold_loaders(i, train_samples, fidx, img_size=img,
                                        batch_size=d['batch_size'], use_synthetic=d['use_synthetic'],
                                        seed=cfg['seed'], num_workers=d['num_workers'])
            te = build_test_loader(test_samples, img_size=img, batch_size=d['batch_size'])
            train_test(model_from_config(cfg).to(device), tr, va, te, cfg, charset, i, ckpt_dir, device)
    else:
        folds, _eval_kind = build_single_folds(cfg)
        sel = range(len(folds)) if args.all_folds else [args.fold]
        for i in sel:
            set_seed(cfg['seed'] + i)
            tr, va, te = single_fold_loaders(folds[i], cfg, charset)
            train_test(model_from_config(cfg).to(device), tr, va, te, cfg, charset,
                       folds[i]['fold'], ckpt_dir, device)


if __name__ == '__main__':
    main()
