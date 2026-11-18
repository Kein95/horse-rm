#!/usr/bin/env python
"""End-to-end reproduce: run the training runs and aggregate to the paper headline row.

Mirrors the original notebooks but needs no private RESULTS tree and no shipped weights.
It trains every fold for each run, then reports the per-dataset headline number as
mean +/- POPULATION std (the paper convention). The headline decode mode is per dataset
(AR-refine for RodoSol / LP-2025 / LRLPR-26; NAR for LPLC / UFPR-VeSV).

Run counts (match the paper):
  - shared-test (RodoSol / LP-2025 / LRLPR-26) and LPLC: 3 runs  -> +/- is across runs.
  - UFPR-VeSV: 1 run over its 10 official splits           -> +/- is across the 10 splits.

Examples:
  python scripts/reproduce.py --config configs/rodosol.yaml --data-root <DATA>/RodoSol-ALPR --runs 3
  python scripts/reproduce.py --config configs/lplc.yaml    --data-root <DATA>/LPLC        --runs 3
  python scripts/reproduce.py --config configs/ufpr.yaml    --data-root <DATA>/UFPR-VeSV   --runs 1
  python scripts/reproduce.py --config configs/lrlpr.yaml   --run-dir checkpoints/lrlpr --aggregate-only

Each run i trains into <ckpt-root>/<dataset>_run<i> with seed = base-seed + i, so an
outsider gets a REPRODUCIBLE +/- (the authors' originals were 3 same-seed reruns whose
spread was hardware nondeterminism; distinct seeds give a deterministic, reproducible band).
"""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from horse_rm.charset import build_charset
from horse_rm.data.build import parse_split
from horse_rm.data.single_build import build_single_folds, EVAL_KIND
from horse_rm.engine.ensemble import ensemble_modes
from horse_rm.utils.config import load_config

HEADLINE_MODE = {'lrlpr': 'ar_refine', 'rodosol': 'ar_refine', 'lp2025': 'ar_refine',
                 'lplc': 'nar', 'ufpr': 'nar'}

# Per-fold summary locations across the trainer (fold_*/summary.json) and notebook-style
# (fold_*/summary.txt, run_*/summary.json) layouts. Shared so the "has any summary" check
# and the per-fold reader cannot drift (a summary.txt-only dir must still read as present).
_SUMMARY_GLOBS = ('fold_*/summary.json', 'fold_*/summary.txt', 'run_*/summary.json')


def _charset(cfg):
    cs = build_charset(cfg['data'].get('charset_extra', ''), max_len=cfg['model'].get('max_len', 7))
    cfg['model']['num_chars'] = cs.num_chars
    return cs


def _fold_seqs(run_dir, mode):
    """Per-fold test_seq accuracy for one run (train.py writes fold_*/summary.json;
    accept summary.txt too for compatibility with notebook-style run dirs)."""
    out = []
    seen = set()
    for pat in _SUMMARY_GLOBS:
        for p in sorted(Path(run_dir).glob(pat)):
            if p.parent in seen:
                continue
            try:
                s = json.loads(p.read_text())
            except Exception:
                continue
            if f'test_seq_{mode}' in s:
                seen.add(p.parent)
                out.append(s[f'test_seq_{mode}'])
    return out


def _pop_std(xs):
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def _mean(xs):
    return sum(xs) / len(xs) if xs else float('nan')


def aggregate(cfg, charset, run_dirs, mode):
    """Return (eval_kind, per_run_single, per_run_ensemble, all_fold_seqs)."""
    ds, track = cfg['dataset'], cfg['data'].get('type', 'multi')
    eval_kind = 'ensemble' if track == 'multi' else EVAL_KIND.get(ds, 'ensemble')
    # pass 1: per-run single (no data load) - lets --aggregate-only fail gracefully when empty
    runs_with_data, singles, all_fold = [], [], []
    for rd in run_dirs:
        seqs = _fold_seqs(rd, mode)
        if not seqs:
            continue
        runs_with_data.append(rd)
        all_fold += seqs
        singles.append(_mean(seqs))
    if not singles or eval_kind != 'ensemble':
        return eval_kind, singles, [], all_fold
    # pass 2: ensemble (needs the shared-test GT order -> requires the dataset)
    if track == 'multi':
        _, test = parse_split(cfg['data']['data_root'])
        gts = [s['label'] for s in test]
        n_folds = cfg['folds']['n_folds']
    else:
        folds, _ = build_single_folds(cfg)
        gts = [''.join(c for c in s['plate'].upper() if c in charset.char2idx) for s in folds[0]['test']]
        n_folds = len(folds)
    if not gts:                          # data absent -> can't order the soft-vote; report single-only
        return eval_kind, singles, [], all_fold
    enss = []
    for rd in runs_with_data:
        summ = ensemble_modes(rd, gts, modes=[mode], temp=cfg['eval']['ensemble_temp'],
                              use_layout=cfg['eval']['use_layout'], n_folds=n_folds, charset=charset)
        if summ and mode in summ:
            enss.append(summ[mode]['soft'])
    return eval_kind, singles, enss, all_fold


def main():
    ap = argparse.ArgumentParser(description='Reproduce the paper headline row end-to-end.')
    ap.add_argument('--config', required=True)
    ap.add_argument('--data-root', default=None)
    ap.add_argument('--runs', type=int, default=3, help='training runs (use 1 for UFPR-VeSV; its CV spans 10 splits)')
    ap.add_argument('--base-seed', type=int, default=42)
    ap.add_argument('--ckpt-root', default='checkpoints')
    ap.add_argument('--aggregate-only', action='store_true', help='skip training; aggregate existing <ckpt-root>/<ds>_run* dirs')
    ap.add_argument('--run-dir', default=None,
                    help='aggregate a single multi-fold ckpt dir (e.g. checkpoints/lrlpr, the train.py --all-folds layout) '
                         'instead of <ckpt-root>/<ds>_run*; gives the single-seed number')
    ap.add_argument('--mode', default=None, help='override the per-dataset headline decode mode')
    ap.add_argument('--override', nargs='*', default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, overrides=args.override)
    if args.data_root:
        cfg['data']['data_root'] = args.data_root
    ds = cfg['dataset']
    charset = _charset(cfg)
    mode = args.mode or HEADLINE_MODE.get(ds, 'nar')
    run_dirs = [args.run_dir] if args.run_dir else [f"{args.ckpt_root}/{ds}_run{i}" for i in range(args.runs)]
    if args.run_dir and not args.aggregate_only and args.runs != 1:
        print(f'[note] --run-dir trains a single seed into {args.run_dir}; --runs={args.runs} ignored '
              f'(point --ckpt-root at <ds>_run* dirs for a multi-seed band).')

    if not args.aggregate_only:
        for i, rd in enumerate(run_dirs):
            cmd = [sys.executable, str(ROOT / 'scripts' / 'train.py'), '--config', args.config,
                   '--all-folds', '--seed', str(args.base_seed + i), '--ckpt-dir', rd]
            if args.data_root:
                cmd += ['--data-root', args.data_root]
            print('>>', ' '.join(cmd))
            subprocess.run(cmd, check=True)

    eval_kind, singles, enss, all_fold = aggregate(cfg, charset, run_dirs, mode)
    print(f"\n=== {ds}  (headline decode mode = {mode}) ===")
    if not singles:
        where = args.run_dir if args.run_dir else f'{args.ckpt_root}/{ds}_run*'
        has_summary = any(list(Path(rd).glob(g)) for rd in run_dirs for g in _SUMMARY_GLOBS)
        if has_summary:
            print(f"Found run dirs under {where} but none expose a "
                  f"'test_seq_{mode}' entry -- wrong decode mode or summary schema "
                  f"(check --mode and the config's eval.modes).")
        else:
            print(f'No run summaries under {where}. Train first '
                  f'(drop --aggregate-only), or point --ckpt-root / --run-dir at the run dirs.')
        return
    if eval_kind == 'ensemble':
        print(f"Single    {_mean(singles):.2f} +/- {_pop_std(singles):.2f}   "
              f"(per-fold single, mean over {len(singles)} run(s))")
        if enss:
            print(f"Ensemble  {_mean(enss):.2f} +/- {_pop_std(enss):.2f}   "
                  f"(k-fold soft-vote T={cfg['eval']['ensemble_temp']}, mean over {len(enss)} run(s))")
    elif len(singles) > 1:                       # LPLC: +/- across runs of the per-run CV mean
        print(f"CV mean   {_mean(singles):.2f} +/- {_pop_std(singles):.2f}   "
              f"(per-run CV mean over {len(singles)} runs)")
    else:                                        # UFPR-VeSV: +/- across the splits of the single run
        print(f"CV mean   {_mean(all_fold):.2f} +/- {_pop_std(all_fold):.2f}   "
              f"(over {len(all_fold)} splits, 1 run)")


if __name__ == '__main__':
    main()
