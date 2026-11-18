#!/usr/bin/env python
"""Certify the reported numbers against the saved per-fold training outputs.

Each trained checkpoint emits a ``fold_k/summary.txt`` (JSON) with the per-fold
test sequence/char accuracy for every decode mode, plus ``test_logits_*.npy`` and
``test_predictions_*.txt``. This script walks that output tree, extracts the per-fold
metrics into a compact manifest (``results/provenance/per_fold_metrics.tsv``), and
recomputes the single-model aggregates (fold-mean per seed, then mean +/- std across
seeds) so the headline table is reproducible from the raw run artifacts alone.

``--mirror`` copies the lightweight per-fold artifacts (summaries, predictions, fold
indices, histories) into the repo under clean run paths; the heavy ``.npy`` logits and
``.pth`` weights are skipped (released separately). Per-track label files are redacted on
copy - ground-truth plate strings are dropped, keeping only the OK/NG correctness flag and
error metadata - so no gated dataset's labels are redistributed. The redacted predictions +
summaries certify every single-model number on their own; the soft-vote ensemble is
recomputed by ``scripts/eval.py`` from the separately-released logits.

Usage:
    python scripts/certify_results.py --results-root <PATH-TO-RESULTS>
    python scripts/certify_results.py --results-root <PATH> --mirror results/provenance/runs
"""
import argparse
import json
import re
import shutil
import statistics
from pathlib import Path

# Map a run-directory name to (dataset, arm, seed). Names are the public, anonymized
# run slugs (no author/Drive paths); arm = edge unless the slug says noedge.
_DATASET_KEYS = [
    ('lrlpr', 'LRLPR-26'), ('rodo', 'RodoSol'), ('lplc', 'LPLC'),
    ('lp2025', 'LP-2025'), ('ufpr', 'UFPR-VeSV'),
]
MODES = ['ar', 'nar', 'ar_refine']
# Decode mode behind each dataset's headline "single" number (per the paper tables).
HEADLINE_SINGLE_MODE = {
    'RodoSol': 'ar_refine', 'LP-2025': 'ar_refine', 'LRLPR-26': 'ar_refine',
    'LPLC': 'nar', 'UFPR-VeSV': 'nar',
}


_SHORT_DS = {'LRLPR-26': 'lrlpr', 'RodoSol': 'rodosol', 'LPLC': 'lplc',
             'LP-2025': 'lp2025', 'UFPR-VeSV': 'ufpr'}


def parse_run_name(name):
    low = name.lower()
    dataset = next((d for key, d in _DATASET_KEYS if key in low), None)
    arm = 'noedge' if 'noedge' in low else 'edge'
    m = re.search(r'lan[ _]?(\d+)', low)
    seed = m.group(1) if m else '1'
    return dataset, arm, seed


def short_slug(run_name):
    """Compact, self-documenting run id: e.g. lrlpr_edge_s1, ufpr_edge_s1."""
    dataset, arm, seed = parse_run_name(run_name)
    return None if dataset is None else f'{_SHORT_DS.get(dataset, dataset.lower())}_{arm}_s{seed}'


def collect(results_root):
    """Return one row per (run, fold) from every summary file.

    Fold dirs are named per protocol: ``fold_k`` (LRLPR/RodoSol),
    ``run_f{k}_{iter}`` (LPLC/LP-2025), or ``run_split{n}`` (UFPR-VeSV); the
    summary is ``summary.txt`` or ``summary.json`` with the same keys.
    """
    rows, seen = [], set()
    for sm in sorted(Path(results_root).rglob('summary.*')):
        if sm.suffix not in ('.txt', '.json'):
            continue
        sub = sm.parent.name
        if not re.match(r'(fold_|run_f|run_split)', sub):
            continue
        run_name = sm.parent.parent.name                 # <run>/<fold-dir>/summary.*
        dataset, arm, seed = parse_run_name(run_name)
        if dataset is None:
            continue
        key = (run_name, sub)
        if key in seen:                                  # one row even if .txt+.json both exist
            continue
        seen.add(key)
        try:
            d = json.loads(sm.read_text(encoding='utf-8'))
        except Exception:
            continue
        fold = re.sub(r'^(fold_|run_f|run_split)', '', sub)
        row = {'dataset': dataset, 'arm': arm, 'seed': seed, 'fold': fold,
               'best_epoch': d.get('best_epoch', ''), 'best_val': d.get('best_val_acc', '')}
        for m in MODES:
            row[f'seq_{m}'] = d.get(f'test_seq_{m}', '')
            row[f'char_{m}'] = d.get(f'test_char_{m}', '')
        rows.append(row)
    return rows


def _fmt(x):
    return f'{x:.4f}' if isinstance(x, float) else str(x)


def write_manifest(rows, out_tsv):
    cols = (['dataset', 'arm', 'seed', 'fold', 'best_epoch', 'best_val']
            + [f'seq_{m}' for m in MODES] + [f'char_{m}' for m in MODES])
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with out_tsv.open('w', encoding='utf-8') as f:
        f.write('\t'.join(cols) + '\n')
        for r in rows:
            f.write('\t'.join(_fmt(r.get(c, '')) for c in cols) + '\n')


def aggregate(rows):
    """Single-model aggregate per (dataset, arm), per decode mode.

    Multi-seed sets (shared-test + LPLC): headline = mean of per-seed fold-means,
    std over the seeds (n=3). Single-seed sets (UFPR-VeSV): mean and std over the
    per-split values (n=10), since the protocol's spread is across splits.
    Both population and sample std are reported (the paper uses population std).
    """
    by = {}
    for r in rows:
        by.setdefault((r['dataset'], r['arm']), {}).setdefault(r['seed'], []).append(r)
    out = {}
    for (dataset, arm), seeds in sorted(by.items()):
        per_mode = {}
        for m in MODES:
            seed_means, all_folds = [], []
            for seed, frs in sorted(seeds.items()):
                vals = [fr[f'seq_{m}'] for fr in frs if isinstance(fr[f'seq_{m}'], float)]
                if vals:
                    seed_means.append(sum(vals) / len(vals))
                    all_folds.extend(vals)
            if not seed_means:
                continue
            if len(seed_means) > 1:
                basis, pts = 'seeds', seed_means
            else:
                basis, pts = 'splits', all_folds
            mean = sum(pts) / len(pts)
            pop = statistics.pstdev(pts) if len(pts) > 1 else 0.0
            smp = statistics.stdev(pts) if len(pts) > 1 else 0.0
            per_mode[m] = {'mean': mean, 'std_pop': pop, 'std_sample': smp,
                           'n': len(pts), 'basis': basis, 'seed_means': seed_means}
        out[(dataset, arm)] = per_mode
    return out


_SKIP_SUFFIX = {'.npy', '.pth'}  # heavy artifacts: released separately, never bundled


def is_label_file(name):
    """Per-track artifacts that contain ground-truth plate strings (the dataset labels)."""
    return ((name.startswith('test_predictions_') and name.endswith('.txt')) or
            (name.startswith('error_cases_') and name.endswith('.tsv')))


def redact_text(text, name):
    """Strip dataset plate strings from a per-track artifact, keeping only what certifies
    the numbers. The licence-gated datasets forbid redistributing any part of the data
    (labels included), so the public release carries correctness + error metadata, never
    the plate transcriptions. The raw per-dataset layouts differ, so the OK/NG flag is
    found by value, not by a fixed column:
      - single-frame (RodoSol/LP-2025/LPLC/UFPR): ``FLAG  GT  PRED`` -> the OK/NG flag;
      - multi-frame (LRLPR-26): ``track_id  gt  pred  correct`` (+ header) -> OK/NG derived
        from the trailing correct (1/0) column; track_id, gt and pred are dropped;
      - ``error_cases_*.tsv`` (length / err_type / hamming / GT / PRED) -> the first three
        non-string columns.
    Header rows and anything unrecognised are dropped (never emit a plate). Other files pass through.
    """
    if name.startswith('test_predictions_') and name.endswith('.txt'):
        out = []
        for ln in text.splitlines():
            if not ln.strip():
                continue
            f = ln.split('\t')
            if f[0] in ('OK', 'NG'):                     # FLAG GT PRED
                out.append(f[0])
            elif f[-1] in ('0', '1'):                    # track_id gt pred correct(1/0)
                out.append('OK' if f[-1] == '1' else 'NG')
            # else: header (track_id/gt/pred/correct) or unknown -> drop, never leak a plate
        return '\n'.join(out) + ('\n' if out else '')
    if name.startswith('error_cases_') and name.endswith('.tsv'):
        rows = ['\t'.join(ln.split('\t')[:3]) for ln in text.splitlines()]
        return '\n'.join(rows) + ('\n' if rows else '')
    return text


def mirror(results_root, dest):
    """Copy every non-heavy file into ``dest/<run-slug>/<rest>`` under clean paths.

    Source tree is ``<root>/<slug>-<timestamp>-3-001/<slug>/<rest>``; we drop the
    timestamped outer dir and the doubled inner level, renaming the run to a compact
    ``<dataset>_<arm>_s<seed>`` slug (e.g. ``lrlpr_edge_s1``). ``.npy`` logits and
    ``.pth`` weights are skipped (heavy); per-track label files are redacted to drop the
    ground-truth plate strings (``redact_text``), so no gated dataset's labels are shipped.
    """
    root, dest = Path(results_root), Path(dest)
    n = 0
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.suffix in _SKIP_SUFFIX:
            continue
        rel = p.relative_to(root).parts
        if len(rel) < 3:                         # expect outer/inner/<rest...>
            continue
        slug = short_slug(rel[1])                # compact run id, e.g. lrlpr_edge_s1
        if slug is None:
            continue
        out = dest / slug / Path(*rel[2:])
        out.parent.mkdir(parents=True, exist_ok=True)
        if is_label_file(p.name):                # never ship plate strings (gated data)
            out.write_text(redact_text(p.read_text(encoding='utf-8'), p.name), encoding='utf-8')
        else:
            shutil.copy2(p, out)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-root', required=True, help='root holding the per-fold run dirs')
    ap.add_argument('--out-dir', default='results/provenance')
    ap.add_argument('--mirror', default=None,
                    help='copy non-heavy files (everything except .npy/.pth) into this dir under clean run paths')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    rows = collect(args.results_root)
    if not rows:
        print(f'No fold_*/summary.txt found under {args.results_root}')
        return
    write_manifest(rows, out_dir / 'per_fold_metrics.tsv')
    agg = aggregate(rows)

    print(f'Parsed {len(rows)} per-fold summaries across {len(agg)} (dataset, arm) groups.\n')
    print(f"{'dataset':10} {'arm':7} {'single mode':10} {'mean':8} {'std_pop':8} {'std_smp':8} basis")
    for (dataset, arm), pm in agg.items():
        m = HEADLINE_SINGLE_MODE.get(dataset, 'ar_refine')
        r = pm.get(m)
        if r:
            print(f'{dataset:10} {arm:7} {m:10} {r["mean"]:.4f}  {r["std_pop"]:.4f}  '
                  f'{r["std_sample"]:.4f}  n={r["n"]} ({r["basis"]})')
    (out_dir / 'aggregates.json').write_text(
        json.dumps({f'{d}|{a}': pm for (d, a), pm in agg.items()}, indent=1), encoding='utf-8')
    print(f'\nWrote {out_dir/"per_fold_metrics.tsv"} and {out_dir/"aggregates.json"}.')

    if args.mirror:
        n = mirror(args.results_root, args.mirror)
        print(f'Mirrored {n} non-heavy files into {args.mirror} (.npy logits + .pth weights skipped).')


if __name__ == '__main__':
    main()
