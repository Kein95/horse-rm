"""CPU smoke tests - no data, weights, or GPU required.

Verifies the package imports, every config builds a model, and the model runs a
forward pass producing the expected logits shape in all four regimes (multi/single
frame, edge on/off, 36-char and LP-2025 37-char + dash).

Run:  python -m pytest tests/        (or)        python tests/test_smoke.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

import torch

from horse_rm.charset import build_charset
from horse_rm.models.model import SVTRv2EdgePARSeq, model_from_config
from horse_rm.utils.config import load_config

ROOT = Path(__file__).resolve().parent.parent
CFG_DIR = ROOT / 'configs'


def test_imports():
    import horse_rm  # noqa: F401
    from horse_rm.engine import train, evaluate, ensemble, losses  # noqa: F401
    from horse_rm.data import build, datasets, single_build, single_frame, augment  # noqa: F401


def test_charset():
    assert build_charset('', max_len=7).num_chars == 36
    assert build_charset('-', max_len=8).num_chars == 37        # LP-2025 dash vocabulary


def _forward(num_frames, h, w, num_chars, use_edge, max_len):
    model = SVTRv2EdgePARSeq(max_len=max_len, img_size=(h, w), num_frames=num_frames,
                             use_edge=use_edge, num_chars=num_chars,
                             use_pos_embed=(num_frames == 1))
    model.train(False)                                          # inference mode
    x = torch.randn(2, num_frames, 3, h, w)
    with torch.no_grad():
        logits = model(x, mode='nar')
    assert logits.shape[0] == 2, logits.shape
    assert logits.shape[-1] == num_chars + 1, logits.shape      # head = chars + blank/EOS
    return logits


def test_multiframe_edge():        # LRLPR-26, 36x96, 5 frames
    _forward(5, 36, 96, 36, True, 7)


def test_singleframe_edge():       # RodoSol / LPLC / UFPR-VeSV, 64x256
    _forward(1, 64, 256, 36, True, 7)


def test_noedge_ablation():        # edge-off arm (3-channel input)
    _forward(5, 36, 96, 36, False, 7)


def test_lp2025_dash():            # 37-char + dash, max_len 8
    _forward(1, 64, 256, 37, True, 8)


def test_configs_build():
    cfgs = sorted(CFG_DIR.glob('*.yaml'))
    assert cfgs, 'no configs found'
    for y in cfgs:
        cfg = load_config(str(y))
        cs = build_charset(cfg['data'].get('charset_extra', ''), max_len=cfg['model'].get('max_len', 7))
        cfg['model']['num_chars'] = cs.num_chars
        model_from_config(cfg)     # constructs without error


# --- Integration smoke for the train -> summary.json -> reproduce.py seam ---------
# This seam (train.py writes fold_<id>/summary.json; reproduce.py --aggregate-only
# globs and averages it) is the most dangerous silent-failure point: the aggregator
# prints "no runs / train first" on an empty tree, which used to also mask a misconfig.
# These two tests pin both the happy path (known numbers -> correct mean) and the
# misconfig path (a run dir present but missing the test_seq_<mode> key must read as a
# schema error, not "no data"). CPU, no dataset, no weights.

def _run_reproduce(ckpt_root, mode=None):
    cmd = [sys.executable, str(ROOT / 'scripts' / 'reproduce.py'),
           '--config', str(CFG_DIR / 'lplc.yaml'), '--aggregate-only',
           '--ckpt-root', str(ckpt_root)]
    if mode:
        cmd += ['--mode', mode]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT), timeout=300)


def test_reproduce_aggregate_seam():
    """Fake a trained run with known per-fold NAR seq-acc; aggregator reports their mean."""
    with tempfile.TemporaryDirectory() as td:
        run0 = Path(td) / 'lplc_run0'
        for fold, acc in (('0', 90.0), ('1', 80.0)):
            fd = run0 / f'fold_{fold}'
            fd.mkdir(parents=True)
            (fd / 'summary.json').write_text(json.dumps(
                {'fold': fold, 'test_seq_nar': acc, 'test_char_nar': 99.0}))
        r = _run_reproduce(td)
        assert r.returncode == 0, r.stderr
        assert '85.00' in r.stdout, f'expected CV mean 85.00 from [90, 80], got:\n{r.stdout}'


def test_reproduce_misconfig_message():
    """A run dir present but missing test_seq_<mode> must read as a schema/mode error."""
    with tempfile.TemporaryDirectory() as td:
        fd = Path(td) / 'lplc_run0' / 'fold_0'
        fd.mkdir(parents=True)
        (fd / 'summary.json').write_text(json.dumps({'fold': '0', 'best_val_acc': 50.0}))
        r = _run_reproduce(td)
        assert r.returncode == 0, r.stderr
        assert 'wrong decode mode or summary schema' in r.stdout, \
            f'misconfig should not read as "no data":\n{r.stdout}'


def test_reproduce_misconfig_summary_txt():
    """A summary.txt-only dir (notebook layout) missing the mode key must also read as a
    schema error, not 'no data' — pins the shared-glob fix so the check can't drift."""
    with tempfile.TemporaryDirectory() as td:
        fd = Path(td) / 'lplc_run0' / 'fold_0'
        fd.mkdir(parents=True)
        (fd / 'summary.txt').write_text(json.dumps({'fold': '0', 'best_val_acc': 50.0}))
        r = _run_reproduce(td)
        assert r.returncode == 0, r.stderr
        assert 'wrong decode mode or summary schema' in r.stdout, \
            f'summary.txt misconfig should not read as "no data":\n{r.stdout}'


def test_reproduce_run_dir_layout():
    """The documented LRLPR aggregate (a single multi-fold dir, e.g. checkpoints/lrlpr) works via --run-dir."""
    with tempfile.TemporaryDirectory() as td:
        run = Path(td) / 'lrlpr'
        for fold, acc in (('0', 90.0), ('1', 80.0)):
            fd = run / f'fold_{fold}'
            fd.mkdir(parents=True)
            (fd / 'summary.json').write_text(json.dumps(
                {'fold': fold, 'test_seq_ar_refine': acc, 'test_char_ar_refine': 99.0}))
        cmd = [sys.executable, str(ROOT / 'scripts' / 'reproduce.py'),
               '--config', str(CFG_DIR / 'lrlpr.yaml'), '--aggregate-only', '--run-dir', str(run)]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT), timeout=300)
        assert r.returncode == 0, r.stderr
        assert '85.00' in r.stdout, f'expected single 85.00 from [90, 80] via --run-dir, got:\n{r.stdout}'


def test_train_smoke_overfits():
    """`train.py --smoke` overfits one synthetic batch on CPU and asserts the loss drops."""
    cmd = [sys.executable, str(ROOT / 'scripts' / 'train.py'),
           '--config', str(CFG_DIR / 'lplc.yaml'), '--smoke']
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT), timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert 'training path reduces the loss' in r.stdout, r.stdout[-2000:]


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    for fn in tests:
        fn()
        print(f'PASS  {fn.__name__}')
    print(f'\nAll {len(tests)} smoke tests passed.')
