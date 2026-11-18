"""YAML config loading with base-merge and CLI dotted overrides.

A dataset config (``configs/lrlpr.yaml``) is merged on top of ``configs/base.yaml``
(if present in the same directory). CLI overrides like ``--override use_edge=false``
or ``training.lr=1e-3`` are applied last.
"""
from pathlib import Path

import yaml


def _deep_update(base, over):
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def _coerce(val):
    low = val.lower()
    if low in ('true', 'false'):
        return low == 'true'
    if low in ('none', 'null'):
        return None
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def _set_dotted(cfg, dotted_key, value):
    keys = dotted_key.split('.')
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def load_config(config_path, overrides=None):
    config_path = Path(config_path)
    cfg = {}
    base = config_path.parent / 'base.yaml'
    if base.exists() and base.resolve() != config_path.resolve():
        cfg = yaml.safe_load(base.read_text(encoding='utf-8')) or {}
    cfg = _deep_update(cfg, yaml.safe_load(config_path.read_text(encoding='utf-8')) or {})
    for ov in (overrides or []):
        key, _, val = ov.partition('=')
        _set_dotted(cfg, key.strip(), _coerce(val.strip()))
    return cfg
