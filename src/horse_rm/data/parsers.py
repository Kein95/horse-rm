"""Per-dataset parsers for the single-frame track.

Each parser returns a list of sample dicts with at least ``image_path``, ``plate``,
and ``corners`` (four (x, y) points, or None). Dataset layouts:
  - RodoSol  : split.txt + per-image .txt (``plate:`` / ``corners:``)
  - LP2025   : <split>/images + <split>/labels_gd/*.txt (PLATE x1 y1 .. x4 y4)
  - LPLC     : folds/<scenario>/fold_<k>_<iter>.json + annotations_formatted.json
  - UFPR-VeSV: splits/<n>/{train,val,test}.txt + annotations.json
"""
import json
import re
from pathlib import Path

from ..charset import ALPHANUMERIC_36

_ALLOWED_36 = set(ALPHANUMERIC_36)


# ----------------------------- RodoSol -----------------------------
def parse_rodosol_split(dataset_dir, target_split):
    """RodoSol-ALPR: split.txt lists ``relpath;split``; per-image .txt has plate + corners."""
    split_file = Path(dataset_dir) / 'split.txt'
    samples = []
    for line in open(split_file):
        line = line.strip()
        parts = line.split(';')
        if len(parts) != 2 or parts[1] != target_split:
            continue
        img_path = Path(dataset_dir) / parts[0].lstrip('./')
        if not img_path.exists():
            continue
        txt_path = img_path.with_suffix('.txt')
        plate = corners = None
        if txt_path.exists():
            for aline in open(txt_path):
                aline = aline.strip()
                if aline.startswith('plate:'):
                    plate = aline.split(':', 1)[1].strip().upper()
                elif aline.startswith('corners:'):
                    pts = []
                    for pt in aline.split(':', 1)[1].strip().split():
                        x, y = pt.split(',')
                        pts.append((int(x), int(y)))
                    if len(pts) == 4:
                        corners = pts
        if plate and corners:
            samples.append({'image_path': str(img_path), 'plate': plate, 'corners': corners,
                            'type': 'unknown', 'layout': 'unknown'})
    return samples


# ----------------------------- LP2025 -----------------------------
_LP2025_RE = re.compile(r'^[0-9A-Z\-]{2,8}$')


def parse_lp2025_split(dataset_dir, split_name):
    """LP2025: per-image label file lists ``PLATE x1 y1 x2 y2 x3 y3 x4 y4`` per plate."""
    img_dir = Path(dataset_dir) / split_name / 'images'
    lbl_dir = Path(dataset_dir) / split_name / 'labels_gd'
    samples = []
    if not img_dir.exists() or not lbl_dir.exists():
        return samples
    for lbl_file in sorted(lbl_dir.glob('*.txt')):
        img_path = img_dir / (lbl_file.stem + '.jpg')
        if not img_path.exists():
            continue
        for line in open(lbl_file, encoding='utf-8'):
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            plate = parts[0].upper()
            # '_' = illegible, 'NONE' = no-label sentinel; skip both. Without the explicit
            # 'NONE' check the regex below admits "NONE" as a 4-char plate and pollutes the
            # test denominator / label set.
            if plate in ('_', 'NONE') or not _LP2025_RE.match(plate):
                continue
            try:
                c = [int(x) for x in parts[1:9]]
            except ValueError:
                continue
            corners = [(c[0], c[1]), (c[2], c[3]), (c[4], c[5]), (c[6], c[7])]
            samples.append({'image_path': str(img_path), 'plate': plate, 'corners': corners})
    return samples


# ----------------------------- LPLC -----------------------------
_LPLC_FNAME_RE = re.compile(r'([0-9a-f-]+)\.jpg_(\d+)_([A-Za-z0-9]*)\.jpg$')


def _lplc_parse_filename(path):
    m = _LPLC_FNAME_RE.search(Path(path).name)
    return (m.group(1), int(m.group(2)), m.group(3)) if m else None


def _lplc_xy_to_corners(xy):
    if xy is None or len(xy) != 8:
        return None
    return [(int(xy[i]), int(xy[i + 1])) for i in range(0, 8, 2)]


def load_lplc_annotations(json_path):
    with open(json_path) as f:
        return json.load(f)


def parse_lplc_fold(fold_json_path, annotations, images_dir, target_split, min_readable=1):
    """One LPLC fold file -> samples for ``target_split`` (raw paths only; dedup per LP).

    Filters by legibility (>= min_readable), validity, occlusion, 7-char OCR, and a
    filename-OCR cross-check against the annotation (guards lp_idx misalignment).
    """
    with open(fold_json_path) as f:
        fold = json.load(f)
    if target_split not in fold:
        raise KeyError(f'split {target_split} not in {Path(fold_json_path).name}')
    seen, samples = set(), []
    images_dir = Path(images_dir)
    for _leg, paths in fold[target_split].items():
        for p in paths:
            parsed = _lplc_parse_filename(p)
            if parsed is None:
                continue
            img_id, lp_idx, ocr_fn = parsed
            key = (img_id, lp_idx)
            if key in seen:
                continue
            seen.add(key)
            ann_entry = annotations.get(f'{img_id}.jpg')
            if not ann_entry:
                continue
            ann_list = ann_entry.get('anns', [])
            if lp_idx >= len(ann_list):
                continue
            ann = ann_list[lp_idx]
            try:
                readable = int(ann.get('readable', 0))
            except (ValueError, TypeError):
                readable = 0
            if readable < min_readable or not ann.get('valid', False) or ann.get('occluded', False):
                continue
            ocr = (ann.get('ocr') or '').upper().strip()
            if len(ocr) != 7 or (ocr_fn and ocr_fn.upper() != ocr):
                continue
            img_path = images_dir / f'{img_id}.jpg'
            corners = _lplc_xy_to_corners(ann.get('xy'))
            if corners is None or not img_path.exists():
                continue
            # image_id + lp_idx identify a plate uniquely; the cross-domain target dedups on
            # them when unioning the train/val/test splits of one fold into the full legible set.
            samples.append({'image_path': str(img_path), 'plate': ocr, 'corners': corners,
                            'readable': readable, 'image_id': img_id, 'lp_idx': lp_idx})
    return samples


# ----------------------------- UFPR-VeSV -----------------------------
def load_vesv_annotations(json_path):
    with open(json_path) as f:
        ann_list = json.load(f)
    return {a['filename']: a for a in ann_list}


def parse_vesv_split(split_txt_path, annotations, images_dir):
    """One UFPR-VeSV split file -> samples (joins filenames with annotations.json)."""
    images_dir = Path(images_dir)
    samples = []
    for fname in (ln.strip() for ln in open(split_txt_path) if ln.strip()):
        ann = annotations.get(fname)
        if not ann:
            continue
        plate = (ann.get('plate') or '').upper().strip()
        if len(plate) != 7 or not all(c in _ALLOWED_36 for c in plate):
            continue
        img_path = images_dir / fname
        corners_raw = ann.get('corners')
        if not img_path.exists() or not corners_raw or len(corners_raw) != 4:
            continue
        corners = [(c['x'], c['y']) for c in corners_raw]
        samples.append({'image_path': str(img_path), 'plate': plate, 'corners': corners,
                        'infrared': ann.get('infrared') == 'yes',
                        'rear_view': ann.get('rear_view') == 'yes'})
    return samples
