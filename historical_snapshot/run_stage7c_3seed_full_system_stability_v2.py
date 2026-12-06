from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import os
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

ROOT = Path('/root/autodl-tmp')
STAGE4 = ROOT / 'runs' / 'stage4_parallel_branch_conflict_fusion_20260719_133424'
OUT = ROOT / 'runs' / 'stage7c_3seed_full_system_stability_v2'
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44]
FIXED = {'broken': 0.30, 'foreign': 0.25, 'bird': 0.25}
BROKEN_GRID = [round(float(x), 3) for x in np.arange(0.25, 0.551, 0.025)]
FOREIGN_GRID = [round(float(x), 3) for x in np.arange(0.15, 0.501, 0.025)]
BIRD_GRID = list(FOREIGN_GRID)

SEG_IMGSZ = 640
DET_IMGSZ = 960
SEG_ENTRY_CONF = 0.001
DET_ENTRY_CONF = 0.01
SEG_MASK_THRESHOLD = 0.50
SEG_MIN_PIXELS = 8

BROKEN, FOREIGN, BIRD, NORMAL, REVIEW = 0, 1, 2, 3, 4
CLASS_NAMES = {
    BROKEN: 'broken_strand',
    FOREIGN: 'foreign_object',
    BIRD: 'bird_nest',
    NORMAL: 'normal',
    REVIEW: 'normal_or_review',
}
DEVICE = 0 if torch.cuda.is_available() else 'cpu'
HALF = bool(torch.cuda.is_available())


def latest_dir(parent: Path, pattern: str, required: list[str]) -> Path:
    candidates = [
        p for p in parent.glob(pattern)
        if p.is_dir() and all((p / name).is_file() for name in required)
    ]
    if not candidates:
        raise FileNotFoundError(f'未找到目录：{parent}/{pattern}，要求：{required}')
    return max(candidates, key=lambda p: p.stat().st_mtime)


STAGE6B = latest_dir(
    STAGE4,
    'stage6b_true_normal_eval_*',
    ['validation_normal_predictions.json', 'test_normal_predictions.json'],
)
STAGE6C = STAGE6B / 'stage6c_scene_level_resplit'
SCENE_MANIFEST = STAGE6C / 'scene_level_normal_manifest.csv'
SEG_RUN44 = latest_dir(
    ROOT / 'runs',
    'stage7b_scene_hn_finetune_seed44_*',
    ['stage7b_final_report.json', 'new_segmentation_scores.json'],
)
DET_RUN44 = latest_dir(
    ROOT / 'runs',
    'stage7c_detector_hn_finetune_seed44_*',
    ['stage7c_final_report.json', 'new_detector_scores.json'],
)

VAL_ANOMALY_JSON = STAGE4 / 'val_branch_predictions.json'
TEST_ANOMALY_JSON = STAGE4 / 'test_branch_predictions.json'
VAL_NORMAL_JSON = STAGE6B / 'validation_normal_predictions.json'
TEST_NORMAL_JSON = STAGE6B / 'test_normal_predictions.json'


def read_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        if path.exists():
            path.unlink()
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, '') for k in fields})


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cleanup_cuda(*objects) -> None:
    for obj in objects:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f'图像读取失败：{path}')
    return image


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise RuntimeError(f'图像保存失败：{path}')
    encoded.tofile(str(path))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


seg_report44 = read_json(SEG_RUN44 / 'stage7b_final_report.json')
det_report44 = read_json(DET_RUN44 / 'stage7c_final_report.json')
SEG_BASE_WEIGHT = Path(seg_report44['old_weight']).resolve()
DET_BASE_WEIGHT = Path(det_report44['old_detector_weight']).resolve()
SEG_WEIGHT44 = Path(seg_report44['new_weight']).resolve()
DET_WEIGHT44 = Path(det_report44['new_detector_weight']).resolve()
SEG_AUG_YAML = SEG_RUN44 / 'augmented_dataset' / 'data_stage7b.yaml'
DET_AUG_YAML = DET_RUN44 / 'augmented_dataset' / 'data_stage7c.yaml'
DET_EVAL_YAML = DET_RUN44 / 'augmented_dataset' / 'data_original_eval.yaml'
SEG_BASE_YAML = Path(seg_report44.get('dataset_audit', {}).get('base_yaml', ''))
if not SEG_BASE_YAML.is_file():
    rebuilt = sorted(ROOT.glob('stage7b_rebuilt_base_seed44_*/data.yaml'))
    if not rebuilt:
        raise FileNotFoundError('找不到分割基础评价data.yaml')
    SEG_BASE_YAML = max(rebuilt, key=lambda p: p.stat().st_mtime)

for required in [
    SCENE_MANIFEST, VAL_ANOMALY_JSON, TEST_ANOMALY_JSON,
    VAL_NORMAL_JSON, TEST_NORMAL_JSON,
    SEG_BASE_WEIGHT, DET_BASE_WEIGHT, SEG_WEIGHT44, DET_WEIGHT44,
    SEG_AUG_YAML, DET_AUG_YAML, DET_EVAL_YAML, SEG_BASE_YAML,
]:
    if not required.is_file():
        raise FileNotFoundError(required)


def expand_image_spec(yaml_path: Path, key: str = 'train') -> list[Path]:
    cfg = yaml.safe_load(yaml_path.read_text(encoding='utf-8'))
    root = Path(str(cfg.get('path', yaml_path.parent))).expanduser()
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    specs = cfg[key] if isinstance(cfg[key], list) else [cfg[key]]
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
    images: list[Path] = []
    for spec in specs:
        p = Path(str(spec)).expanduser()
        if not p.is_absolute():
            p = (root / p).resolve()
        if p.is_dir():
            images.extend(sorted(x.resolve() for x in p.rglob('*') if x.is_file() and x.suffix.lower() in exts))
        elif p.is_file() and p.suffix.lower() == '.txt':
            for line in p.read_text(encoding='utf-8', errors='ignore').splitlines():
                line = line.strip()
                if not line:
                    continue
                q = Path(line).expanduser()
                if not q.is_absolute():
                    q1 = (p.parent / q).resolve()
                    q2 = (root / q).resolve()
                    q = q1 if q1.is_file() else q2
                if q.is_file():
                    images.append(q.resolve())
        elif p.is_file() and p.suffix.lower() in exts:
            images.append(p.resolve())
        else:
            raise FileNotFoundError(f'无法解析 {yaml_path} 的 {key}: {spec}')
    unique: list[Path] = []
    seen = set()
    for p in images:
        s = str(p)
        if s not in seen:
            seen.add(s)
            unique.append(p)
    return unique


def build_eval_rows() -> list[dict[str, Any]]:
    scene_map = {
        str(Path(row['image_path']).resolve()): row['scene_split']
        for row in read_csv(SCENE_MANIFEST)
    }
    rows: list[dict[str, Any]] = []
    for split, path in [('validation', VAL_ANOMALY_JSON), ('test', TEST_ANOMALY_JSON)]:
        for record in read_json(path):
            gt = record.get('gt_classes', [])
            if len(gt) != 1:
                continue
            rows.append({
                'split': split,
                'record_type': 'anomaly',
                'image': record['image'],
                'image_path': str(Path(record['image_path']).resolve()),
                'overlay_path': record.get('overlay_path', ''),
                'gt_class': int(gt[0]),
            })
    for record in read_json(VAL_NORMAL_JSON) + read_json(TEST_NORMAL_JSON):
        image_path = str(Path(record['image_path']).resolve())
        scene_split = scene_map.get(image_path)
        if scene_split is None:
            raise RuntimeError(f'正常图不在Stage6C清单：{image_path}')
        rows.append({
            'split': 'validation' if scene_split == 'development' else 'test',
            'record_type': 'normal',
            'image': record['image'],
            'image_path': image_path,
            'overlay_path': '',
            'gt_class': NORMAL,
        })
    return rows


EVAL_ROWS = build_eval_rows()
UNIQUE_IMAGE_PATHS = sorted({row['image_path'] for row in EVAL_ROWS})
TEST_IMAGE_PATHS = sorted({row['image_path'] for row in EVAL_ROWS if row['split'] == 'test'})


def leakage_audit() -> dict[str, Any]:
    output = OUT / 'data_leakage_audit.json'
    if output.is_file():
        return read_json(output)
    seg_train = expand_image_spec(SEG_AUG_YAML, 'train')
    det_train = expand_image_spec(DET_AUG_YAML, 'train')
    test_set = set(TEST_IMAGE_PATHS)
    seg_exact = sorted(test_set & {str(p.resolve()) for p in seg_train})
    det_exact = sorted(test_set & {str(p.resolve()) for p in det_train})
    test_hash = {sha256_file(Path(p)): p for p in TEST_IMAGE_PATHS}

    def overlap(train_paths: list[Path], label: str) -> list[dict[str, str]]:
        found: list[dict[str, str]] = []
        for i, p in enumerate(train_paths, 1):
            h = sha256_file(p)
            if h in test_hash:
                found.append({'train_image': str(p), 'test_image': test_hash[h], 'sha256': h})
            if i == 1 or i % 500 == 0 or i == len(train_paths):
                print(f'[泄漏审计 {label} {i}/{len(train_paths)}]')
        return found

    seg_sha = overlap(seg_train, 'seg')
    det_sha = overlap(det_train, 'det')
    write_csv(OUT / 'seg_train_test_sha_overlap.csv', seg_sha)
    write_csv(OUT / 'det_train_test_sha_overlap.csv', det_sha)
    report = {
        'seg_train_images': len(seg_train),
        'det_train_images': len(det_train),
        'test_images': len(TEST_IMAGE_PATHS),
        'seg_exact_path_overlap_count': len(seg_exact),
        'det_exact_path_overlap_count': len(det_exact),
        'seg_sha_overlap_count': len(seg_sha),
        'det_sha_overlap_count': len(det_sha),
        'scene_level_normal_split_overlap': 0,
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def train_seg(seed: int) -> Path:
    seed_dir = OUT / f'seed_{seed}'
    project = seed_dir / 'seg_training'
    name = f'yolov8s_seg_scene_hn_seed{seed}'
    best = project / name / 'weights' / 'best.pt'
    if best.is_file():
        print(f'[seed{seed}] 复用分割权重：{best}')
        return best
    set_seed(seed)
    model = YOLO(str(SEG_BASE_WEIGHT))
    model.train(
        data=str(SEG_AUG_YAML), imgsz=SEG_IMGSZ, epochs=30, batch=16,
        device=DEVICE, workers=8, optimizer='AdamW', lr0=0.0003, lrf=0.10,
        momentum=0.937, weight_decay=0.0005, warmup_epochs=2.0,
        warmup_momentum=0.80, patience=10, amp=HALF, deterministic=True,
        seed=seed, mosaic=0.20, close_mosaic=8, mixup=0.0, copy_paste=0.0,
        degrees=0.0, translate=0.05, scale=0.25, shear=0.0, perspective=0.0,
        fliplr=0.50, flipud=0.0, hsv_h=0.010, hsv_s=0.30, hsv_v=0.20,
        cache=False, rect=False, single_cls=True, val=True, plots=True,
        save=True, save_period=-1, project=str(project), name=name,
        exist_ok=True, verbose=True,
    )
    cleanup_cuda(model)
    if not best.is_file():
        raise FileNotFoundError(best)
    return best


def train_det(seed: int) -> Path:
    seed_dir = OUT / f'seed_{seed}'
    project = seed_dir / 'det_training'
    name = f'yolov8m_detector_scene_hn_seed{seed}'
    best = project / name / 'weights' / 'best.pt'
    if best.is_file():
        print(f'[seed{seed}] 复用检测权重：{best}')
        return best
    set_seed(seed)
    model = YOLO(str(DET_BASE_WEIGHT))
    model.train(
        data=str(DET_AUG_YAML), imgsz=DET_IMGSZ, epochs=25, batch=8,
        device=DEVICE, workers=8, optimizer='AdamW', lr0=0.0002, lrf=0.10,
        weight_decay=0.0005, warmup_epochs=2.0, patience=8, amp=HALF,
        deterministic=True, seed=seed, freeze=10, mosaic=0.20,
        close_mosaic=6, mixup=0.0, copy_paste=0.0, translate=0.05,
        scale=0.20, fliplr=0.50, hsv_h=0.01, hsv_s=0.25, hsv_v=0.18,
        cache=False, val=True, plots=True, save=True, project=str(project),
        name=name, exist_ok=True, verbose=True,
    )
    cleanup_cuda(model)
    if not best.is_file():
        raise FileNotFoundError(best)
    return best


def infer_seg_score(model: YOLO, image_path: Path) -> float:
    image = read_image(image_path)
    h, w = image.shape[:2]
    result = model.predict(
        source=image, imgsz=SEG_IMGSZ, conf=SEG_ENTRY_CONF, iou=0.70,
        device=DEVICE, half=HALF, retina_masks=True, max_det=300,
        verbose=False,
    )[0]
    if result.boxes is None or result.masks is None or len(result.boxes) == 0:
        return 0.0
    confs = result.boxes.conf.detach().float().cpu().numpy()
    classes = result.boxes.cls.detach().long().cpu().numpy()
    masks = result.masks.data.detach().float().cpu().numpy()
    best = 0.0
    for conf, cls, mask in zip(confs, classes, masks):
        if int(cls) != 0:
            continue
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        if int((mask >= SEG_MASK_THRESHOLD).sum()) < SEG_MIN_PIXELS:
            continue
        best = max(best, float(conf))
    return best


def detector_mapping(model: YOLO) -> dict[int, int]:
    names = model.names
    items = enumerate(names) if isinstance(names, list) else names.items()
    mapping: dict[int, int] = {}
    for class_id, name in items:
        normalized = str(name).strip().lower().replace(' ', '_').replace('-', '_')
        if normalized == 'foreign_object':
            mapping[int(class_id)] = FOREIGN
        elif normalized == 'bird_nest':
            mapping[int(class_id)] = BIRD
    if set(mapping.values()) != {FOREIGN, BIRD}:
        raise RuntimeError(f'检测类别映射异常：{model.names}')
    return mapping


def infer_det_scores(model: YOLO, mapping: dict[int, int], image_path: Path) -> dict[str, float]:
    result = model.predict(
        source=read_image(image_path), imgsz=DET_IMGSZ, conf=DET_ENTRY_CONF,
        iou=0.70, device=DEVICE, half=HALF, max_det=300, verbose=False,
    )[0]
    scores = {FOREIGN: 0.0, BIRD: 0.0}
    if result.boxes is not None and len(result.boxes) > 0:
        confs = result.boxes.conf.detach().float().cpu().numpy()
        classes = result.boxes.cls.detach().long().cpu().numpy()
        for conf, cls in zip(confs, classes):
            cls = int(cls)
            if cls in mapping:
                target = mapping[cls]
                scores[target] = max(scores[target], float(conf))
    return {'foreign': scores[FOREIGN], 'bird': scores[BIRD]}


def normalize_seed44_seg() -> dict[str, float]:
    return {
        str(Path(path).resolve()): float(score)
        for path, score in read_json(SEG_RUN44 / 'new_segmentation_scores.json').items()
    }


def normalize_seed44_det() -> dict[str, dict[str, float]]:
    raw = read_json(DET_RUN44 / 'new_detector_scores.json')
    result: dict[str, dict[str, float]] = {}
    for path, value in raw.items():
        result[str(Path(path).resolve())] = {
            'foreign': float(value.get('foreign', value.get('f', 0.0))),
            'bird': float(value.get('bird', value.get('n', 0.0))),
        }
    return result


def load_or_infer_scores(seed: int, seg_weight: Path, det_weight: Path):
    seed_dir = OUT / f'seed_{seed}'
    seed_dir.mkdir(parents=True, exist_ok=True)
    seg_cache_path = seed_dir / 'seg_scores.json'
    det_cache_path = seed_dir / 'det_scores.json'
    if seed == 44 and not seg_cache_path.is_file():
        seg_cache_path.write_text(json.dumps(normalize_seed44_seg(), ensure_ascii=False, indent=2), encoding='utf-8')
    if seed == 44 and not det_cache_path.is_file():
        det_cache_path.write_text(json.dumps(normalize_seed44_det(), ensure_ascii=False, indent=2), encoding='utf-8')
    seg_cache = read_json(seg_cache_path) if seg_cache_path.is_file() else {}
    det_cache = read_json(det_cache_path) if det_cache_path.is_file() else {}
    missing_seg = [p for p in UNIQUE_IMAGE_PATHS if p not in seg_cache]
    if missing_seg:
        model = YOLO(str(seg_weight))
        print(f'[seed{seed}] 分割重新推理：{len(missing_seg)}张')
        for i, path in enumerate(missing_seg, 1):
            seg_cache[path] = infer_seg_score(model, Path(path))
            if i % 25 == 0 or i == len(missing_seg):
                seg_cache_path.write_text(json.dumps(seg_cache, ensure_ascii=False, indent=2), encoding='utf-8')
                print(f'[seed{seed} seg {i}/{len(missing_seg)}] {Path(path).name}')
        cleanup_cuda(model)
    missing_det = [p for p in UNIQUE_IMAGE_PATHS if p not in det_cache]
    if missing_det:
        model = YOLO(str(det_weight))
        mapping = detector_mapping(model)
        print(f'[seed{seed}] 检测重新推理：{len(missing_det)}张')
        for i, path in enumerate(missing_det, 1):
            det_cache[path] = infer_det_scores(model, mapping, Path(path))
            if i % 25 == 0 or i == len(missing_det):
                det_cache_path.write_text(json.dumps(det_cache, ensure_ascii=False, indent=2), encoding='utf-8')
                print(f'[seed{seed} det {i}/{len(missing_det)}] {Path(path).name}')
        cleanup_cuda(model)
    seg_cache = {p: float(v) for p, v in seg_cache.items()}
    det_cache = {
        p: {
            'foreign': float(v.get('foreign', v.get('f', 0.0))),
            'bird': float(v.get('bird', v.get('n', 0.0))),
        }
        for p, v in det_cache.items()
    }
    return seg_cache, det_cache


def decide(seg: float, foreign: float, bird: float, tb: float, tf: float, tn: float):
    scores = {
        BROKEN: seg if seg >= tb else 0.0,
        FOREIGN: foreign if foreign >= tf else 0.0,
        BIRD: bird if bird >= tn else 0.0,
    }
    pred = max(scores, key=lambda c: (scores[c], -c))
    if scores[pred] <= 0.0:
        return REVIEW, 0.0
    return pred, float(scores[pred])


def evaluate(seed: int, split: str, seg_scores, det_scores, tb: float, tf: float, tn: float, method: str):
    support = {BROKEN: 0, FOREIGN: 0, BIRD: 0}
    correct = {BROKEN: 0, FOREIGN: 0, BIRD: 0}
    false = {BROKEN: 0, FOREIGN: 0, BIRD: 0}
    accepted = correct_anomaly = accepted_errors = normal_count = 0
    details: list[dict[str, Any]] = []
    for row in EVAL_ROWS:
        if row['split'] != split:
            continue
        path = row['image_path']
        seg = float(seg_scores[path])
        foreign = float(det_scores[path]['foreign'])
        bird = float(det_scores[path]['bird'])
        pred, top = decide(seg, foreign, bird, tb, tf, tn)
        gt = int(row['gt_class'])
        if gt == NORMAL:
            normal_count += 1
            if pred != REVIEW:
                false[pred] += 1
        else:
            support[gt] += 1
            if pred != REVIEW:
                accepted += 1
                if pred == gt:
                    correct_anomaly += 1
                    correct[gt] += 1
                else:
                    accepted_errors += 1
        details.append({
            **row,
            'seed': seed,
            'method': method,
            'tau_broken': tb,
            'tau_foreign': tf,
            'tau_bird': tn,
            'seg_score': seg,
            'foreign_score': foreign,
            'bird_score': bird,
            'prediction': pred,
            'prediction_name': CLASS_NAMES[pred],
            'top_score': top,
            'is_accepted_error': int(gt != NORMAL and pred != REVIEW and pred != gt),
            'is_normal_false_alarm': int(gt == NORMAL and pred != REVIEW),
        })
    anomaly_count = sum(support.values())
    normal_fp = sum(false.values())
    recalls = {c: correct[c] / support[c] if support[c] else 0.0 for c in [BROKEN, FOREIGN, BIRD]}
    selective_acc = correct_anomaly / accepted if accepted else 0.0
    summary = {
        'seed': seed,
        'method': method,
        'tau_broken': tb,
        'tau_foreign': tf,
        'tau_bird': tn,
        'anomaly_images': anomaly_count,
        'anomaly_accepted': accepted,
        'anomaly_rejected': anomaly_count - accepted,
        'anomaly_correct': correct_anomaly,
        'accepted_errors': accepted_errors,
        'anomaly_coverage': accepted / anomaly_count if anomaly_count else 0.0,
        'selective_accuracy': selective_acc,
        'selective_risk': 1.0 - selective_acc if accepted else 1.0,
        'broken_recall': recalls[BROKEN],
        'foreign_recall': recalls[FOREIGN],
        'bird_recall': recalls[BIRD],
        'macro_recall': float(np.mean(list(recalls.values()))),
        'normal_images': normal_count,
        'normal_false_alarms': normal_fp,
        'normal_fpr': normal_fp / normal_count if normal_count else 0.0,
        'normal_specificity': 1.0 - normal_fp / normal_count if normal_count else 0.0,
        'false_broken': false[BROKEN],
        'false_foreign': false[FOREIGN],
        'false_bird': false[BIRD],
        'combined_automatic_accuracy': (correct_anomaly + normal_count - normal_fp) / max(anomaly_count + normal_count, 1),
    }
    return summary, details


def select_thresholds(seed: int, seg_scores, det_scores):
    fixed_val, _ = evaluate(
        seed, 'validation', seg_scores, det_scores,
        FIXED['broken'], FIXED['foreign'], FIXED['bird'], 'fixed_validation',
    )
    grid: list[dict[str, Any]] = []
    for tb in BROKEN_GRID:
        for tf in FOREIGN_GRID:
            for tn in BIRD_GRID:
                row, _ = evaluate(seed, 'validation', seg_scores, det_scores, tb, tf, tn, 'candidate')
                row['safe'] = int(
                    row['accepted_errors'] <= fixed_val['accepted_errors']
                    and row['broken_recall'] >= fixed_val['broken_recall'] - 0.02
                    and row['foreign_recall'] >= fixed_val['foreign_recall'] - 0.03
                    and row['bird_recall'] >= fixed_val['bird_recall'] - 0.03
                    and row['anomaly_coverage'] >= fixed_val['anomaly_coverage'] - 0.03
                    and row['macro_recall'] >= fixed_val['macro_recall'] - 0.03
                )
                grid.append(row)
    eligible = [r for r in grid if r['safe'] == 1]
    if not eligible:
        raise RuntimeError(f'seed{seed}无安全阈值')
    eligible.sort(key=lambda r: (
        r['normal_fpr'],
        -r['combined_automatic_accuracy'],
        -r['anomaly_coverage'],
        -r['macro_recall'],
        r['tau_broken'] + r['tau_foreign'] + r['tau_bird'],
    ))
    return eligible[0], grid


def metrics_dict(metrics) -> dict[str, float | str]:
    result: dict[str, float | str] = {}
    for key, value in getattr(metrics, 'results_dict', {}).items():
        try:
            result[str(key)] = float(value)
        except Exception:
            result[str(key)] = str(value)
    return result


def validate_models(seed: int, seg_weight: Path, det_weight: Path) -> dict[str, Any]:
    seed_dir = OUT / f'seed_{seed}'
    output = seed_dir / 'model_level_metrics.json'
    if output.is_file():
        return read_json(output)
    result: dict[str, Any] = {}
    try:
        model = YOLO(str(seg_weight))
        metrics = model.val(
            data=str(SEG_BASE_YAML), split='test', imgsz=SEG_IMGSZ, batch=16,
            conf=0.001, iou=0.70, device=DEVICE, half=HALF, plots=False,
            save_json=False, verbose=False, project=str(seed_dir / 'model_validation'),
            name='segmentation',
        )
        result['segmentation'] = metrics_dict(metrics)
        cleanup_cuda(model)
    except Exception as e:
        result['segmentation_warning'] = repr(e)
    try:
        model = YOLO(str(det_weight))
        metrics = model.val(
            data=str(DET_EVAL_YAML), split='test', imgsz=DET_IMGSZ, batch=8,
            conf=0.001, iou=0.70, device=DEVICE, half=HALF, plots=False,
            save_json=False, verbose=False, project=str(seed_dir / 'model_validation'),
            name='detector',
        )
        result['detector'] = metrics_dict(metrics)
        cleanup_cuda(model)
    except Exception as e:
        result['detector_warning'] = repr(e)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


def extract_metric(values: dict[str, Any], exact: list[str], contains: list[str]) -> float | None:
    for key in exact:
        if key in values:
            try:
                return float(values[key])
            except Exception:
                return None
    lower = {str(k).lower(): v for k, v in values.items()}
    for needle in contains:
        for key, value in lower.items():
            if needle.lower() in key:
                try:
                    return float(value)
                except Exception:
                    return None
    return None


def create_montage(rows: list[dict[str, Any]], output: Path, title: str, limit: int = 80, columns: int = 4) -> bool:
    rows = rows[:limit]
    if not rows:
        if output.exists():
            output.unlink()
        return False
    tw, th, lh, title_h = 420, 280, 108, 68
    cards = []
    for index, row in enumerate(rows, 1):
        overlay = Path(row.get('overlay_path', ''))
        source = overlay if overlay.is_file() else Path(row['image_path'])
        if not source.is_file():
            continue
        image = read_image(source)
        h, w = image.shape[:2]
        scale = min(tw / w, th / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
        card = np.full((th + lh, tw, 3), 245, dtype=np.uint8)
        x, y = (tw - nw) // 2, (th - nh) // 2
        card[y:y+nh, x:x+nw] = resized
        lines = [
            f"{index:02d} seed={row['seed']} GT={CLASS_NAMES[int(row['gt_class'])]} PRED={row['prediction_name']}",
            f"B={float(row['seg_score']):.3f} F={float(row['foreign_score']):.3f} N={float(row['bird_score']):.3f}",
            f"tau=({float(row['tau_broken']):.3f},{float(row['tau_foreign']):.3f},{float(row['tau_bird']):.3f})",
            row['image'][:58],
        ]
        for text, yy in zip(lines, [th+23, th+49, th+75, th+101]):
            cv2.putText(card, text, (7, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 1, cv2.LINE_AA)
        cards.append(card)
    if not cards:
        return False
    rows_count = math.ceil(len(cards) / columns)
    canvas = np.full((title_h + rows_count * (th + lh), columns * tw, 3), 255, dtype=np.uint8)
    cv2.putText(canvas, title, (18, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.84, (0, 0, 0), 2, cv2.LINE_AA)
    for i, card in enumerate(cards):
        r, c = divmod(i, columns)
        y1, x1 = title_h + r * card.shape[0], c * tw
        canvas[y1:y1+card.shape[0], x1:x1+card.shape[1]] = card
    save_image(output, canvas)
    return True


def summarize(rows: list[dict[str, Any]], metric: str) -> dict[str, float]:
    values = [float(row[metric]) for row in rows]
    return {
        'mean': float(statistics.mean(values)),
        'std': float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        'min': float(min(values)),
        'max': float(max(values)),
    }


def main() -> None:
    print('=' * 116)
    print('Stage 7C：最终双专家系统三随机种子稳定性实验（重写正式版）')
    print('=' * 116)
    print(f'输出目录：{OUT}')
    print('固定数据划分、固定训练样本、固定基础权重；仅改变随机种子42/43/44。')
    print('主结果固定阈值：B=0.30，F=0.25，N=0.25。')
    print('seed44复用已完成权重和预测；seed42、43独立训练两个专家。')

    audit = leakage_audit()
    print('\n数据与泄漏审计：')
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    if any(audit[k] > 0 for k in [
        'seg_exact_path_overlap_count', 'det_exact_path_overlap_count',
        'seg_sha_overlap_count', 'det_sha_overlap_count',
    ]):
        raise RuntimeError('训练集与固定测试集存在重复，停止实验。')

    fixed_results: list[dict[str, Any]] = []
    selected_results: list[dict[str, Any]] = []
    all_fixed_details: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []
    model_metric_rows: list[dict[str, Any]] = []

    for seed in SEEDS:
        print('\n' + '=' * 116)
        print(f'Stage 7C seed{seed}')
        print('=' * 116)
        if seed == 44:
            seg_weight, det_weight = SEG_WEIGHT44, DET_WEIGHT44
            reused = 1
        else:
            seg_weight = train_seg(seed)
            det_weight = train_det(seed)
            reused = 0
        weight_rows.append({
            'seed': seed,
            'seg_base_weight': str(SEG_BASE_WEIGHT),
            'det_base_weight': str(DET_BASE_WEIGHT),
            'seg_finetuned_weight': str(seg_weight),
            'det_finetuned_weight': str(det_weight),
            'reused_existing_seed44': reused,
        })
        seg_scores, det_scores = load_or_infer_scores(seed, seg_weight, det_weight)
        fixed_summary, fixed_details = evaluate(
            seed, 'test', seg_scores, det_scores,
            FIXED['broken'], FIXED['foreign'], FIXED['bird'],
            'fixed_B030_F025_N025',
        )
        selected_val, grid = select_thresholds(seed, seg_scores, det_scores)
        write_csv(OUT / f'seed_{seed}' / 'validation_threshold_grid.csv', grid)
        selected_summary, selected_details = evaluate(
            seed, 'test', seg_scores, det_scores,
            float(selected_val['tau_broken']),
            float(selected_val['tau_foreign']),
            float(selected_val['tau_bird']),
            'validation_selected_secondary',
        )
        selected_summary['validation_normal_fpr'] = selected_val['normal_fpr']
        selected_summary['validation_anomaly_coverage'] = selected_val['anomaly_coverage']
        selected_summary['validation_accepted_errors'] = selected_val['accepted_errors']
        fixed_results.append(fixed_summary)
        selected_results.append(selected_summary)
        all_fixed_details.extend(fixed_details)
        seed_dir = OUT / f'seed_{seed}'
        write_csv(seed_dir / 'fixed_test_decisions.csv', fixed_details)
        write_csv(seed_dir / 'selected_test_decisions.csv', selected_details)
        errors = [r for r in fixed_details if r['is_accepted_error'] == 1]
        false_alarms = [r for r in fixed_details if r['is_normal_false_alarm'] == 1]
        write_csv(seed_dir / 'accepted_errors.csv', errors)
        write_csv(seed_dir / 'normal_false_alarms.csv', false_alarms)
        create_montage(errors, seed_dir / 'accepted_errors_montage.jpg', f'Stage 7C seed{seed}: accepted errors')
        create_montage(false_alarms, seed_dir / 'normal_false_alarms_montage.jpg', f'Stage 7C seed{seed}: normal false alarms')
        model_metrics = validate_models(seed, seg_weight, det_weight)
        seg_metrics = model_metrics.get('segmentation', {})
        det_metrics = model_metrics.get('detector', {})
        model_metric_rows.append({
            'seed': seed,
            'seg_mask_mAP50': extract_metric(seg_metrics, ['metrics/mAP50(M)'], ['map50(m)']),
            'seg_mask_mAP50_95': extract_metric(seg_metrics, ['metrics/mAP50-95(M)'], ['map50-95(m)']),
            'seg_box_mAP50': extract_metric(seg_metrics, ['metrics/mAP50(B)'], ['map50(b)']),
            'seg_box_mAP50_95': extract_metric(seg_metrics, ['metrics/mAP50-95(B)'], ['map50-95(b)']),
            'det_box_mAP50': extract_metric(det_metrics, ['metrics/mAP50(B)'], ['map50(b)']),
            'det_box_mAP50_95': extract_metric(det_metrics, ['metrics/mAP50-95(B)'], ['map50-95(b)']),
        })

    write_csv(OUT / 'seed_weights.csv', weight_rows)
    write_csv(OUT / 'per_seed_fixed_test_results.csv', fixed_results)
    write_csv(OUT / 'per_seed_validation_selected_test_results.csv', selected_results)
    write_csv(OUT / 'per_seed_model_level_metrics.csv', model_metric_rows)

    accepted_errors_all = [r for r in all_fixed_details if r['is_accepted_error'] == 1]
    false_alarms_all = [r for r in all_fixed_details if r['is_normal_false_alarm'] == 1]
    write_csv(OUT / 'accepted_errors_all_seeds.csv', accepted_errors_all)
    write_csv(OUT / 'normal_false_alarms_all_seeds.csv', false_alarms_all)
    create_montage(accepted_errors_all, OUT / 'accepted_errors_all_seeds_montage.jpg', 'Stage 7C: accepted errors across seeds')
    create_montage(false_alarms_all, OUT / 'normal_false_alarms_all_seeds_montage.jpg', 'Stage 7C: normal false alarms across seeds')

    consistency: dict[str, dict[str, Any]] = defaultdict(lambda: {
        'image': '', 'image_path': '', 'gt_class': '', 'error_seeds': [], 'predictions': [], 'scores': []
    })
    for row in accepted_errors_all:
        item = consistency[row['image_path']]
        item['image'] = row['image']
        item['image_path'] = row['image_path']
        item['gt_class'] = CLASS_NAMES[int(row['gt_class'])]
        item['error_seeds'].append(int(row['seed']))
        item['predictions'].append(f"seed{row['seed']}:{row['prediction_name']}")
        item['scores'].append(
            f"seed{row['seed']}:B={float(row['seg_score']):.3f},F={float(row['foreign_score']):.3f},N={float(row['bird_score']):.3f}"
        )
    consistency_rows = []
    for item in consistency.values():
        consistency_rows.append({
            'image': item['image'],
            'image_path': item['image_path'],
            'gt_class': item['gt_class'],
            'error_seed_count': len(item['error_seeds']),
            'error_seeds': ','.join(map(str, sorted(item['error_seeds']))),
            'predictions': ';'.join(item['predictions']),
            'scores': ';'.join(item['scores']),
        })
    consistency_rows.sort(key=lambda r: (-int(r['error_seed_count']), r['image']))
    write_csv(OUT / 'accepted_error_consistency.csv', consistency_rows)

    tracked_name = 'broken263_jpg.rf.a4ccbe89856d3d89e4d9dd735c44fb49.jpg'
    tracked_rows = [
        {
            'seed': row['seed'],
            'image': row['image'],
            'gt_class': CLASS_NAMES[int(row['gt_class'])],
            'prediction': row['prediction_name'],
            'seg_score': row['seg_score'],
            'foreign_score': row['foreign_score'],
            'bird_score': row['bird_score'],
            'accepted_error': row['is_accepted_error'],
        }
        for row in all_fixed_details if row['image'] == tracked_name
    ]
    write_csv(OUT / 'tracked_broken263_across_seeds.csv', tracked_rows)

    metrics = [
        'normal_fpr', 'normal_false_alarms', 'false_broken', 'false_foreign', 'false_bird',
        'anomaly_coverage', 'selective_accuracy', 'accepted_errors', 'broken_recall',
        'foreign_recall', 'bird_recall', 'macro_recall', 'combined_automatic_accuracy',
    ]
    stability = {metric: summarize(fixed_results, metric) for metric in metrics}
    criteria = {
        'mean_normal_fpr_le_0_10': stability['normal_fpr']['mean'] <= 0.10,
        'all_seeds_broken_recall_ge_0_86': stability['broken_recall']['min'] >= 0.86,
        'all_seeds_foreign_recall_ge_0_8667': stability['foreign_recall']['min'] >= 0.8667 - 1e-6,
        'all_seeds_bird_recall_ge_0_9167': stability['bird_recall']['min'] >= 0.9167 - 1e-6,
        'mean_accepted_errors_le_0_5': stability['accepted_errors']['mean'] <= 0.5,
    }
    criteria['all_pass'] = all(criteria.values())
    report = {
        'experiment': 'Stage 7C three-seed full-system stability rewritten',
        'seeds': SEEDS,
        'fixed_data_and_base_weights': True,
        'primary_fixed_thresholds': FIXED,
        'validation_selected_results_secondary_only': True,
        'data_audit': audit,
        'weights': weight_rows,
        'per_seed_fixed_results': fixed_results,
        'per_seed_validation_selected_results': selected_results,
        'model_level_metrics': model_metric_rows,
        'stability_summary': stability,
        'accepted_error_consistency': consistency_rows,
        'tracked_broken263': tracked_rows,
        'success_criteria': criteria,
    }
    (OUT / 'stage7c_final_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    print('\n' + '=' * 116)
    print('Stage 7C 三随机种子独立测试结果（固定阈值B=0.30/F=0.25/N=0.25）')
    print('=' * 116)
    for row in fixed_results:
        print(
            f"seed{row['seed']} | FPR={row['normal_fpr']:.4f} FP={row['normal_false_alarms']} "
            f"FalseB={row['false_broken']} FalseF={row['false_foreign']} FalseN={row['false_bird']} | "
            f"Coverage={row['anomaly_coverage']:.4f} | Rb={row['broken_recall']:.4f} "
            f"Rf={row['foreign_recall']:.4f} Rn={row['bird_recall']:.4f} | "
            f"SelectiveAcc={row['selective_accuracy']:.4f} Errors={row['accepted_errors']} | "
            f"Combined={row['combined_automatic_accuracy']:.4f}"
        )

    print('\n' + '=' * 116)
    print('Stage 7C 稳定性汇总')
    print('=' * 116)
    for metric in metrics:
        s = stability[metric]
        print(f"{metric:<30} mean={s['mean']:.6f} | std={s['std']:.6f} | min={s['min']:.6f} | max={s['max']:.6f}")
    print('预设判定：')
    print(json.dumps(criteria, ensure_ascii=False, indent=2))

    print('\n' + '=' * 116)
    print('Stage 7C 自动接受错误定位')
    print('=' * 116)
    print(f'错误总次数：{len(accepted_errors_all)}')
    print(f'涉及独立图像：{len(consistency_rows)}')
    if consistency_rows:
        for row in consistency_rows:
            print(f"{row['image']} | GT={row['gt_class']} | seeds={row['error_seeds']} | {row['predictions']} | {row['scores']}")
    else:
        print('三个随机种子均无自动接受错误。')
    if tracked_rows:
        print('broken263跨种子：')
        for row in tracked_rows:
            print(
                f"seed{row['seed']} | PRED={row['prediction']} | B={float(row['seg_score']):.3f} "
                f"F={float(row['foreign_score']):.3f} N={float(row['bird_score']):.3f} | error={row['accepted_error']}"
            )

    print('\n需要查看的精确路径：')
    for path in [
        OUT / 'per_seed_fixed_test_results.csv',
        OUT / 'per_seed_validation_selected_test_results.csv',
        OUT / 'per_seed_model_level_metrics.csv',
        OUT / 'accepted_error_consistency.csv',
        OUT / 'tracked_broken263_across_seeds.csv',
        OUT / 'accepted_errors_all_seeds_montage.jpg',
        OUT / 'normal_false_alarms_all_seeds_montage.jpg',
        OUT / 'stage7c_final_report.json',
    ]:
        print(path if path.is_file() else f'[未生成] {path}')
    print(f'结果目录：{OUT}')


if __name__ == '__main__':
    main()
