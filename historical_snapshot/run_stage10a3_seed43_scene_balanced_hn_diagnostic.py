from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from ultralytics import YOLO


ROOT = Path('/root/autodl-tmp')
RUNS = ROOT / 'runs'
CONTROL_ROOT = RUNS / 'stage10a05_controlled_hn_datasets'
STAGE10A1 = RUNS / 'stage10a1_seed44_controlled_hn_screening'
STAGE10A2 = RUNS / 'stage10a2_three_seed_c0_vs_c1_confirmation'
BASELINE_ROOT = RUNS / 'stage9b2a_matched_seed_pre_hn_baseline_training_v2'
CLEAN_NORMAL_CSV = (
    RUNS
    / 'stage10a025_hn_duplicate_overlap_and_control_feasibility_audit'
    / 'clean_development_pool.csv'
)
C0_ROOT = CONTROL_ROOT / 'C0_random_negative_exposure_control'
C0_PLAN = C0_ROOT / 'train_exposure_plan.csv'
UNIQUE_HN_CSV = CONTROL_ROOT / 'unique_hard_negatives_63.csv'
OUT = RUNS / 'stage10a3_seed43_scene_balanced_hn_diagnostic'

SEED = int(os.getenv('SEED', '43'))
SELECTION_SEED = int(os.getenv('SELECTION_SEED', '20260803'))
DEVICE = os.getenv('DEVICE', '0')
WORKERS = int(os.getenv('WORKERS', '8'))
PREDICT_CONF = float(os.getenv('PREDICT_CONF', '0.001'))
PREDICT_IOU = float(os.getenv('PREDICT_IOU', '0.70'))
DECISION_THRESHOLD = float(os.getenv('DECISION_THRESHOLD', '0.30'))
BOOTSTRAP_REPS = int(os.getenv('BOOTSTRAP_REPS', '50000'))
VERSION = 'stage10a3_v1_20260803'

VARIANTS = ['R33_random_hn_subset', 'SB33_one_hn_per_scene']


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open('r', encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.unlink(missing_ok=True)
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def write_yaml(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(value, allow_unicode=True, sort_keys=False),
        encoding='utf-8',
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as file:
        while True:
            block = file.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def scene_key(filename: str) -> str:
    stem = Path(filename).stem
    for pattern in [
        r'^hardneg_patch_\d+_(.+?)_x\d+_y\d+$',
        r'^(.+?)_x\d+_y\d+$',
    ]:
        match = re.match(pattern, stem)
        if match:
            return match.group(1).lower()
    match = re.search(r'(\d{10,}-ganta)', stem, flags=re.IGNORECASE)
    return match.group(1).lower() if match else stem.lower()


def label_path(image_path: Path) -> Path | None:
    parts = list(image_path.parts)
    candidates: list[Path] = []
    for index, part in enumerate(parts):
        if part.lower() == 'images':
            label_parts = parts.copy()
            label_parts[index] = 'labels'
            candidates.append(Path(*label_parts).with_suffix('.txt'))
    candidates.append(
        image_path.parent.parent
        / 'labels'
        / image_path.parent.name
        / f'{image_path.stem}.txt'
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def label_info(image_path: Path) -> tuple[int, int]:
    path = label_path(image_path)
    if path is None:
        return 0, 0
    valid = [
        line.strip()
        for line in path.read_text(encoding='utf-8', errors='ignore').splitlines()
        if line.strip() and len(line.split()) >= 5
    ]
    return int(bool(valid)), len(valid)


def symlink_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    destination.symlink_to(source.resolve())


def create_label(source_image: Path, destination_label: Path) -> None:
    destination_label.parent.mkdir(parents=True, exist_ok=True)
    source_label = label_path(source_image)
    if source_label is None:
        destination_label.write_text('', encoding='utf-8')
        return
    content = source_label.read_text(encoding='utf-8', errors='ignore')
    if content.strip():
        symlink_file(source_label, destination_label)
    else:
        destination_label.write_text('', encoding='utf-8')


def baseline_weight() -> Path:
    path = (
        BASELINE_ROOT
        / f'seed_{SEED}'
        / 'seg_training'
        / f'baseline_seg_seed{SEED}'
        / 'weights'
        / 'best.pt'
    )
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def existing_weight(variant: str) -> Path:
    path = (
        STAGE10A2
        / 'training'
        / f'seed_{SEED}'
        / variant
        / 'weights'
        / 'best.pt'
    )
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def shared_args() -> dict[str, Any]:
    path = STAGE10A1 / 'shared_training_args.json'
    if not path.is_file():
        raise FileNotFoundError(path)
    args = json.loads(path.read_text(encoding='utf-8'))
    args.update({
        'device': DEVICE,
        'workers': WORKERS,
        'seed': SEED,
        'deterministic': True,
        'exist_ok': True,
        'plots': True,
        'verbose': True,
        'resume': False,
    })
    return args


def load_selection_inputs() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    plan = read_csv(C0_PLAN)
    base = [row for row in plan if row['role'] == 'base_unique']
    ordinary = [
        row for row in plan
        if row['role'] == 'ordinary_negative_reexposure'
    ]
    if len(base) != 429 or len(ordinary) != 83:
        raise RuntimeError(
            f'C0训练组成不一致：base={len(base)}, ordinary={len(ordinary)}'
        )

    hn_rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for row in read_csv(UNIQUE_HN_CSV):
        path = Path(row['image_path']).resolve()
        file_hash = sha256(path)
        if file_hash in seen_hashes:
            raise RuntimeError(f'HN清单重复：{path}')
        seen_hashes.add(file_hash)
        hn_rows.append({
            'image_path': str(path),
            'image': path.name,
            'sha256': file_hash,
            'scene_key': scene_key(path.name),
        })
    if len(hn_rows) != 63 or len({r['scene_key'] for r in hn_rows}) != 33:
        raise RuntimeError('唯一HN必须为63张、33个场景')
    return base, ordinary, hn_rows


def choose_subsets(
    ordinary: list[dict[str, Any]],
    hn_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rng_ordinary = random.Random(SELECTION_SEED)
    ordinary_50 = rng_ordinary.sample(ordinary, 50)

    rng_random = random.Random(SELECTION_SEED + 1)
    random_33 = rng_random.sample(hn_rows, 33)

    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in hn_rows:
        by_scene[row['scene_key']].append(row)
    rng_scene = random.Random(SELECTION_SEED + 2)
    scene_33 = [
        rng_scene.choice(sorted(items, key=lambda x: x['image']))
        for _, items in sorted(by_scene.items())
    ]
    if len(scene_33) != 33:
        raise RuntimeError('场景均衡HN必须恰好33张')
    return ordinary_50, random_33, scene_33


def source_path(row: dict[str, Any]) -> Path:
    value = row.get('source_image_path') or row.get('image_path')
    if not value:
        raise KeyError('记录缺少图像路径')
    path = Path(value).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def build_dataset(
    variant: str,
    base: list[dict[str, Any]],
    ordinary_50: list[dict[str, Any]],
    hn_33: list[dict[str, Any]],
) -> Path:
    root = OUT / 'datasets' / variant
    plan: list[tuple[Path, str]] = []
    plan.extend((source_path(row), 'base_unique') for row in base)
    plan.extend((source_path(row), 'selected_unique_hn') for row in hn_33)
    plan.extend((source_path(row), 'ordinary_negative_reexposure') for row in ordinary_50)

    if len(plan) != 512:
        raise RuntimeError(f'{variant}训练记录不是512')

    manifest: list[dict[str, Any]] = []
    for index, (source, role) in enumerate(plan, start=1):
        filename = f'train_{role}_{index:04d}_{source.stem}{source.suffix.lower()}'
        destination_image = root / 'images' / 'train' / filename
        destination_label = root / 'labels' / 'train' / f'{Path(filename).stem}.txt'
        symlink_file(source, destination_image)
        create_label(source, destination_label)
        is_positive, instances = label_info(source)
        manifest.append({
            'variant': variant,
            'role': role,
            'source_image_path': str(source),
            'source_image': source.name,
            'source_sha256': sha256(source),
            'source_scene_key': scene_key(source.name),
            'is_positive': is_positive,
            'instance_count': instances,
            'destination_image_path': str(destination_image),
            'destination_label_path': str(destination_label),
        })

    positive = sum(int(row['is_positive']) for row in manifest)
    hn_manifest = [row for row in manifest if row['role'] == 'selected_unique_hn']
    if positive != 280 or len(hn_manifest) != 33:
        raise RuntimeError(f'{variant}正样本或HN数量不一致')

    data_yaml = {
        'path': str(root),
        'train': 'images/train',
        'val': str((C0_ROOT / 'images' / 'val').resolve()),
        'names': {0: 'broken_strand'},
        'nc': 1,
    }
    write_yaml(root / 'data.yaml', data_yaml)
    write_csv(root / 'train_manifest.csv', manifest)
    write_json(root / 'composition.json', {
        'variant': variant,
        'train_records': len(manifest),
        'unique_sources': len({r['source_sha256'] for r in manifest}),
        'positive_records': positive,
        'negative_records': len(manifest) - positive,
        'hn_records': len(hn_manifest),
        'hn_unique_sources': len({r['source_sha256'] for r in hn_manifest}),
        'hn_unique_scenes': len({r['source_scene_key'] for r in hn_manifest}),
        'ordinary_repeat_records': sum(r['role'] == 'ordinary_negative_reexposure' for r in manifest),
    })
    return root / 'data.yaml'


def train_variant(variant: str, data_yaml: Path, args: dict[str, Any]) -> Path:
    set_seed(SEED)
    model = YOLO(str(baseline_weight()))
    kwargs = dict(args)
    kwargs.update({
        'data': str(data_yaml),
        'project': str(OUT / 'training'),
        'name': variant,
        'seed': SEED,
    })
    model.train(**kwargs)
    best = OUT / 'training' / variant / 'weights' / 'best.pt'
    if not best.is_file():
        raise FileNotFoundError(best)
    del model
    clear_memory()
    return best.resolve()


def metric_value(metrics: Any, task: str, attribute: str) -> float:
    component = getattr(metrics, task, None)
    if component is None:
        return float('nan')
    value = getattr(component, attribute, None)
    return float(value) if value is not None else float('nan')


def evaluate_val(weight: Path, data_yaml: Path, args: dict[str, Any]) -> dict[str, float]:
    model = YOLO(str(weight))
    metrics = model.val(
        data=str(data_yaml),
        split='val',
        imgsz=int(args['imgsz']),
        batch=int(args['batch']),
        device=DEVICE,
        workers=WORKERS,
        conf=0.001,
        iou=PREDICT_IOU,
        plots=False,
        save_json=False,
        verbose=False,
    )
    output = {
        'mask_precision': metric_value(metrics, 'seg', 'mp'),
        'mask_recall': metric_value(metrics, 'seg', 'mr'),
        'mask_map50': metric_value(metrics, 'seg', 'map50'),
        'mask_map50_95': metric_value(metrics, 'seg', 'map'),
    }
    del model
    clear_memory()
    return output


def predict_scores(weight: Path, paths: list[str], args: dict[str, Any]) -> list[float]:
    model = YOLO(str(weight))
    results = model.predict(
        source=paths,
        imgsz=int(args['imgsz']),
        batch=int(args['batch']),
        conf=PREDICT_CONF,
        iou=PREDICT_IOU,
        device=DEVICE,
        half=True,
        save=False,
        verbose=False,
        stream=True,
    )
    scores: list[float] = []
    for result in results:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            scores.append(0.0)
        else:
            scores.append(float(boxes.conf.detach().float().cpu().numpy().max()))
    if len(scores) != len(paths):
        raise RuntimeError('预测数量与输入不一致')
    del model
    clear_memory()
    return scores


def evaluate_clean(weight: Path, args: dict[str, Any], variant: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = sorted(read_csv(CLEAN_NORMAL_CSV), key=lambda row: row['image_path'])
    if len(rows) != 53:
        raise RuntimeError(f'清洁正常开发集应为53张，当前为{len(rows)}')
    scores = predict_scores(weight, [row['image_path'] for row in rows], args)
    details: list[dict[str, Any]] = []
    for row, score in zip(rows, scores):
        details.append({
            'variant': variant,
            'image': row['image'],
            'image_path': row['image_path'],
            'scene_key': row['scene_key'],
            'baseline_difficulty_band': row['difficulty_band'],
            'evaluated_max_score': score,
            'false_positive_at_030': int(score >= DECISION_THRESHOLD),
        })
    array = np.asarray(scores, dtype=float)
    return {
        'clean_fp_count': int(np.sum(array >= DECISION_THRESHOLD)),
        'clean_fpr': float(np.mean(array >= DECISION_THRESHOLD)),
        'clean_mean_score': float(array.mean()),
        'clean_median_score': float(np.median(array)),
        'clean_p95_score': float(np.quantile(array, 0.95)),
        'clean_max_score': float(array.max()),
    }, details


def evaluate_val_image_recall(weight: Path, args: dict[str, Any]) -> float:
    manifest = read_csv(C0_ROOT / 'dataset_manifest.csv')
    positives = [
        row for row in manifest
        if row['split'] == 'val' and int(row['is_positive']) == 1
    ]
    paths = [row['destination_image_path'] for row in positives]
    scores = predict_scores(weight, paths, args)
    return float(np.mean(np.asarray(scores) >= DECISION_THRESHOLD))


def exact_mcnemar_p(resolved: int, introduced: int) -> float:
    n = resolved + introduced
    if n == 0:
        return 1.0
    lower = min(resolved, introduced)
    probability = sum(math.comb(n, k) for k in range(lower + 1)) / (2 ** n)
    return min(1.0, 2.0 * probability)


def paired_comparison(
    left_name: str,
    right_name: str,
    score_rows: list[dict[str, Any]],
    seed: int,
) -> dict[str, Any]:
    left = {row['image_path']: row for row in score_rows if row['variant'] == left_name}
    right = {row['image_path']: row for row in score_rows if row['variant'] == right_name}
    if set(left) != set(right):
        raise RuntimeError('配对图像集合不一致')
    paths = sorted(left)
    a = np.asarray([float(left[p]['evaluated_max_score']) for p in paths])
    b = np.asarray([float(right[p]['evaluated_max_score']) for p in paths])
    fp_a = a >= DECISION_THRESHOLD
    fp_b = b >= DECISION_THRESHOLD
    resolved = int(np.sum(fp_a & ~fp_b))
    introduced = int(np.sum(~fp_a & fp_b))
    differences = b - a
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(BOOTSTRAP_REPS, dtype=float)
    for index in range(BOOTSTRAP_REPS):
        sampled = rng.integers(0, len(paths), size=len(paths))
        bootstrap[index] = float(differences[sampled].mean())
    return {
        'left_variant': left_name,
        'right_variant': right_name,
        'left_fp': int(fp_a.sum()),
        'right_fp': int(fp_b.sum()),
        'resolved_fp': resolved,
        'introduced_fp': introduced,
        'mcnemar_exact_p': exact_mcnemar_p(resolved, introduced),
        'mean_score_delta_right_minus_left': float(differences.mean()),
        'ci95_low': float(np.quantile(bootstrap, 0.025)),
        'ci95_high': float(np.quantile(bootstrap, 0.975)),
    }


def main() -> None:
    print('=' * 118)
    print('Stage 10A-3 seed43场景均衡HN诊断')
    print('=' * 118)
    print(f'脚本版本：{VERSION}')
    print(f'训练种子：{SEED}')
    print(f'选择种子：{SELECTION_SEED}')
    print('固定62张分割测试集与201张系统测试集：均不使用')
    print('主对照：R33随机33张HN vs SB33每个源场景1张HN。')
    print('两组HN数量、普通负样本曝光、总训练记录和验证集完全一致。')

    required = [
        C0_PLAN,
        UNIQUE_HN_CSV,
        CLEAN_NORMAL_CSV,
        STAGE10A1 / 'shared_training_args.json',
        baseline_weight(),
        existing_weight('C0_random_negative_exposure_control'),
        existing_weight('C1_unique_hn_exposure_matched'),
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)

    base, ordinary, hn_rows = load_selection_inputs()
    ordinary_50, random_33, scene_33 = choose_subsets(ordinary, hn_rows)
    write_csv(OUT / 'selected_random_hn_33.csv', random_33)
    write_csv(OUT / 'selected_scene_balanced_hn_33.csv', scene_33)
    write_csv(OUT / 'shared_ordinary_repeats_50.csv', ordinary_50)

    dataset_paths = {
        'R33_random_hn_subset': build_dataset(
            'R33_random_hn_subset', base, ordinary_50, random_33
        ),
        'SB33_one_hn_per_scene': build_dataset(
            'SB33_one_hn_per_scene', base, ordinary_50, scene_33
        ),
    }

    compositions = {
        variant: json.loads(
            (path.parent / 'composition.json').read_text(encoding='utf-8')
        )
        for variant, path in dataset_paths.items()
    }
    r33 = compositions['R33_random_hn_subset']
    sb33 = compositions['SB33_one_hn_per_scene']
    strict_checks = {
        'train_records_equal': r33['train_records'] == sb33['train_records'] == 512,
        'unique_sources_equal': r33['unique_sources'] == sb33['unique_sources'],
        'positive_records_equal': r33['positive_records'] == sb33['positive_records'] == 280,
        'negative_records_equal': r33['negative_records'] == sb33['negative_records'] == 232,
        'hn_records_equal': r33['hn_records'] == sb33['hn_records'] == 33,
        'hn_unique_sources_equal': r33['hn_unique_sources'] == sb33['hn_unique_sources'] == 33,
        'ordinary_repeats_equal': r33['ordinary_repeat_records'] == sb33['ordinary_repeat_records'] == 50,
        'sb33_has_33_scenes': sb33['hn_unique_scenes'] == 33,
    }
    write_json(OUT / 'strict_dataset_checks.json', strict_checks)
    if not all(strict_checks.values()):
        raise RuntimeError('数据集严格匹配检查未全部通过')

    print('\n' + '=' * 118)
    print('Stage 10A-3 数据集组成')
    print('=' * 118)
    for variant, row in compositions.items():
        print(
            f"{variant} | train={row['train_records']} | "
            f"positive={row['positive_records']} | negative={row['negative_records']} | "
            f"HN={row['hn_records']} | HN_scenes={row['hn_unique_scenes']} | "
            f"ordinary_repeat={row['ordinary_repeat_records']}"
        )

    args = shared_args()
    write_json(OUT / 'shared_training_args.json', args)
    trained_weights: dict[str, Path] = {}
    for variant in VARIANTS:
        print('\n' + '=' * 118)
        print(f'训练：{variant}')
        print('=' * 118)
        trained_weights[variant] = train_variant(variant, dataset_paths[variant], args)
        print('best.pt：', trained_weights[variant])

    weights = {
        'B0_pre_hn_baseline_reference': baseline_weight(),
        'C0_random_negative_exposure_control': existing_weight('C0_random_negative_exposure_control'),
        'C1_unique_hn_exposure_matched': existing_weight('C1_unique_hn_exposure_matched'),
        **trained_weights,
    }

    model_rows: list[dict[str, Any]] = []
    clean_rows: list[dict[str, Any]] = []
    common_yaml = dataset_paths['SB33_one_hn_per_scene']
    for variant, weight in weights.items():
        data_yaml = dataset_paths.get(variant, common_yaml)
        val_metrics = evaluate_val(weight, data_yaml, args)
        clean_metrics, details = evaluate_clean(weight, args, variant)
        image_recall = evaluate_val_image_recall(weight, args)
        row = {
            'variant': variant,
            'weight': str(weight),
            **val_metrics,
            'val_image_recall_at_030': image_recall,
            **clean_metrics,
        }
        model_rows.append(row)
        clean_rows.extend(details)

    pairs = [
        ('R33_random_hn_subset', 'SB33_one_hn_per_scene'),
        ('C0_random_negative_exposure_control', 'R33_random_hn_subset'),
        ('C0_random_negative_exposure_control', 'SB33_one_hn_per_scene'),
        ('C1_unique_hn_exposure_matched', 'SB33_one_hn_per_scene'),
        ('B0_pre_hn_baseline_reference', 'SB33_one_hn_per_scene'),
    ]
    paired_rows = [
        paired_comparison(left, right, clean_rows, SELECTION_SEED + index)
        for index, (left, right) in enumerate(pairs, start=1)
    ]

    by_variant = {row['variant']: row for row in model_rows}
    random_row = by_variant['R33_random_hn_subset']
    scene_row = by_variant['SB33_one_hn_per_scene']
    primary = paired_rows[0]
    gate = {
        'pass_scene_balance_diagnostic_gate': bool(
            scene_row['clean_fpr'] <= random_row['clean_fpr']
            and scene_row['clean_mean_score'] < random_row['clean_mean_score']
            and scene_row['val_image_recall_at_030'] >= random_row['val_image_recall_at_030']
            and scene_row['mask_recall'] - random_row['mask_recall'] >= -0.01
            and scene_row['mask_map50_95'] - random_row['mask_map50_95'] >= -0.01
            and primary['introduced_fp'] <= primary['resolved_fp']
        ),
        'clean_fpr_delta_SB33_minus_R33': scene_row['clean_fpr'] - random_row['clean_fpr'],
        'clean_mean_score_delta_SB33_minus_R33': scene_row['clean_mean_score'] - random_row['clean_mean_score'],
        'val_image_recall_delta_SB33_minus_R33': scene_row['val_image_recall_at_030'] - random_row['val_image_recall_at_030'],
        'mask_recall_delta_SB33_minus_R33': scene_row['mask_recall'] - random_row['mask_recall'],
        'mask_map50_95_delta_SB33_minus_R33': scene_row['mask_map50_95'] - random_row['mask_map50_95'],
        'resolved_fp': primary['resolved_fp'],
        'introduced_fp': primary['introduced_fp'],
        'meaning': '通过仅支持seed43的场景多样性假设；不代表课程学习方法已经成立。',
    }

    write_csv(OUT / 'seed43_model_metrics.csv', model_rows)
    write_csv(OUT / 'clean_normal_image_scores.csv', clean_rows)
    write_csv(OUT / 'paired_clean_normal_comparisons.csv', paired_rows)
    write_json(OUT / 'scene_balance_diagnostic_gate.json', gate)
    write_json(OUT / 'stage10a3_seed43_report.json', {
        'experiment': 'Stage 10A-3 seed43 scene-balanced HN diagnostic',
        'script_version': VERSION,
        'fixed_test_used': False,
        'design': compositions,
        'strict_checks': strict_checks,
        'model_metrics': model_rows,
        'paired_results': paired_rows,
        'gate': gate,
    })

    print('\n' + '=' * 118)
    print('Stage 10A-3 seed43模型结果')
    print('=' * 118)
    for row in model_rows:
        print(
            f"{row['variant']} | mask_P={row['mask_precision']:.6f} | "
            f"mask_R={row['mask_recall']:.6f} | mask_mAP50-95={row['mask_map50_95']:.6f} | "
            f"val_img_R@030={row['val_image_recall_at_030']:.6f} | "
            f"clean_FP={row['clean_fp_count']}/53 | clean_FPR={row['clean_fpr']:.6f} | "
            f"clean_mean={row['clean_mean_score']:.6f} | clean_p95={row['clean_p95_score']:.6f}"
        )

    print('\n' + '=' * 118)
    print('Stage 10A-3 清洁正常池配对比较')
    print('=' * 118)
    for row in paired_rows:
        print(
            f"{row['left_variant']} -> {row['right_variant']} | "
            f"FP {row['left_fp']} -> {row['right_fp']} | "
            f"resolved={row['resolved_fp']} | introduced={row['introduced_fp']} | "
            f"McNemar_p={row['mcnemar_exact_p']:.6f} | "
            f"mean_score_delta={row['mean_score_delta_right_minus_left']:.6f} | "
            f"CI95=[{row['ci95_low']:.6f}, {row['ci95_high']:.6f}]"
        )

    print('\n' + '=' * 118)
    print('Stage 10A-3 场景均衡诊断门槛')
    print('=' * 118)
    for key, value in gate.items():
        print(f'{key}={value}')

    print('\n结果目录：', OUT)
    print(OUT / 'seed43_model_metrics.csv')
    print(OUT / 'paired_clean_normal_comparisons.csv')
    print(OUT / 'scene_balance_diagnostic_gate.json')
    print(OUT / 'stage10a3_seed43_report.json')


if __name__ == '__main__':
    main()
