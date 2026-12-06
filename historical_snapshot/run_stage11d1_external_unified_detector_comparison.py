from __future__ import annotations

import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO


VERSION = "stage11d1_v1_20260809"

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

STAGE9B2B = RUNS / "stage9b2b_matched_seed_system_ablation_evaluation_v2"
STAGE11B1 = RUNS / "stage11b1_unified_3class_detector_baseline"
STAGE11B2 = RUNS / "stage11b2_paired_statistics_and_efficiency"

DATA_YAML = STAGE11B1 / "dataset_unified_3class" / "data.yaml"
FIXED_MANIFEST = STAGE9B2B / "fixed_system_test_manifest.csv"
CONFUSION_COUNTS = STAGE9B2B / "confusion_counts_all_variants.csv"
A4_UNIFIED_EXISTING = STAGE11B2 / "paper_ready_a4_vs_unified_accuracy_efficiency.csv"

OUT = RUNS / "stage11d1_external_unified_detector_comparison"

SEEDS = [42, 43, 44]

DEVICE = os.getenv("DEVICE", "0")
WORKERS = int(os.getenv("WORKERS", "8"))

EPOCHS = int(os.getenv("EPOCHS", "25"))
PATIENCE = int(os.getenv("PATIENCE", "10"))
IMGSZ = int(os.getenv("IMGSZ", "960"))

YOLO11_BATCH = int(os.getenv("YOLO11_BATCH", "8"))
RTDETR_BATCH = int(os.getenv("RTDETR_BATCH", "4"))

PREDICT_BATCH = int(os.getenv("PREDICT_BATCH", "8"))
PREDICT_CONF = float(os.getenv("PREDICT_CONF", "0.001"))
PREDICT_IOU = float(os.getenv("PREDICT_IOU", "0.70"))

TAU_B = float(os.getenv("TAU_B", "0.30"))
TAU_F = float(os.getenv("TAU_F", "0.25"))
TAU_N = float(os.getenv("TAU_N", "0.25"))

BENCH_REPEATS = int(os.getenv("BENCH_REPEATS", "3"))
WARMUP_IMAGES = int(os.getenv("WARMUP_IMAGES", "8"))
REUSE_EXISTING = int(os.getenv("REUSE_EXISTING", "1"))

MODEL_SPECS = {
    "YOLO11m_3class": {
        "init": os.getenv("YOLO11_INIT", "yolo11m.pt"),
        "batch": YOLO11_BATCH,
    },
    "RTDETR_L_3class": {
        "init": os.getenv("RTDETR_INIT", "rtdetr-l.pt"),
        "batch": RTDETR_BATCH,
    },
}


def require(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def normalize_class(value: Any) -> str:
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "broken": "broken",
        "broken_strand": "broken",
        "brokenstrand": "broken",
        "strand": "broken",
        "断股": "broken",
        "foreign": "foreign",
        "foreign_object": "foreign",
        "foreignobject": "foreign",
        "异物": "foreign",
        "bird": "bird",
        "bird_nest": "bird",
        "birdnest": "bird",
        "nest": "bird",
        "鸟巢": "bird",
        "normal": "normal",
        "negative": "normal",
        "background": "normal",
        "none": "normal",
        "正常": "normal",
        "review": "review",
    }
    return mapping.get(text, text)


def clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def gt_mapping() -> dict[str, str]:
    require(CONFUSION_COUNTS)
    frame = pd.read_csv(CONFUSION_COUNTS)

    mapping: dict[str, str] = {}
    for _, row in frame[["gt", "gt_name"]].drop_duplicates().iterrows():
        key = str(row["gt"]).strip()
        value = normalize_class(row["gt_name"])

        if value not in {"broken", "foreign", "bird", "normal"}:
            raise RuntimeError(f"未知gt_name={row['gt_name']}")

        if key in mapping and mapping[key] != value:
            raise RuntimeError(f"gt={key}映射冲突")

        mapping[key] = value

    return mapping


def load_fixed() -> pd.DataFrame:
    require(FIXED_MANIFEST)
    fixed = pd.read_csv(FIXED_MANIFEST).copy()

    if len(fixed) != 201:
        raise RuntimeError(f"固定测试集应为201张，当前{len(fixed)}")

    mapping = gt_mapping()
    fixed["gt_key"] = fixed["gt"].astype(str).str.strip()
    fixed["gt_name"] = fixed["gt_key"].map(mapping)

    if fixed["gt_name"].isna().any():
        raise RuntimeError("固定测试集存在无法映射的GT")

    missing = [p for p in fixed["image_path"].astype(str) if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"固定测试集有{len(missing)}张图不存在")

    counts = fixed["gt_name"].value_counts().to_dict()
    if counts.get("normal", 0) != 115:
        raise RuntimeError(f"normal应为115，当前{counts.get('normal', 0)}")
    if sum(counts.get(k, 0) for k in ["broken", "foreign", "bird"]) != 86:
        raise RuntimeError(f"异常应为86，当前counts={counts}")

    return fixed


def training_dir(method: str, seed: int) -> Path:
    return OUT / "training" / method / f"seed_{seed}" / method


def best_weight(method: str, seed: int) -> Path:
    return training_dir(method, seed) / "weights" / "best.pt"


def train_one(method: str, seed: int) -> Path:
    spec = MODEL_SPECS[method]
    best = best_weight(method, seed)

    if best.is_file() and REUSE_EXISTING:
        print(f"复用模型：{method} seed={seed} -> {best}")
        return best.resolve()

    set_seed(seed)

    print("\n" + "=" * 118)
    print(f"训练 {method} | seed={seed}")
    print("=" * 118)
    print(f"init={spec['init']} | imgsz={IMGSZ} | batch={spec['batch']} | epochs={EPOCHS}")

    model = YOLO(spec["init"])

    model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        patience=PATIENCE,
        imgsz=IMGSZ,
        batch=spec["batch"],
        device=DEVICE,
        workers=WORKERS,
        seed=seed,
        deterministic=True,
        optimizer="auto",
        amp=True,
        cache=False,
        project=str(OUT / "training" / method / f"seed_{seed}"),
        name=method,
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    if not best.is_file():
        raise FileNotFoundError(best)

    del model
    clear_memory()
    return best.resolve()


def class_ids(model: YOLO) -> dict[str, int]:
    names = model.names
    if isinstance(names, list):
        names = {i: v for i, v in enumerate(names)}

    mapping = {}
    for class_id, class_name in names.items():
        name = normalize_class(class_name)
        if name in {"broken", "foreign", "bird"}:
            mapping[name] = int(class_id)

    if set(mapping) != {"broken", "foreign", "bird"}:
        raise RuntimeError(f"模型类别名异常：{model.names}")

    return mapping


def infer_fixed(
    method: str,
    seed: int,
    weight: Path,
    fixed: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    model = YOLO(str(weight))
    ids = class_ids(model)

    image_paths = fixed["image_path"].astype(str).tolist()

    _ = model.predict(
        source=image_paths[:1],
        imgsz=IMGSZ,
        batch=1,
        conf=PREDICT_CONF,
        iou=PREDICT_IOU,
        device=DEVICE,
        half=True,
        save=False,
        verbose=False,
    )

    cuda_sync()
    start = time.perf_counter()

    results = model.predict(
        source=image_paths,
        imgsz=IMGSZ,
        batch=PREDICT_BATCH,
        conf=PREDICT_CONF,
        iou=PREDICT_IOU,
        device=DEVICE,
        half=True,
        save=False,
        verbose=False,
        stream=True,
    )

    rows = []
    count = 0

    for index, result in enumerate(results):
        count += 1

        scores = {"broken": 0.0, "foreign": 0.0, "bird": 0.0}

        boxes = result.boxes
        if boxes is not None and len(boxes):
            conf = boxes.conf.detach().float().cpu().numpy()
            cls = boxes.cls.detach().long().cpu().numpy()

            for name, class_id in ids.items():
                mask = cls == class_id
                if mask.any():
                    scores[name] = float(conf[mask].max())

        thresholds = {
            "broken": TAU_B,
            "foreign": TAU_F,
            "bird": TAU_N,
        }

        eligible = [
            name
            for name in ["broken", "foreign", "bird"]
            if scores[name] >= thresholds[name]
        ]

        prediction = (
            max(eligible, key=lambda name: scores[name])
            if eligible
            else "review"
        )

        gt_name = fixed.iloc[index]["gt_name"]

        rows.append(
            {
                "method": method,
                "seed": seed,
                "image": fixed.iloc[index]["image"],
                "image_path": fixed.iloc[index]["image_path"],
                "type": fixed.iloc[index]["type"],
                "gt": fixed.iloc[index]["gt"],
                "gt_name": gt_name,
                "prediction_name": prediction,
                "broken_score": scores["broken"],
                "foreign_score": scores["foreign"],
                "bird_score": scores["bird"],
                "is_review": int(prediction == "review"),
                "is_accepted_error": int(
                    gt_name != "normal"
                    and prediction != "review"
                    and prediction != gt_name
                ),
                "is_normal_false_alarm": int(
                    gt_name == "normal"
                    and prediction != "review"
                ),
            }
        )

    cuda_sync()
    elapsed = time.perf_counter() - start

    if count != len(fixed):
        raise RuntimeError(f"{method} seed={seed}推理数量异常：{count}")

    params = int(sum(p.numel() for p in model.model.parameters()))

    try:
        from ultralytics.utils.torch_utils import get_flops

        gflops = float(get_flops(model.model, imgsz=IMGSZ))
    except Exception:
        gflops = math.nan

    info = {
        "method": method,
        "seed": seed,
        "parameters": params,
        "gflops": gflops,
        "wall_seconds": elapsed,
        "wall_ms_per_image": elapsed / len(fixed) * 1000.0,
        "throughput_images_per_s": len(fixed) / elapsed,
        "weight": str(weight),
    }

    del model
    clear_memory()

    return pd.DataFrame(rows), info


def system_metrics(pred: pd.DataFrame) -> dict[str, Any]:
    truth = pred["gt_name"].to_numpy(dtype=object)
    y = pred["prediction_name"].to_numpy(dtype=object)

    normal = truth == "normal"
    anomaly = ~normal

    anomaly_images = int(anomaly.sum())
    normal_images = int(normal.sum())

    accepted = anomaly & (y != "review")
    correct = accepted & (y == truth)

    anomaly_accepted = int(accepted.sum())
    anomaly_reviewed = anomaly_images - anomaly_accepted
    anomaly_correct = int(correct.sum())
    accepted_errors = anomaly_accepted - anomaly_correct

    recalls = {}
    for class_name in ["broken", "foreign", "bird"]:
        mask = truth == class_name
        recalls[class_name] = float(np.mean(y[mask] == class_name))

    normal_fp_mask = normal & (y != "review")
    normal_fp = int(normal_fp_mask.sum())

    return {
        "anomaly_images": anomaly_images,
        "normal_images": normal_images,
        "anomaly_accepted": anomaly_accepted,
        "anomaly_reviewed": anomaly_reviewed,
        "anomaly_correct": anomaly_correct,
        "accepted_errors": accepted_errors,
        "anomaly_coverage": anomaly_accepted / anomaly_images,
        "review_rate": anomaly_reviewed / anomaly_images,
        "selective_accuracy": (
            anomaly_correct / anomaly_accepted if anomaly_accepted else math.nan
        ),
        "selective_risk": (
            accepted_errors / anomaly_accepted if anomaly_accepted else math.nan
        ),
        "broken_recall": recalls["broken"],
        "foreign_recall": recalls["foreign"],
        "bird_recall": recalls["bird"],
        "macro_recall": float(np.mean(list(recalls.values()))),
        "normal_false_alarms": normal_fp,
        "normal_fpr": normal_fp / normal_images,
        "false_broken": int(np.sum(normal_fp_mask & (y == "broken"))),
        "false_foreign": int(np.sum(normal_fp_mask & (y == "foreign"))),
        "false_bird": int(np.sum(normal_fp_mask & (y == "bird"))),
        "combined_automatic_accuracy": (
            anomaly_correct + (normal_images - normal_fp)
        )
        / (anomaly_images + normal_images),
    }


def benchmark_model(
    method: str,
    seed: int,
    weight: Path,
    fixed: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    model = YOLO(str(weight))
    image_paths = fixed["image_path"].astype(str).tolist()

    warm = image_paths[: max(1, min(WARMUP_IMAGES, len(image_paths)))]

    for _ in range(2):
        results = model.predict(
            source=warm,
            imgsz=IMGSZ,
            batch=min(PREDICT_BATCH, len(warm)),
            conf=PREDICT_CONF,
            iou=PREDICT_IOU,
            device=DEVICE,
            half=True,
            save=False,
            verbose=False,
            stream=True,
        )
        for _ in results:
            pass

    cuda_sync()

    params = int(sum(p.numel() for p in model.model.parameters()))

    try:
        from ultralytics.utils.torch_utils import get_flops

        gflops = float(get_flops(model.model, imgsz=IMGSZ))
    except Exception:
        gflops = math.nan

    repeat_rows = []

    for repeat in range(1, BENCH_REPEATS + 1):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        cuda_sync()
        start = time.perf_counter()

        results = model.predict(
            source=image_paths,
            imgsz=IMGSZ,
            batch=PREDICT_BATCH,
            conf=PREDICT_CONF,
            iou=PREDICT_IOU,
            device=DEVICE,
            half=True,
            save=False,
            verbose=False,
            stream=True,
        )
        for _ in results:
            pass

        cuda_sync()
        elapsed = time.perf_counter() - start

        repeat_rows.append(
            {
                "method": method,
                "seed": seed,
                "repeat": repeat,
                "images": len(image_paths),
                "imgsz": IMGSZ,
                "batch": PREDICT_BATCH,
                "latency_ms_per_image": elapsed / len(image_paths) * 1000.0,
                "throughput_images_per_s": len(image_paths) / elapsed,
                "peak_cuda_memory_mib": (
                    torch.cuda.max_memory_allocated() / (1024 ** 2)
                    if torch.cuda.is_available()
                    else math.nan
                ),
                "parameters": params,
                "gflops": gflops,
            }
        )

    repeats = pd.DataFrame(repeat_rows)

    summary = {
        "method": method,
        "seed": seed,
        "parameters": params,
        "gflops": gflops,
        "latency_ms_per_image_mean": float(
            repeats["latency_ms_per_image"].mean()
        ),
        "latency_ms_per_image_std": float(
            repeats["latency_ms_per_image"].std(ddof=1)
        ),
        "throughput_images_per_s_mean": float(
            repeats["throughput_images_per_s"].mean()
        ),
        "peak_cuda_memory_mib_max": float(
            repeats["peak_cuda_memory_mib"].max()
        ),
    }

    del model
    clear_memory()

    return repeats, summary


def aggregate_metrics(per_seed: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "anomaly_coverage",
        "selective_accuracy",
        "accepted_errors",
        "broken_recall",
        "foreign_recall",
        "bird_recall",
        "macro_recall",
        "normal_fpr",
        "combined_automatic_accuracy",
    ]

    rows = []

    for method, group in per_seed.groupby("method"):
        row: dict[str, Any] = {
            "method": method,
            "n_seeds": group["seed"].nunique(),
        }
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1))
        rows.append(row)

    return pd.DataFrame(rows)


def aggregate_benchmark(per_seed: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "parameters",
        "gflops",
        "latency_ms_per_image_mean",
        "throughput_images_per_s_mean",
        "peak_cuda_memory_mib_max",
    ]

    rows = []

    for method, group in per_seed.groupby("method"):
        row: dict[str, Any] = {
            "method": method,
            "n_seeds": group["seed"].nunique(),
        }
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1))
        rows.append(row)

    return pd.DataFrame(rows)


def existing_reference_rows() -> pd.DataFrame:
    require(A4_UNIFIED_EXISTING)
    ref = pd.read_csv(A4_UNIFIED_EXISTING).copy()

    ref = ref[
        ref["method"].isin(
            ["A4", "Unified-YOLOv8m-3class"]
        )
    ].copy()

    rows = []
    for _, row in ref.iterrows():
        rows.append(
            {
                "method": row["method"],
                "anomaly_coverage_mean": row["coverage_mean"],
                "selective_accuracy_mean": row["selective_accuracy_mean"],
                "accepted_errors_mean": row["accepted_errors_mean"],
                "broken_recall_mean": row["broken_recall_mean"],
                "foreign_recall_mean": row["foreign_recall_mean"],
                "bird_recall_mean": row["bird_recall_mean"],
                "normal_fpr_mean": row["normal_fpr_mean"],
                "combined_automatic_accuracy_mean": row[
                    "combined_accuracy_mean"
                ],
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 118)
    print("Stage 11D-1 外部统一检测器对比：YOLO11m + RT-DETR-L")
    print("=" * 118)
    print(f"脚本版本：{VERSION}")
    print(f"数据：{DATA_YAML}")
    print(f"种子：{SEEDS}")
    print(
        f"固定决策阈值：B={TAU_B}, F={TAU_F}, N={TAU_N}; "
        "通过阈值后raw max；无类别通过则review。"
    )
    print(
        "说明：继续使用Stage11B-1已锁定的统一三类数据集；"
        "固定201张仅用于最终测试，不参与训练和调参。"
    )

    require(DATA_YAML)
    fixed = load_fixed()

    all_predictions = []
    metric_rows = []
    bench_repeat_frames = []
    bench_seed_rows = []
    weight_rows = []

    for method in MODEL_SPECS:
        for seed in SEEDS:
            weight = train_one(method, seed)

            weight_rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "weight": str(weight),
                    "model_init": MODEL_SPECS[method]["init"],
                    "train_batch": MODEL_SPECS[method]["batch"],
                    "epochs": EPOCHS,
                    "imgsz": IMGSZ,
                }
            )

            print("\n" + "-" * 118)
            print(f"固定201测试：{method} seed={seed}")
            print("-" * 118)

            pred, quick_info = infer_fixed(
                method,
                seed,
                weight,
                fixed,
            )
            metrics = system_metrics(pred)
            metrics["method"] = method
            metrics["seed"] = seed
            metrics["weight"] = str(weight)

            all_predictions.append(pred)
            metric_rows.append(metrics)

            print(
                f"Coverage={metrics['anomaly_coverage']:.6f} | "
                f"SelAcc={metrics['selective_accuracy']:.6f} | "
                f"AcceptedErrors={metrics['accepted_errors']} | "
                f"Rb={metrics['broken_recall']:.6f} | "
                f"Rf={metrics['foreign_recall']:.6f} | "
                f"Rn={metrics['bird_recall']:.6f} | "
                f"FPR={metrics['normal_fpr']:.6f} | "
                f"Combined={metrics['combined_automatic_accuracy']:.6f}"
            )

            repeats, bench = benchmark_model(
                method,
                seed,
                weight,
                fixed,
            )
            bench_repeat_frames.append(repeats)
            bench_seed_rows.append(bench)

    predictions = pd.concat(all_predictions, ignore_index=True)
    per_seed = pd.DataFrame(metric_rows).sort_values(["method", "seed"])
    summary = aggregate_metrics(per_seed)

    bench_repeats = pd.concat(bench_repeat_frames, ignore_index=True)
    bench_seed = pd.DataFrame(bench_seed_rows).sort_values(["method", "seed"])
    bench_summary = aggregate_benchmark(bench_seed)

    predictions.to_csv(
        OUT / "external_unified_fixed201_per_image_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    per_seed.to_csv(
        OUT / "external_unified_per_seed_system_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary.to_csv(
        OUT / "external_unified_summary_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )
    bench_repeats.to_csv(
        OUT / "external_unified_benchmark_repeat_level.csv",
        index=False,
        encoding="utf-8-sig",
    )
    bench_seed.to_csv(
        OUT / "external_unified_benchmark_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )
    bench_summary.to_csv(
        OUT / "external_unified_benchmark_summary_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(weight_rows).to_csv(
        OUT / "external_unified_weight_manifest.csv",
        index=False,
        encoding="utf-8-sig",
    )

    reference = existing_reference_rows()
    comparison = pd.concat(
        [
            reference,
            summary[
                [
                    "method",
                    "anomaly_coverage_mean",
                    "selective_accuracy_mean",
                    "accepted_errors_mean",
                    "broken_recall_mean",
                    "foreign_recall_mean",
                    "bird_recall_mean",
                    "normal_fpr_mean",
                    "combined_automatic_accuracy_mean",
                ]
            ],
        ],
        ignore_index=True,
    )

    comparison.to_csv(
        OUT / "paper_ready_a4_vs_unified_detectors.csv",
        index=False,
        encoding="utf-8-sig",
    )

    report = {
        "version": VERSION,
        "models": MODEL_SPECS,
        "seeds": SEEDS,
        "epochs": EPOCHS,
        "imgsz": IMGSZ,
        "thresholds": {
            "broken": TAU_B,
            "foreign": TAU_F,
            "bird": TAU_N,
        },
        "decision_rule": (
            "raw maximum among classes passing fixed class-specific thresholds; "
            "otherwise review"
        ),
        "fixed_test_used_for_training_or_tuning": False,
        "summary": summary.to_dict(orient="records"),
        "benchmark_summary": bench_summary.to_dict(orient="records"),
        "comparison": comparison.to_dict(orient="records"),
    }
    write_json(OUT / "stage11d1_report.json", report)

    print("\n" + "=" * 118)
    print("Stage 11D-1 三种子汇总")
    print("=" * 118)
    print(summary.to_string(index=False))

    print("\n" + "=" * 118)
    print("A4 vs 统一检测器对比")
    print("=" * 118)
    print(comparison.to_string(index=False))

    print("\n" + "=" * 118)
    print("外部统一检测器效率")
    print("=" * 118)
    print(bench_summary.to_string(index=False))

    print("\n结果目录：", OUT)


if __name__ == "__main__":
    main()
