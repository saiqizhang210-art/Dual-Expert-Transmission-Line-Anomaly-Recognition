from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO


VERSION = "stage11d2_homogeneous_dual_detector_v1_20260809"

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

STAGE9B2B = RUNS / "stage9b2b_matched_seed_system_ablation_evaluation_v2"
STAGE11A2 = RUNS / "stage11a2_reinference_risk_coverage"

WEIGHT_MANIFEST = STAGE9B2B / "matched_seed_weight_manifest.csv"
FIXED_MANIFEST = STAGE9B2B / "fixed_system_test_manifest.csv"
CONFUSION_COUNTS = STAGE9B2B / "confusion_counts_all_variants.csv"
A4_BASE_POLICY = STAGE11A2 / "base_policy_per_image_predictions.csv"
ABLATION_SUMMARY = STAGE9B2B / "matched_ablation_summary_mean_std.csv"

OUT = RUNS / "stage11d2_homogeneous_dual_detector_comparison"

SEEDS = [42, 43, 44]

DEVICE = os.getenv("DEVICE", "0")
WORKERS = int(os.getenv("WORKERS", "8"))

BROKEN_DET_INIT = os.getenv("BROKEN_DET_INIT", "yolov8s.pt")
BROKEN_IMGSZ = int(os.getenv("BROKEN_IMGSZ", "640"))
FOREIGN_BIRD_IMGSZ = int(os.getenv("FOREIGN_BIRD_IMGSZ", "960"))

TRAIN_BATCH_OVERRIDE = int(os.getenv("TRAIN_BATCH", "0"))
EPOCHS_OVERRIDE = int(os.getenv("EPOCHS", "0"))
PATIENCE_OVERRIDE = int(os.getenv("PATIENCE", "0"))

TAU_B = float(os.getenv("TAU_B", "0.30"))
TAU_F = float(os.getenv("TAU_F", "0.25"))
TAU_N = float(os.getenv("TAU_N", "0.25"))

PREDICT_CONF = float(os.getenv("PREDICT_CONF", "0.001"))
PREDICT_IOU = float(os.getenv("PREDICT_IOU", "0.70"))

BENCH_BATCH = int(os.getenv("BENCH_BATCH", "1"))
BENCH_REPEATS = int(os.getenv("BENCH_REPEATS", "3"))
WARMUP_IMAGES = int(os.getenv("WARMUP_IMAGES", "4"))

REUSE_EXISTING = int(os.getenv("REUSE_EXISTING", "1"))


def require(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)

    return h.hexdigest()


def normalize_class(value: Any) -> str:
    text = (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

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


def load_fixed() -> pd.DataFrame:
    require(FIXED_MANIFEST)
    require(CONFUSION_COUNTS)

    fixed = pd.read_csv(FIXED_MANIFEST).copy()
    cc = pd.read_csv(CONFUSION_COUNTS)

    mapping = {}

    for _, row in cc[
        ["gt", "gt_name"]
    ].drop_duplicates().iterrows():
        mapping[str(row["gt"]).strip()] = normalize_class(
            row["gt_name"]
        )

    fixed["gt_name"] = (
        fixed["gt"]
        .astype(str)
        .str.strip()
        .map(mapping)
    )

    if len(fixed) != 201:
        raise RuntimeError(
            f"固定测试集应为201张，当前={len(fixed)}"
        )

    if fixed["gt_name"].isna().any():
        raise RuntimeError("固定201存在无法映射GT")

    missing = [
        p
        for p in fixed["image_path"].astype(str)
        if not Path(p).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"固定201缺失{len(missing)}张图片"
        )

    return fixed


def load_weight_manifest() -> pd.DataFrame:
    require(WEIGHT_MANIFEST)

    frame = pd.read_csv(
        WEIGHT_MANIFEST
    ).copy()

    needed = {
        "seed",
        "hn_seg",
        "baseline_det",
    }

    if not needed.issubset(frame.columns):
        raise RuntimeError(
            f"weight manifest缺少："
            f"{needed - set(frame.columns)}"
        )

    return frame


def source_seg_dataset(
    seed: int,
    weights: pd.DataFrame,
):
    row = weights[
        weights["seed"].astype(int).eq(seed)
    ]

    if len(row) != 1:
        raise RuntimeError(
            f"seed={seed}权重清单不是唯一行"
        )

    hn_seg = Path(
        str(row.iloc[0]["hn_seg"])
    ).resolve()

    require(hn_seg)

    args_yaml = (
        hn_seg.parent.parent / "args.yaml"
    )

    require(args_yaml)

    args = yaml.safe_load(
        args_yaml.read_text(encoding="utf-8")
    )

    data_yaml = Path(
        str(args["data"])
    )

    if not data_yaml.is_absolute():
        data_yaml = (
            args_yaml.parent / data_yaml
        ).resolve()

    require(data_yaml)

    return data_yaml, args


def resolve_yaml_entry(
    entry: Any,
    yaml_dir: Path,
) -> list[Path]:
    if isinstance(entry, list):
        out = []

        for item in entry:
            out.extend(
                resolve_yaml_entry(
                    item,
                    yaml_dir,
                )
            )

        return out

    path = Path(str(entry))

    if not path.is_absolute():
        path = (
            yaml_dir / path
        ).resolve()

    if path.is_dir():
        suffixes = {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp",
        }

        return sorted(
            p
            for p in path.rglob("*")
            if p.is_file()
            and p.suffix.lower() in suffixes
        )

    if (
        path.is_file()
        and path.suffix.lower() == ".txt"
    ):
        images = []

        for raw in path.read_text(
            encoding="utf-8"
        ).splitlines():
            raw = raw.strip()

            if not raw:
                continue

            p = Path(raw)

            if not p.is_absolute():
                p = (
                    path.parent / p
                ).resolve()

            images.append(p)

        return images

    raise FileNotFoundError(path)


def infer_label_path(image: Path) -> Path:
    parts = list(image.parts)

    if "images" in parts:
        index = (
            len(parts)
            - 1
            - parts[::-1].index("images")
        )

        parts[index] = "labels"

        return Path(*parts).with_suffix(
            ".txt"
        )

    raise RuntimeError(
        f"无法推断label路径：{image}"
    )


def segmentation_line_to_bbox(
    line: str,
) -> str:
    tokens = line.strip().split()

    if not tokens:
        return ""

    values = [
        float(x)
        for x in tokens[1:]
    ]

    if len(values) == 4:
        x, y, w, h = values

        return (
            f"0 {x:.8f} {y:.8f} "
            f"{w:.8f} {h:.8f}"
        )

    if (
        len(values) < 6
        or len(values) % 2 != 0
    ):
        raise RuntimeError(
            f"非法segmentation label："
            f"{line[:120]}"
        )

    xs = np.asarray(
        values[0::2],
        dtype=float,
    )
    ys = np.asarray(
        values[1::2],
        dtype=float,
    )

    x1 = float(
        np.clip(xs.min(), 0.0, 1.0)
    )
    x2 = float(
        np.clip(xs.max(), 0.0, 1.0)
    )
    y1 = float(
        np.clip(ys.min(), 0.0, 1.0)
    )
    y2 = float(
        np.clip(ys.max(), 0.0, 1.0)
    )

    x = (x1 + x2) / 2.0
    y = (y1 + y2) / 2.0
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)

    return (
        f"0 {x:.8f} {y:.8f} "
        f"{w:.8f} {h:.8f}"
    )


def build_same_exposure_dataset(
    seed: int,
    source_yaml: Path,
    fixed: pd.DataFrame,
):
    out_dir = (
        OUT
        / "datasets"
        / f"seed_{seed}_same_exposure"
    )

    data_yaml = out_dir / "data.yaml"
    audit_json = out_dir / "audit.json"

    if (
        data_yaml.is_file()
        and audit_json.is_file()
        and REUSE_EXISTING
    ):
        audit = json.loads(
            audit_json.read_text(
                encoding="utf-8"
            )
        )

        if audit.get(
            "exact_fixed201_leakage",
            -1,
        ) == 0:
            return data_yaml, audit

    source = yaml.safe_load(
        source_yaml.read_text(
            encoding="utf-8"
        )
    )

    fixed_hashes = {
        sha256_file(Path(p))
        for p in fixed[
            "image_path"
        ].astype(str)
    }

    audit = {
        "seed": seed,
        "source_seg_yaml": str(source_yaml),
        "splits": {},
        "exact_fixed201_leakage": 0,
        "leakage_paths": [],
    }

    for split in ["train", "val"]:
        if split not in source:
            raise RuntimeError(
                f"{source_yaml}缺少{split}"
            )

        images = resolve_yaml_entry(
            source[split],
            source_yaml.parent,
        )

        image_dir = (
            out_dir / "images" / split
        )
        label_dir = (
            out_dir / "labels" / split
        )

        image_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        label_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        positive = 0
        negative = 0
        instances = 0

        for image in images:
            require(image)

            digest = sha256_file(image)

            if digest in fixed_hashes:
                audit[
                    "exact_fixed201_leakage"
                ] += 1
                audit[
                    "leakage_paths"
                ].append(
                    str(image)
                )

            unique = hashlib.sha1(
                str(image).encode("utf-8")
            ).hexdigest()[:10]

            new_name = (
                unique + "_" + image.name
            )

            dst_image = (
                image_dir / new_name
            )

            if not dst_image.exists():
                dst_image.symlink_to(image)

            src_label = infer_label_path(
                image
            )

            dst_label = (
                label_dir
                / (
                    Path(new_name).stem
                    + ".txt"
                )
            )

            converted = []

            if src_label.is_file():
                for raw in src_label.read_text(
                    encoding="utf-8"
                ).splitlines():
                    raw = raw.strip()

                    if not raw:
                        continue

                    converted.append(
                        segmentation_line_to_bbox(
                            raw
                        )
                    )

            dst_label.write_text(
                "\n".join(converted)
                + (
                    "\n"
                    if converted
                    else ""
                ),
                encoding="utf-8",
            )

            if converted:
                positive += 1
                instances += len(converted)
            else:
                negative += 1

        audit["splits"][split] = {
            "images": len(images),
            "positive_images": positive,
            "negative_images": negative,
            "instances": instances,
        }

    save_json(
        audit_json,
        audit,
    )

    if (
        audit[
            "exact_fixed201_leakage"
        ]
        > 0
    ):
        raise RuntimeError(
            f"seed={seed}发现固定201"
            "内容级泄漏，停止实验"
        )

    payload = {
        "path": str(out_dir),
        "train": "images/train",
        "val": "images/val",
        "names": {
            0: "broken",
        },
    }

    data_yaml.write_text(
        yaml.safe_dump(
            payload,
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    return data_yaml, audit


def checkpoint_finalized(
    path: Path,
) -> bool:
    if not path.is_file():
        return False

    try:
        ckpt = torch.load(
            str(path),
            map_location="cpu",
        )

        if not isinstance(
            ckpt,
            dict,
        ):
            return False

        return (
            ckpt.get("optimizer")
            is None
            and ckpt.get("epoch")
            in {-1, None}
        )

    except Exception:
        return False


def train_broken_detector(
    seed: int,
    data_yaml: Path,
    source_args: dict,
) -> Path:
    run_dir = (
        OUT
        / "training"
        / f"seed_{seed}"
        / "broken_yolov8s_det"
    )

    best = (
        run_dir
        / "weights"
        / "best.pt"
    )

    last = (
        run_dir
        / "weights"
        / "last.pt"
    )

    if (
        best.is_file()
        and checkpoint_finalized(last)
        and REUSE_EXISTING
    ):
        print(
            f"复用完整broken detector："
            f"seed={seed}"
        )

        return best.resolve()

    if (
        last.is_file()
        and not checkpoint_finalized(last)
        and REUSE_EXISTING
    ):
        print(
            f"断点续训broken detector："
            f"seed={seed}"
        )

        clear_memory()

        model = YOLO(
            str(last)
        )

        model.train(
            resume=True
        )

        del model
        clear_memory()

        require(best)

        return best.resolve()

    epochs = (
        EPOCHS_OVERRIDE
        if EPOCHS_OVERRIDE > 0
        else int(
            source_args.get(
                "epochs",
                50,
            )
        )
    )

    batch = (
        TRAIN_BATCH_OVERRIDE
        if TRAIN_BATCH_OVERRIDE > 0
        else int(
            source_args.get(
                "batch",
                16,
            )
        )
    )

    patience = (
        PATIENCE_OVERRIDE
        if PATIENCE_OVERRIDE > 0
        else int(
            source_args.get(
                "patience",
                20,
            )
        )
    )

    set_seed(seed)
    clear_memory()

    print("\n" + "=" * 118)
    print(
        f"训练broken homogeneous detector "
        f"| seed={seed}"
    )
    print("=" * 118)
    print(
        f"same exposure | "
        f"imgsz={BROKEN_IMGSZ} | "
        f"batch={batch} | "
        f"epochs={epochs}"
    )

    model = YOLO(
        BROKEN_DET_INIT
    )

    model.train(
        data=str(data_yaml),
        epochs=epochs,
        patience=patience,
        imgsz=BROKEN_IMGSZ,
        batch=batch,
        device=DEVICE,
        workers=WORKERS,
        seed=seed,
        deterministic=True,
        optimizer="auto",
        amp=True,
        cache=False,
        project=str(
            OUT
            / "training"
            / f"seed_{seed}"
        ),
        name="broken_yolov8s_det",
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    del model
    clear_memory()

    require(best)

    return best.resolve()


def load_a4_scores(
    fixed: pd.DataFrame,
) -> pd.DataFrame:
    require(A4_BASE_POLICY)

    frame = pd.read_csv(
        A4_BASE_POLICY
    ).copy()

    required = {
        "seed",
        "variant_id",
        "image_path",
        "foreign_score",
        "bird_score",
        "broken_score",
    }

    if not required.issubset(
        frame.columns
    ):
        raise RuntimeError(
            f"A4逐图结果缺少列："
            f"{required - set(frame.columns)}"
        )

    frame["variant_id"] = (
        frame["variant_id"]
        .astype(str)
        .str.upper()
    )

    frame = frame[
        frame["variant_id"].eq("A4")
        & frame["seed"].astype(int).isin(
            SEEDS
        )
    ].copy()

    if len(frame) != 603:
        raise RuntimeError(
            f"A4逐图应为603行，"
            f"当前={len(frame)}"
        )

    return frame


def infer_broken_scores(
    seed: int,
    weight: Path,
    fixed: pd.DataFrame,
) -> pd.DataFrame:
    cache = (
        OUT
        / "fixed201_cache"
        / f"seed_{seed}_broken_scores.csv"
    )

    if (
        cache.is_file()
        and REUSE_EXISTING
    ):
        frame = pd.read_csv(cache)

        if len(frame) == 201:
            return frame

    model = YOLO(
        str(weight)
    )

    paths = fixed[
        "image_path"
    ].astype(str).tolist()

    results = model.predict(
        source=paths,
        imgsz=BROKEN_IMGSZ,
        batch=1,
        conf=PREDICT_CONF,
        iou=PREDICT_IOU,
        device=DEVICE,
        half=True,
        save=False,
        verbose=False,
        stream=True,
    )

    rows = []

    for index, result in enumerate(
        results
    ):
        score = 0.0

        if (
            result.boxes is not None
            and len(result.boxes)
        ):
            score = float(
                result.boxes.conf
                .detach()
                .float()
                .max()
                .cpu()
            )

        rows.append(
            {
                "seed": seed,
                "image_path": fixed.iloc[
                    index
                ]["image_path"],
                "hom_broken_score": score,
            }
        )

    del model
    clear_memory()

    frame = pd.DataFrame(rows)

    cache.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame.to_csv(
        cache,
        index=False,
        encoding="utf-8-sig",
    )

    return frame


def make_system_predictions(
    seed: int,
    broken_scores: pd.DataFrame,
    a4_scores: pd.DataFrame,
    fixed: pd.DataFrame,
) -> pd.DataFrame:
    a4 = a4_scores[
        a4_scores["seed"]
        .astype(int)
        .eq(seed)
    ].copy()

    merged = (
        fixed[
            [
                "image",
                "image_path",
                "type",
                "gt",
                "gt_name",
            ]
        ]
        .merge(
            broken_scores,
            on="image_path",
            how="left",
            validate="one_to_one",
        )
        .merge(
            a4[
                [
                    "image_path",
                    "foreign_score",
                    "bird_score",
                ]
            ],
            on="image_path",
            how="left",
            validate="one_to_one",
        )
    )

    predictions = []

    for _, row in merged.iterrows():
        scores = {
            "broken": float(
                row["hom_broken_score"]
            ),
            "foreign": float(
                row["foreign_score"]
            ),
            "bird": float(
                row["bird_score"]
            ),
        }

        thresholds = {
            "broken": TAU_B,
            "foreign": TAU_F,
            "bird": TAU_N,
        }

        eligible = [
            cls
            for cls in [
                "broken",
                "foreign",
                "bird",
            ]
            if scores[cls]
            >= thresholds[cls]
        ]

        pred = (
            max(
                eligible,
                key=lambda cls: scores[
                    cls
                ],
            )
            if eligible
            else "review"
        )

        predictions.append(pred)

    merged[
        "prediction_name"
    ] = predictions

    merged["seed"] = seed

    return merged


def system_metrics(
    frame: pd.DataFrame,
) -> dict:
    gt = frame[
        "gt_name"
    ].to_numpy(dtype=object)

    pred = frame[
        "prediction_name"
    ].to_numpy(dtype=object)

    normal = gt == "normal"
    anomaly = ~normal

    accepted = (
        anomaly
        & (pred != "review")
    )

    correct = (
        accepted
        & (pred == gt)
    )

    anomaly_count = int(
        anomaly.sum()
    )
    normal_count = int(
        normal.sum()
    )
    accepted_count = int(
        accepted.sum()
    )
    correct_count = int(
        correct.sum()
    )

    recalls = {}

    for cls in [
        "broken",
        "foreign",
        "bird",
    ]:
        mask = gt == cls

        recalls[cls] = float(
            np.mean(
                pred[mask] == cls
            )
        )

    normal_fp = int(
        np.sum(
            normal
            & (pred != "review")
        )
    )

    return {
        "anomaly_coverage": (
            accepted_count
            / anomaly_count
        ),
        "selective_accuracy": (
            correct_count
            / accepted_count
            if accepted_count
            else math.nan
        ),
        "accepted_errors": (
            accepted_count
            - correct_count
        ),
        "broken_recall": recalls[
            "broken"
        ],
        "foreign_recall": recalls[
            "foreign"
        ],
        "bird_recall": recalls[
            "bird"
        ],
        "normal_fpr": (
            normal_fp
            / normal_count
        ),
        "combined_automatic_accuracy": (
            correct_count
            + normal_count
            - normal_fp
        )
        / (
            anomaly_count
            + normal_count
        ),
    }


def robust_gflops(
    model: YOLO,
    imgsz: int,
):
    try:
        from ultralytics.utils.torch_utils import get_flops

        value = float(
            get_flops(
                model.model,
                imgsz=imgsz,
            )
        )

        if (
            np.isfinite(value)
            and value > 0
        ):
            return value
    except Exception:
        pass

    try:
        info = model.model.info(
            verbose=False,
            imgsz=imgsz,
        )

        if (
            isinstance(
                info,
                (tuple, list),
            )
            and len(info) >= 4
        ):
            value = float(
                info[-1]
            )

            if (
                np.isfinite(value)
                and value > 0
            ):
                return value
    except Exception:
        pass

    return math.nan


def benchmark_model(
    label: str,
    weight: Path,
    imgsz: int,
    paths: list[str],
):
    model = YOLO(
        str(weight)
    )

    warm = paths[
        : max(
            1,
            min(
                WARMUP_IMAGES,
                len(paths),
            ),
        )
    ]

    def run(items):
        results = model.predict(
            source=items,
            imgsz=imgsz,
            batch=BENCH_BATCH,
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

    run(warm)
    run(warm)
    cuda_sync()

    params = int(
        sum(
            p.numel()
            for p in model.model.parameters()
        )
    )

    gflops = robust_gflops(
        model,
        imgsz,
    )

    latency = []
    peak = []

    for _ in range(
        BENCH_REPEATS
    ):
        clear_memory()

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        cuda_sync()
        start = time.perf_counter()

        run(paths)

        cuda_sync()
        elapsed = (
            time.perf_counter()
            - start
        )

        latency.append(
            elapsed
            / len(paths)
            * 1000.0
        )

        if torch.cuda.is_available():
            peak.append(
                torch.cuda.max_memory_allocated()
                / (1024 ** 2)
            )

    del model
    clear_memory()

    mean_latency = float(
        np.mean(latency)
    )

    return {
        "branch": label,
        "parameters": params,
        "gflops": gflops,
        "latency_ms_per_image": mean_latency,
        "latency_std": float(
            np.std(
                latency,
                ddof=1,
            )
        ),
        "throughput_img_s": (
            1000.0
            / mean_latency
        ),
        "peak_cuda_memory_mib": (
            float(max(peak))
            if peak
            else math.nan
        ),
    }


def main():
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 118)
    print(
        "Stage 11D-2：Homogeneous Dual-Detector structural baseline"
    )
    print("=" * 118)
    print(f"版本：{VERSION}")
    print(
        "broken: YOLOv8s-det@640；"
        "foreign/bird: A4 baseline YOLOv8m-det@960。"
    )
    print(
        "broken detector使用A4 HN segmentation expert相同图像曝光，"
        "polygon仅转换为bbox。"
    )

    fixed = load_fixed()
    weights = load_weight_manifest()
    a4_scores = load_a4_scores(
        fixed
    )

    metric_rows = []
    all_predictions = []
    weight_rows = []
    audit_rows = []
    efficiency_rows = []

    for seed in SEEDS:
        source_yaml, source_args = (
            source_seg_dataset(
                seed,
                weights,
            )
        )

        data_yaml, audit = (
            build_same_exposure_dataset(
                seed,
                source_yaml,
                fixed,
            )
        )

        audit_rows.append(audit)

        broken_weight = (
            train_broken_detector(
                seed,
                data_yaml,
                source_args,
            )
        )

        row = weights[
            weights["seed"]
            .astype(int)
            .eq(seed)
        ].iloc[0]

        foreign_bird_weight = Path(
            str(
                row[
                    "baseline_det"
                ]
            )
        ).resolve()

        require(
            foreign_bird_weight
        )

        weight_rows.append(
            {
                "seed": seed,
                "broken_detector": str(
                    broken_weight
                ),
                "foreign_bird_detector": str(
                    foreign_bird_weight
                ),
                "source_seg_yaml": str(
                    source_yaml
                ),
            }
        )

        broken_scores = (
            infer_broken_scores(
                seed,
                broken_weight,
                fixed,
            )
        )

        prediction = (
            make_system_predictions(
                seed,
                broken_scores,
                a4_scores,
                fixed,
            )
        )

        prediction.to_csv(
            OUT
            / (
                "homogeneous_dual_"
                f"seed{seed}.csv"
            ),
            index=False,
            encoding="utf-8-sig",
        )

        all_predictions.append(
            prediction
        )

        metrics = system_metrics(
            prediction
        )
        metrics[
            "seed"
        ] = seed

        metric_rows.append(
            metrics
        )

        print(
            f"seed={seed} | "
            f"Coverage={metrics['anomaly_coverage']:.6f} | "
            f"SelAcc={metrics['selective_accuracy']:.6f} | "
            f"Errors={metrics['accepted_errors']} | "
            f"Rb={metrics['broken_recall']:.6f} | "
            f"Rf={metrics['foreign_recall']:.6f} | "
            f"Rn={metrics['bird_recall']:.6f} | "
            f"FPR={metrics['normal_fpr']:.6f} | "
            f"Combined={metrics['combined_automatic_accuracy']:.6f}"
        )

        paths = fixed[
            "image_path"
        ].astype(str).tolist()

        b_bench = benchmark_model(
            "broken_yolov8s_det",
            broken_weight,
            BROKEN_IMGSZ,
            paths,
        )

        fb_bench = benchmark_model(
            "foreign_bird_yolov8m_det",
            foreign_bird_weight,
            FOREIGN_BIRD_IMGSZ,
            paths,
        )

        efficiency_rows.append(
            {
                "seed": seed,
                "parameters": (
                    b_bench[
                        "parameters"
                    ]
                    + fb_bench[
                        "parameters"
                    ]
                ),
                "gflops": (
                    b_bench[
                        "gflops"
                    ]
                    + fb_bench[
                        "gflops"
                    ]
                    if np.isfinite(
                        b_bench[
                            "gflops"
                        ]
                    )
                    and np.isfinite(
                        fb_bench[
                            "gflops"
                        ]
                    )
                    else math.nan
                ),
                "sequential_latency_ms": (
                    b_bench[
                        "latency_ms_per_image"
                    ]
                    + fb_bench[
                        "latency_ms_per_image"
                    ]
                ),
                "ideal_parallel_lower_bound_ms": max(
                    b_bench[
                        "latency_ms_per_image"
                    ],
                    fb_bench[
                        "latency_ms_per_image"
                    ],
                ),
                "broken_branch_latency_ms": b_bench[
                    "latency_ms_per_image"
                ],
                "foreign_bird_branch_latency_ms": fb_bench[
                    "latency_ms_per_image"
                ],
            }
        )

    per_seed = pd.DataFrame(
        metric_rows
    ).sort_values("seed")

    per_seed.to_csv(
        OUT
        / "homogeneous_dual_per_seed_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    all_pred = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    all_pred.to_csv(
        OUT
        / "homogeneous_dual_fixed201_all_seeds.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "method": "Homogeneous-Dual-Det",
        "n_seeds": 3,
    }

    for col in [
        "anomaly_coverage",
        "selective_accuracy",
        "accepted_errors",
        "broken_recall",
        "foreign_recall",
        "bird_recall",
        "normal_fpr",
        "combined_automatic_accuracy",
    ]:
        values = pd.to_numeric(
            per_seed[col],
            errors="coerce",
        )

        summary[
            f"{col}_mean"
        ] = float(
            values.mean()
        )
        summary[
            f"{col}_std"
        ] = float(
            values.std(ddof=1)
        )

    summary_df = pd.DataFrame(
        [summary]
    )

    summary_df.to_csv(
        OUT
        / "homogeneous_dual_summary_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    efficiency = pd.DataFrame(
        efficiency_rows
    ).sort_values("seed")

    efficiency.to_csv(
        OUT
        / "homogeneous_dual_efficiency_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    eff_summary = {
        "method": "Homogeneous-Dual-Det",
        "n_seeds": 3,
    }

    for col in [
        "parameters",
        "gflops",
        "sequential_latency_ms",
        "ideal_parallel_lower_bound_ms",
    ]:
        values = pd.to_numeric(
            efficiency[col],
            errors="coerce",
        )

        eff_summary[
            f"{col}_mean"
        ] = float(
            values.mean()
        )
        eff_summary[
            f"{col}_std"
        ] = float(
            values.std(ddof=1)
        )

    pd.DataFrame(
        [eff_summary]
    ).to_csv(
        OUT
        / "homogeneous_dual_efficiency_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(
        weight_rows
    ).to_csv(
        OUT
        / "homogeneous_dual_weight_manifest.csv",
        index=False,
        encoding="utf-8-sig",
    )

    save_json(
        OUT / "dataset_audits.json",
        audit_rows,
    )

    require(
        ABLATION_SUMMARY
    )

    ablation = pd.read_csv(
        ABLATION_SUMMARY
    )

    variant_col = (
        "variant_id"
        if "variant_id"
        in ablation.columns
        else "variant"
    )

    ablation[
        variant_col
    ] = (
        ablation[
            variant_col
        ]
        .astype(str)
        .str.upper()
    )

    paper_rows = []

    for variant in [
        "A3",
        "A4",
    ]:
        row = ablation[
            ablation[
                variant_col
            ].eq(variant)
        ].iloc[0]

        paper_rows.append(
            {
                "method": variant,
                "anomaly_coverage_mean": row[
                    "anomaly_coverage_mean"
                ],
                "selective_accuracy_mean": row[
                    "selective_accuracy_mean"
                ],
                "accepted_errors_mean": row[
                    "accepted_errors_mean"
                ],
                "broken_recall_mean": row[
                    "broken_recall_mean"
                ],
                "foreign_recall_mean": row[
                    "foreign_recall_mean"
                ],
                "bird_recall_mean": row[
                    "bird_recall_mean"
                ],
                "normal_fpr_mean": row[
                    "normal_fpr_mean"
                ],
                "combined_automatic_accuracy_mean": row[
                    "combined_automatic_accuracy_mean"
                ],
            }
        )

    paper_rows.append(
        {
            "method": (
                "Homogeneous-Dual-Det"
            ),
            "anomaly_coverage_mean": summary[
                "anomaly_coverage_mean"
            ],
            "selective_accuracy_mean": summary[
                "selective_accuracy_mean"
            ],
            "accepted_errors_mean": summary[
                "accepted_errors_mean"
            ],
            "broken_recall_mean": summary[
                "broken_recall_mean"
            ],
            "foreign_recall_mean": summary[
                "foreign_recall_mean"
            ],
            "bird_recall_mean": summary[
                "bird_recall_mean"
            ],
            "normal_fpr_mean": summary[
                "normal_fpr_mean"
            ],
            "combined_automatic_accuracy_mean": summary[
                "combined_automatic_accuracy_mean"
            ],
        }
    )

    paper = pd.DataFrame(
        paper_rows
    )

    paper.to_csv(
        OUT
        / "paper_ready_structural_comparison_a3_a4_homogeneous.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 118)
    print(
        "Stage 11D-2 三种子汇总"
    )
    print("=" * 118)
    print(
        summary_df.to_string(
            index=False
        )
    )

    print("\n" + "=" * 118)
    print(
        "A3 / A4 / Homogeneous structural comparison"
    )
    print("=" * 118)
    print(
        paper.to_string(
            index=False
        )
    )

    print("\n" + "=" * 118)
    print(
        "Homogeneous efficiency summary"
    )
    print("=" * 118)
    print(
        pd.DataFrame(
            [eff_summary]
        ).to_string(
            index=False
        )
    )

    print("\n结果目录：", OUT)


if __name__ == "__main__":
    main()
