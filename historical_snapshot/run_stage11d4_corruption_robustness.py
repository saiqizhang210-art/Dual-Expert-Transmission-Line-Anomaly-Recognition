from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO


VERSION = "stage11d4_corruption_robustness_v1_20260810"

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

STAGE7C = RUNS / "stage7c_3seed_leakage_free_v3"
STAGE9B2A = RUNS / "stage9b2a_matched_seed_pre_hn_baseline_training_v2"
STAGE9B2B = RUNS / "stage9b2b_matched_seed_system_ablation_evaluation_v2"
STAGE11D1E = RUNS / "stage11d1e_fully_trained_unified_baselines"

FIXED_MANIFEST = STAGE9B2B / "fixed_system_test_manifest.csv"
CONFUSION_COUNTS = STAGE9B2B / "confusion_counts_all_variants.csv"

OUT = RUNS / "stage11d4_corruption_robustness"
TMP_ROOT = OUT / "_temporary_corrupted_images"

SEEDS = [42, 43, 44]

DEVICE = os.getenv("DEVICE", "0")
WORKERS = int(os.getenv("WORKERS", "8"))

SEG_IMGSZ = int(os.getenv("SEG_IMGSZ", "640"))
A4_DET_IMGSZ = int(os.getenv("A4_DET_IMGSZ", "960"))
UNIFIED_IMGSZ = int(os.getenv("UNIFIED_IMGSZ", "960"))

SEG_BATCH = int(os.getenv("SEG_BATCH", "8"))
A4_DET_BATCH = int(os.getenv("A4_DET_BATCH", "8"))
UNIFIED_BATCH = int(os.getenv("UNIFIED_BATCH", "8"))

LOW_CONF = float(os.getenv("LOW_CONF", "0.001"))
NMS_IOU = float(os.getenv("NMS_IOU", "0.70"))

TAU_B = float(os.getenv("TAU_B", "0.30"))
TAU_F = float(os.getenv("TAU_F", "0.25"))
TAU_N = float(os.getenv("TAU_N", "0.25"))

REUSE_CACHE = int(os.getenv("REUSE_CACHE", "1"))
KEEP_CORRUPTED = int(os.getenv("KEEP_CORRUPTED", "0"))

# Clean + 4 corruption families × 2 severity levels.
CONDITIONS = [
    {
        "name": "clean",
        "family": "clean",
        "severity": 0,
    },
    {
        "name": "blur_mild",
        "family": "blur",
        "severity": 1,
        "kernel": 3,
        "sigma": 0.8,
    },
    {
        "name": "blur_moderate",
        "family": "blur",
        "severity": 2,
        "kernel": 7,
        "sigma": 2.0,
    },
    {
        "name": "dark_mild",
        "family": "dark",
        "severity": 1,
        "factor": 0.75,
    },
    {
        "name": "dark_moderate",
        "family": "dark",
        "severity": 2,
        "factor": 0.50,
    },
    {
        "name": "noise_mild",
        "family": "noise",
        "severity": 1,
        "sigma": 8.0,
    },
    {
        "name": "noise_moderate",
        "family": "noise",
        "severity": 2,
        "sigma": 20.0,
    },
    {
        "name": "jpeg_mild",
        "family": "jpeg",
        "severity": 1,
        "quality": 70,
    },
    {
        "name": "jpeg_moderate",
        "family": "jpeg",
        "severity": 2,
        "quality": 40,
    },
]


def require(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)


def normalize_class(value: Any) -> str:
    s = (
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
        "bird": "bird",
        "bird_nest": "bird",
        "birdnest": "bird",
        "normal": "normal",
        "negative": "normal",
        "background": "normal",
        "none": "normal",
        "review": "review",
    }

    return mapping.get(s, s)


def gt_mapping() -> dict[str, str]:
    require(CONFUSION_COUNTS)

    frame = pd.read_csv(CONFUSION_COUNTS)

    mapping = {}

    for _, row in (
        frame[["gt", "gt_name"]]
        .drop_duplicates()
        .iterrows()
    ):
        mapping[
            str(row["gt"]).strip()
        ] = normalize_class(
            row["gt_name"]
        )

    return mapping


def load_fixed201() -> pd.DataFrame:
    require(FIXED_MANIFEST)

    frame = pd.read_csv(
        FIXED_MANIFEST
    ).copy()

    mapping = gt_mapping()

    frame["gt_name"] = (
        frame["gt"]
        .astype(str)
        .str.strip()
        .map(mapping)
    )

    if frame["gt_name"].isna().any():
        bad = frame.loc[
            frame["gt_name"].isna(),
            "gt",
        ].unique()
        raise RuntimeError(
            f"Unmapped GT values: {bad}"
        )

    return frame


def env_path(name: str) -> Path | None:
    raw = os.getenv(name, "").strip()

    if not raw:
        return None

    return Path(raw)


def discover_a4_seg(seed: int) -> Path:
    override = env_path(
        f"A4_SEG_SEED{seed}"
    )

    if override is not None:
        require(override)
        return override

    expected = (
        STAGE7C
        / f"seed_{seed}"
        / "seg_training"
        / f"seg_seed{seed}"
        / "weights"
        / "best.pt"
    )

    if expected.is_file():
        return expected

    candidates = [
        p
        for p in STAGE7C.rglob("best.pt")
        if (
            f"seed_{seed}" in str(p)
            or f"seed{seed}" in str(p)
        )
        and "seg" in str(p).lower()
    ]

    if not candidates:
        raise FileNotFoundError(
            f"A4 seg seed={seed} not found"
        )

    return sorted(
        candidates
    )[0]


def a4_det_weight(seed: int) -> Path:
    override = env_path(
        f"A4_DET_SEED{seed}"
    )

    if override is not None:
        require(override)
        return override

    path = (
        STAGE9B2A
        / f"seed_{seed}"
        / "det_training"
        / f"baseline_det_seed{seed}"
        / "weights"
        / "best.pt"
    )

    require(path)
    return path


def discover_fully_trained_y8(seed: int) -> Path:
    override = env_path(
        f"FULLY_Y8_SEED{seed}"
    )

    if override is not None:
        require(override)
        return override

    candidates = []

    for path in STAGE11D1E.rglob("best.pt"):
        s = str(path).lower()

        if not (
            f"seed_{seed}" in s
            or f"seed{seed}" in s
        ):
            continue

        if (
            "yolov8" in s
            or "fullytrained-yolov8m" in s
            or "fully_trained_yolov8m" in s
            or "fullytrained_yolov8m" in s
        ):
            candidates.append(path)

    if not candidates:
        raise FileNotFoundError(
            "Cannot auto-discover fully-trained YOLOv8m "
            f"seed={seed}. Set FULLY_Y8_SEED{seed}=..."
        )

    def score(path: Path) -> tuple[int, int]:
        s = str(path).lower()
        points = 0

        if "fully" in s:
            points += 100
        if "yolov8m" in s:
            points += 50
        if "training" in s:
            points += 10

        return (
            points,
            len(str(path)),
        )

    candidates = sorted(
        candidates,
        key=score,
        reverse=True,
    )

    print(
        f"Fully-trained YOLOv8m seed={seed} auto-selected:",
        candidates[0],
    )

    if len(candidates) > 1:
        print(
            "  other candidates:",
            *candidates[1:4],
            sep="\n  ",
        )

    return candidates[0]


def class_id_map(
    model: YOLO,
) -> dict[str, int]:
    names = model.names

    if isinstance(names, list):
        items = enumerate(names)
    else:
        items = names.items()

    output = {}

    for key, value in items:
        name = normalize_class(value)

        if name in {
            "broken",
            "foreign",
            "bird",
        }:
            output[name] = int(key)

    return output


def max_confidence(
    result: Any,
    class_id: int,
) -> float:
    if (
        result.boxes is None
        or len(result.boxes) == 0
    ):
        return 0.0

    cls = (
        result.boxes.cls
        .detach()
        .long()
        .cpu()
        .numpy()
    )

    conf = (
        result.boxes.conf
        .detach()
        .float()
        .cpu()
        .numpy()
    )

    values = conf[
        cls == class_id
    ]

    if len(values) == 0:
        return 0.0

    return float(
        values.max()
    )


def deterministic_rng(
    image_path: str,
    condition_name: str,
) -> np.random.Generator:
    token = (
        f"{image_path}|{condition_name}"
        .encode("utf-8")
    )

    digest = hashlib.sha256(
        token
    ).digest()

    seed = int.from_bytes(
        digest[:8],
        byteorder="little",
        signed=False,
    )

    return np.random.default_rng(
        seed
    )


def corrupt_image(
    bgr: np.ndarray,
    condition: dict[str, Any],
    image_path: str,
) -> np.ndarray:
    family = condition["family"]

    if family == "clean":
        return bgr.copy()

    if family == "blur":
        kernel = int(
            condition["kernel"]
        )
        sigma = float(
            condition["sigma"]
        )

        return cv2.GaussianBlur(
            bgr,
            (kernel, kernel),
            sigmaX=sigma,
            sigmaY=sigma,
        )

    if family == "dark":
        factor = float(
            condition["factor"]
        )

        return np.clip(
            bgr.astype(
                np.float32
            )
            * factor,
            0,
            255,
        ).astype(
            np.uint8
        )

    if family == "noise":
        sigma = float(
            condition["sigma"]
        )

        rng = deterministic_rng(
            image_path,
            condition["name"],
        )

        noise = rng.normal(
            0.0,
            sigma,
            size=bgr.shape,
        )

        return np.clip(
            bgr.astype(
                np.float32
            )
            + noise,
            0,
            255,
        ).astype(
            np.uint8
        )

    if family == "jpeg":
        quality = int(
            condition["quality"]
        )

        ok, encoded = cv2.imencode(
            ".jpg",
            bgr,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                quality,
            ],
        )

        if not ok:
            raise RuntimeError(
                "JPEG encode failed"
            )

        decoded = cv2.imdecode(
            encoded,
            cv2.IMREAD_COLOR,
        )

        if decoded is None:
            raise RuntimeError(
                "JPEG decode failed"
            )

        return decoded

    raise ValueError(
        f"Unknown corruption family: {family}"
    )


def prepare_condition_images(
    fixed: pd.DataFrame,
    condition: dict[str, Any],
) -> tuple[
    list[str],
    Path | None,
]:
    if condition["family"] == "clean":
        return (
            fixed["image_path"]
            .astype(str)
            .tolist(),
            None,
        )

    condition_dir = (
        TMP_ROOT
        / condition["name"]
    )

    condition_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_paths = []

    for index, row in fixed.iterrows():
        src = Path(
            str(
                row["image_path"]
            )
        )

        bgr = cv2.imread(
            str(src)
        )

        if bgr is None:
            raise RuntimeError(
                f"Cannot read image: {src}"
            )

        corrupted = corrupt_image(
            bgr,
            condition,
            str(src),
        )

        dst = (
            condition_dir
            / f"{index:03d}_{src.stem}.jpg"
        )

        ok = cv2.imwrite(
            str(dst),
            corrupted,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                95,
            ],
        )

        if not ok:
            raise RuntimeError(
                f"Cannot write: {dst}"
            )

        output_paths.append(
            str(dst)
        )

    return (
        output_paths,
        condition_dir,
    )


def infer_a4(
    seed: int,
    paths: list[str],
    gt: pd.DataFrame,
    condition_name: str,
) -> pd.DataFrame:
    cache = (
        OUT
        / "score_cache"
        / "A4"
        / f"{condition_name}_seed{seed}.csv"
    )

    if (
        REUSE_CACHE
        and cache.is_file()
    ):
        return pd.read_csv(
            cache
        )

    seg_weight = discover_a4_seg(
        seed
    )
    det_weight = a4_det_weight(
        seed
    )

    seg_model = YOLO(
        str(seg_weight)
    )
    det_model = YOLO(
        str(det_weight)
    )

    seg_ids = class_id_map(
        seg_model
    )
    det_ids = class_id_map(
        det_model
    )

    broken_id = seg_ids.get(
        "broken",
        0,
    )

    foreign_id = det_ids.get(
        "foreign",
        0,
    )
    bird_id = det_ids.get(
        "bird",
        1,
    )

    seg_results = seg_model.predict(
        source=paths,
        imgsz=SEG_IMGSZ,
        batch=SEG_BATCH,
        device=DEVICE,
        workers=WORKERS,
        conf=LOW_CONF,
        iou=NMS_IOU,
        half=True,
        save=False,
        verbose=False,
        stream=True,
        max_det=300,
    )

    score_b = [
        max_confidence(
            result,
            broken_id,
        )
        for result in seg_results
    ]

    det_results = det_model.predict(
        source=paths,
        imgsz=A4_DET_IMGSZ,
        batch=A4_DET_BATCH,
        device=DEVICE,
        workers=WORKERS,
        conf=LOW_CONF,
        iou=NMS_IOU,
        half=True,
        save=False,
        verbose=False,
        stream=True,
        max_det=300,
    )

    score_f = []
    score_n = []

    for result in det_results:
        score_f.append(
            max_confidence(
                result,
                foreign_id,
            )
        )
        score_n.append(
            max_confidence(
                result,
                bird_id,
            )
        )

    frame = gt[
        [
            "image_path",
            "gt_name",
        ]
    ].copy()

    frame["seed"] = seed
    frame["method"] = "A4"
    frame["condition"] = condition_name
    frame["score_broken"] = score_b
    frame["score_foreign"] = score_f
    frame["score_bird"] = score_n

    cache.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame.to_csv(
        cache,
        index=False,
        encoding="utf-8-sig",
    )

    del seg_model
    del det_model

    return frame


def infer_unified(
    seed: int,
    paths: list[str],
    gt: pd.DataFrame,
    condition_name: str,
) -> pd.DataFrame:
    cache = (
        OUT
        / "score_cache"
        / "FullyTrained-YOLOv8m"
        / f"{condition_name}_seed{seed}.csv"
    )

    if (
        REUSE_CACHE
        and cache.is_file()
    ):
        return pd.read_csv(
            cache
        )

    weight = discover_fully_trained_y8(
        seed
    )

    model = YOLO(
        str(weight)
    )

    ids = class_id_map(
        model
    )

    broken_id = ids.get(
        "broken",
        0,
    )
    foreign_id = ids.get(
        "foreign",
        1,
    )
    bird_id = ids.get(
        "bird",
        2,
    )

    results = model.predict(
        source=paths,
        imgsz=UNIFIED_IMGSZ,
        batch=UNIFIED_BATCH,
        device=DEVICE,
        workers=WORKERS,
        conf=LOW_CONF,
        iou=NMS_IOU,
        half=True,
        save=False,
        verbose=False,
        stream=True,
        max_det=300,
    )

    score_b = []
    score_f = []
    score_n = []

    for result in results:
        score_b.append(
            max_confidence(
                result,
                broken_id,
            )
        )
        score_f.append(
            max_confidence(
                result,
                foreign_id,
            )
        )
        score_n.append(
            max_confidence(
                result,
                bird_id,
            )
        )

    frame = gt[
        [
            "image_path",
            "gt_name",
        ]
    ].copy()

    frame["seed"] = seed
    frame["method"] = (
        "FullyTrained-YOLOv8m"
    )
    frame["condition"] = condition_name
    frame["score_broken"] = score_b
    frame["score_foreign"] = score_f
    frame["score_bird"] = score_n

    cache.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame.to_csv(
        cache,
        index=False,
        encoding="utf-8-sig",
    )

    del model

    return frame


def winner(
    score_b: float,
    score_f: float,
    score_n: float,
) -> str:
    candidates = []

    if score_b >= TAU_B:
        candidates.append(
            ("broken", score_b)
        )

    if score_f >= TAU_F:
        candidates.append(
            ("foreign", score_f)
        )

    if score_n >= TAU_N:
        candidates.append(
            ("bird", score_n)
        )

    if not candidates:
        return "review"

    return max(
        candidates,
        key=lambda item: item[1],
    )[0]


def evaluate(
    frame: pd.DataFrame,
) -> dict[str, float]:
    gt = frame[
        "gt_name"
    ].to_numpy(
        dtype=object
    )

    pred = np.asarray(
        [
            winner(
                row.score_broken,
                row.score_foreign,
                row.score_bird,
            )
            for row
            in frame.itertuples()
        ],
        dtype=object,
    )

    anomaly = gt != "normal"
    normal = gt == "normal"

    accepted = (
        pred[anomaly]
        != "review"
    )

    coverage = float(
        accepted.mean()
    )

    if accepted.sum():
        accepted_correct = (
            pred[anomaly][accepted]
            == gt[anomaly][accepted]
        )

        selacc = float(
            accepted_correct.mean()
        )

        errors = int(
            (~accepted_correct).sum()
        )
    else:
        selacc = math.nan
        errors = 0

    recalls = {}

    for cls in [
        "broken",
        "foreign",
        "bird",
    ]:
        mask = gt == cls

        recalls[cls] = float(
            (
                pred[mask]
                == cls
            ).mean()
        )

    normal_fpr = float(
        (
            pred[normal]
            != "review"
        ).mean()
    )

    correct = np.zeros(
        len(frame),
        dtype=bool,
    )

    correct[normal] = (
        pred[normal]
        == "review"
    )

    correct[anomaly] = (
        pred[anomaly]
        == gt[anomaly]
    )

    return {
        "anomaly_coverage": coverage,
        "selective_accuracy": selacc,
        "accepted_errors": errors,
        "broken_recall": recalls["broken"],
        "foreign_recall": recalls["foreign"],
        "bird_recall": recalls["bird"],
        "macro_recall": float(
            np.mean(
                list(
                    recalls.values()
                )
            )
        ),
        "normal_fpr": normal_fpr,
        "combined_automatic_accuracy": float(
            correct.mean()
        ),
    }


def evaluate_all(
    scores: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for (
        method,
        condition,
        seed,
    ), group in scores.groupby(
        [
            "method",
            "condition",
            "seed",
        ],
        sort=False,
    ):
        metrics = evaluate(
            group
        )

        row = {
            "method": method,
            "condition": condition,
            "seed": seed,
        }

        info = next(
            c
            for c in CONDITIONS
            if c["name"]
            == condition
        )

        row["family"] = info[
            "family"
        ]
        row["severity"] = info[
            "severity"
        ]

        row.update(
            metrics
        )

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


def summary_mean_std(
    per_seed: pd.DataFrame,
) -> pd.DataFrame:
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

    for (
        method,
        condition,
        family,
        severity,
    ), group in per_seed.groupby(
        [
            "method",
            "condition",
            "family",
            "severity",
        ],
        sort=False,
    ):
        row = {
            "method": method,
            "condition": condition,
            "family": family,
            "severity": severity,
            "n_seeds": int(
                group[
                    "seed"
                ].nunique()
            ),
        }

        for metric in metrics:
            values = pd.to_numeric(
                group[metric],
                errors="coerce",
            )

            row[
                f"{metric}_mean"
            ] = float(
                values.mean()
            )

            row[
                f"{metric}_std"
            ] = float(
                values.std(
                    ddof=1
                )
            )

        rows.append(row)

    return pd.DataFrame(
        rows
    )


def degradation_table(
    summary: pd.DataFrame,
) -> pd.DataFrame:
    metrics = [
        "combined_automatic_accuracy_mean",
        "broken_recall_mean",
        "macro_recall_mean",
        "normal_fpr_mean",
        "anomaly_coverage_mean",
    ]

    rows = []

    for method, group in summary.groupby(
        "method"
    ):
        clean = group[
            group["condition"].eq(
                "clean"
            )
        ]

        if len(clean) != 1:
            raise RuntimeError(
                f"{method}: clean row count={len(clean)}"
            )

        clean = clean.iloc[0]

        for _, row in group.iterrows():
            output = {
                "method": method,
                "condition": row[
                    "condition"
                ],
                "family": row[
                    "family"
                ],
                "severity": row[
                    "severity"
                ],
            }

            for metric in metrics:
                output[
                    metric
                ] = float(
                    row[metric]
                )

                output[
                    f"delta_vs_clean_{metric}"
                ] = float(
                    row[metric]
                    - clean[metric]
                )

            rows.append(output)

    return pd.DataFrame(
        rows
    )


def robustness_summary(
    degradation: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    nonclean = degradation[
        ~degradation[
            "condition"
        ].eq("clean")
    ].copy()

    for method, group in nonclean.groupby(
        "method"
    ):
        combined = group[
            "combined_automatic_accuracy_mean"
        ].to_numpy(
            dtype=float
        )

        combined_delta = group[
            "delta_vs_clean_combined_automatic_accuracy_mean"
        ].to_numpy(
            dtype=float
        )

        broken_delta = group[
            "delta_vs_clean_broken_recall_mean"
        ].to_numpy(
            dtype=float
        )

        fpr_delta = group[
            "delta_vs_clean_normal_fpr_mean"
        ].to_numpy(
            dtype=float
        )

        rows.append(
            {
                "method": method,
                "mean_corrupted_combined": float(
                    combined.mean()
                ),
                "worst_corrupted_combined": float(
                    combined.min()
                ),
                "mean_combined_drop": float(
                    combined_delta.mean()
                ),
                "worst_combined_drop": float(
                    combined_delta.min()
                ),
                "mean_broken_recall_drop": float(
                    broken_delta.mean()
                ),
                "worst_broken_recall_drop": float(
                    broken_delta.min()
                ),
                "mean_normal_fpr_increase": float(
                    fpr_delta.mean()
                ),
                "worst_normal_fpr_increase": float(
                    fpr_delta.max()
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


def plot_family(
    summary: pd.DataFrame,
    family: str,
    metric: str,
    ylabel: str,
    filename: str,
) -> None:
    # Clean is severity 0; append the selected family severities 1 and 2.
    clean = summary[
        summary["condition"].eq(
            "clean"
        )
    ].copy()

    family_rows = summary[
        summary["family"].eq(
            family
        )
    ].copy()

    fig, ax = plt.subplots(
        figsize=(6.8, 4.8)
    )

    for method in [
        "A4",
        "FullyTrained-YOLOv8m",
    ]:
        base = clean[
            clean["method"].eq(
                method
            )
        ]

        corr = family_rows[
            family_rows["method"].eq(
                method
            )
        ].sort_values(
            "severity"
        )

        x = [0] + corr[
            "severity"
        ].astype(
            int
        ).tolist()

        y = [
            float(
                base.iloc[0][metric]
            )
        ] + corr[
            metric
        ].astype(
            float
        ).tolist()

        ax.plot(
            x,
            y,
            marker="o",
            linewidth=2.0,
            label=method,
        )

    ax.set_xticks(
        [0, 1, 2],
        [
            "Clean",
            "Mild",
            "Moderate",
        ],
    )

    ax.set_xlabel(
        family.capitalize()
        + " severity"
    )
    ax.set_ylabel(
        ylabel
    )
    ax.grid(
        alpha=0.25
    )
    ax.legend(
        frameon=False
    )

    fig.tight_layout()

    fig.savefig(
        OUT / filename,
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        OUT
        / filename.replace(
            ".png",
            ".pdf",
        ),
        bbox_inches="tight",
    )

    plt.close(fig)


def main() -> None:
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    fixed = load_fixed201()

    # Audit and print exact model paths before expensive inference.
    model_audit = []

    for seed in SEEDS:
        a4_seg = discover_a4_seg(
            seed
        )
        a4_det = a4_det_weight(
            seed
        )
        fully = discover_fully_trained_y8(
            seed
        )

        model_audit.append(
            {
                "seed": seed,
                "a4_seg": str(
                    a4_seg
                ),
                "a4_det": str(
                    a4_det
                ),
                "fully_y8": str(
                    fully
                ),
            }
        )

    pd.DataFrame(
        model_audit
    ).to_csv(
        OUT
        / "model_path_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    score_frames = []

    for condition in CONDITIONS:
        print(
            "\n"
            + "=" * 110
        )
        print(
            "CONDITION:",
            condition["name"],
        )
        print(
            "=" * 110
        )

        paths, temp_dir = (
            prepare_condition_images(
                fixed,
                condition,
            )
        )

        for seed in SEEDS:
            print(
                f"[A4] {condition['name']} seed={seed}"
            )

            score_frames.append(
                infer_a4(
                    seed,
                    paths,
                    fixed,
                    condition["name"],
                )
            )

            print(
                f"[FullyTrained-YOLOv8m] "
                f"{condition['name']} seed={seed}"
            )

            score_frames.append(
                infer_unified(
                    seed,
                    paths,
                    fixed,
                    condition["name"],
                )
            )

        if (
            temp_dir is not None
            and not KEEP_CORRUPTED
        ):
            shutil.rmtree(
                temp_dir,
                ignore_errors=True,
            )

    scores = pd.concat(
        score_frames,
        ignore_index=True,
    )

    scores.to_csv(
        OUT
        / "corruption_branch_scores_all.csv",
        index=False,
        encoding="utf-8-sig",
    )

    per_seed = evaluate_all(
        scores
    )

    summary = summary_mean_std(
        per_seed
    )

    degradation = degradation_table(
        summary
    )

    robust = robustness_summary(
        degradation
    )

    per_seed.to_csv(
        OUT
        / "corruption_metrics_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary.to_csv(
        OUT
        / "corruption_metrics_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    degradation.to_csv(
        OUT
        / "corruption_degradation_vs_clean.csv",
        index=False,
        encoding="utf-8-sig",
    )

    robust.to_csv(
        OUT
        / "corruption_robustness_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    for family in [
        "blur",
        "dark",
        "noise",
        "jpeg",
    ]:
        plot_family(
            summary,
            family,
            "combined_automatic_accuracy_mean",
            "Combined automatic accuracy",
            f"fig_d4_{family}_combined_accuracy.png",
        )

        plot_family(
            summary,
            family,
            "broken_recall_mean",
            "Broken-strand recall",
            f"fig_d4_{family}_broken_recall.png",
        )

        plot_family(
            summary,
            family,
            "normal_fpr_mean",
            "Normal false-positive rate",
            f"fig_d4_{family}_normal_fpr.png",
        )

    metadata = {
        "version": VERSION,
        "experiment": (
            "Fixed-policy corruption robustness: "
            "A4 vs fully-trained Unified YOLOv8m"
        ),
        "fixed_thresholds": {
            "broken": TAU_B,
            "foreign": TAU_F,
            "bird": TAU_N,
        },
        "conditions": CONDITIONS,
        "important_interpretation": [
            (
                "No model retraining and no threshold retuning "
                "are performed."
            ),
            (
                "The same deterministic corrupted image is used "
                "for both methods and all seeds."
            ),
            (
                "fixed201 is used as a robustness stress-test set; "
                "the clean operating point remains the predetermined "
                "0.30/0.25/0.25 policy."
            ),
            (
                "The primary robustness quantities are degradation "
                "from each method's own clean baseline, not only "
                "absolute corrupted-set accuracy."
            ),
        ],
    }

    (
        OUT
        / "stage11d4_metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n"
        + "=" * 110
    )
    print(
        "CORRUPTION MEAN/STD"
    )
    print(
        "=" * 110
    )

    print(
        summary[
            [
                "method",
                "condition",
                "combined_automatic_accuracy_mean",
                "anomaly_coverage_mean",
                "selective_accuracy_mean",
                "broken_recall_mean",
                "foreign_recall_mean",
                "bird_recall_mean",
                "normal_fpr_mean",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 110
    )
    print(
        "DEGRADATION VS CLEAN"
    )
    print(
        "=" * 110
    )

    print(
        degradation[
            [
                "method",
                "condition",
                "delta_vs_clean_combined_automatic_accuracy_mean",
                "delta_vs_clean_broken_recall_mean",
                "delta_vs_clean_normal_fpr_mean",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 110
    )
    print(
        "ROBUSTNESS SUMMARY"
    )
    print(
        "=" * 110
    )

    print(
        robust.to_string(
            index=False
        )
    )

    print(
        "\nResults:",
        OUT,
    )


if __name__ == "__main__":
    main()
