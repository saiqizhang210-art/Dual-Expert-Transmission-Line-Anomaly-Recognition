from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"

import gc
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO, RTDETR


VERSION = "stage11d6_v3_final_reinference_paired_comparison_20260819"

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

OUT = RUNS / "stage11d6_v3_final_reinference_paired_comparison"
CACHE = OUT / "fixed201_reinference_cache"

FIXED_MANIFEST = (
    RUNS
    / "stage9b2b_matched_seed_system_ablation_evaluation_v2"
    / "fixed_system_test_manifest.csv"
)

SEEDS = [42, 43, 44]
DEVICE = 0

TAU_B = 0.30
TAU_F = 0.25
TAU_N = 0.25

LOW_CONF = 0.001
IOU = 0.70

BOOT_N = 20000
SIGNFLIP_N = 50000
RNG_SEED = 20260819

METHODS = [
    "Proposed-A4",
    "Fully-YOLOv8m",
    "YOLO11m-180",
    "RTDETR-L-120",
]

BASELINES = [
    "Fully-YOLOv8m",
    "YOLO11m-180",
    "RTDETR-L-120",
]


def clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def norm_label(value: object) -> str:
    s = str(value).strip().lower().replace("-", "_").replace(" ", "_")

    if "broken" in s or "strand" in s:
        return "broken"
    if "foreign" in s:
        return "foreign"
    if "bird" in s or "nest" in s:
        return "bird"
    if "normal" in s or "negative" in s or "background" in s:
        return "normal"

    return s


def class_ids(model) -> dict[str, int]:
    names = model.names
    items = enumerate(names) if isinstance(names, list) else names.items()

    out: dict[str, int] = {}
    for cid, raw_name in items:
        name = norm_label(raw_name)
        if name in {"broken", "foreign", "bird"}:
            out[name] = int(cid)

    return out


def max_conf(result, class_id: int | None) -> float:
    if class_id is None:
        return 0.0
    if result.boxes is None or len(result.boxes) == 0:
        return 0.0

    cls = result.boxes.cls.detach().long().cpu().numpy()
    conf = result.boxes.conf.detach().float().cpu().numpy()
    vals = conf[cls == int(class_id)]

    return float(vals.max()) if len(vals) else 0.0


def winner(sb: float, sf: float, sn: float) -> str:
    eligible: list[tuple[str, float]] = []

    if sb >= TAU_B:
        eligible.append(("broken", sb))
    if sf >= TAU_F:
        eligible.append(("foreign", sf))
    if sn >= TAU_N:
        eligible.append(("bird", sn))

    return max(eligible, key=lambda x: x[1])[0] if eligible else "review"


def resolve_gt_name(frame: pd.DataFrame) -> pd.Series:
    expected = {
        "normal": 115,
        "broken": 59,
        "foreign": 15,
        "bird": 12,
    }

    # 1) First try ordinary textual labels such as normal/broken/foreign/bird.
    for col in ["gt_name", "type", "gt"]:
        if col not in frame.columns:
            continue

        mapped = frame[col].map(norm_label)
        counts = mapped.value_counts(dropna=False).to_dict()

        if all(int(counts.get(k, 0)) == v for k, v in expected.items()):
            print(f"GT labels resolved textually from column: {col}")
            return mapped

    # 2) The fixed201 manifest can store GT/type as numeric or opaque codes.
    #    Its four class counts are unique (115/59/15/12), so infer each code
    #    from its frequency without assuming an undocumented numeric-ID mapping.
    count_to_label = {115: "normal", 59: "broken", 15: "foreign", 12: "bird"}

    for col in ["type", "gt"]:
        if col not in frame.columns:
            continue

        raw = frame[col]
        vc = raw.value_counts(dropna=False)

        if len(vc) != 4:
            continue

        freq_set = sorted(int(v) for v in vc.values)
        if freq_set != sorted(count_to_label):
            continue

        value_to_label = {
            value: count_to_label[int(count)]
            for value, count in vc.items()
        }
        mapped = raw.map(value_to_label)

        counts = mapped.value_counts().to_dict()
        if all(int(counts.get(k, 0)) == v for k, v in expected.items()):
            print(f"GT labels resolved by fixed201 class-frequency audit from column: {col}")
            print("Raw code -> label mapping:", value_to_label)
            return mapped

    # 3) Diagnostic output instead of a cryptic failure.
    diag = {}
    for col in ["type", "gt"]:
        if col in frame.columns:
            diag[col] = frame[col].value_counts(dropna=False).to_dict()

    raise RuntimeError(
        "Could not resolve fixed201 GT labels. "
        f"Columns={list(frame.columns)} | value_counts={diag}"
    )


def load_fixed201() -> pd.DataFrame:
    require(FIXED_MANIFEST)

    frame = pd.read_csv(FIXED_MANIFEST)

    if len(frame) != 201:
        raise RuntimeError(f"fixed201 manifest rows={len(frame)}, expected 201")

    if "image_path" not in frame.columns:
        raise RuntimeError("fixed201 manifest has no image_path column")

    missing = [
        p
        for p in frame["image_path"].astype(str)
        if not Path(p).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} fixed201 images are missing. First={missing[0]}"
        )

    frame = frame.copy()
    frame["gt_name"] = resolve_gt_name(frame)
    frame["image_key"] = frame["image_path"].astype(str).map(
        lambda x: Path(x).name
    )

    if frame["image_key"].nunique() != 201:
        # Fall back to full path if basenames are not unique.
        frame["image_key"] = frame["image_path"].astype(str)

    counts = frame["gt_name"].value_counts().to_dict()
    print("fixed201 GT counts:", counts)

    return frame


def a4_seg_weight(seed: int) -> Path:
    return require(
        RUNS
        / "stage7c_3seed_leakage_free_v3"
        / f"seed_{seed}"
        / "seg_training"
        / f"seg_seed{seed}"
        / "weights"
        / "best.pt"
    )


def a4_det_weight(seed: int) -> Path:
    return require(
        RUNS
        / "stage9b2a_matched_seed_pre_hn_baseline_training_v2"
        / f"seed_{seed}"
        / "det_training"
        / f"baseline_det_seed{seed}"
        / "weights"
        / "best.pt"
    )


def y8_weight(seed: int) -> Path:
    return require(
        RUNS
        / "stage11d1e_fully_trained_unified_baselines"
        / "training"
        / "FullyTrained-YOLOv8m"
        / f"seed_{seed}"
        / "FullyTrained-YOLOv8m"
        / "weights"
        / "best.pt"
    )


def y11_weight(seed: int) -> Path:
    return require(
        RUNS
        / "stage11d5c_yolo11m_180ep_clean_rerun"
        / "training"
        / f"seed_{seed}"
        / "FullyTrained-YOLO11m"
        / "weights"
        / "best.pt"
    )


def rtd_weight(seed: int) -> Path:
    return require(
        RUNS
        / "stage11d5b_v2_stable_fully_trained_rtdetr_l"
        / "training"
        / f"seed_{seed}"
        / "Stable-FullyTrained-RTDETR-L"
        / "weights"
        / "best.pt"
    )


def cache_path(method: str, seed: int) -> Path:
    safe = method.replace("/", "_")
    return CACHE / safe / f"seed_{seed}.csv"


def save_scores(
    fixed: pd.DataFrame,
    method: str,
    seed: int,
    sb: list[float],
    sf: list[float],
    sn: list[float],
) -> pd.DataFrame:
    out = fixed[
        ["image_key", "image_path", "gt_name"]
    ].copy()

    out.insert(0, "seed", seed)
    out.insert(0, "method", method)

    out["score_broken"] = sb
    out["score_foreign"] = sf
    out["score_bird"] = sn

    out["prediction_name"] = [
        winner(b, f, n)
        for b, f, n in zip(sb, sf, sn)
    ]

    path = cache_path(method, seed)
    path.parent.mkdir(parents=True, exist_ok=True)

    out.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )

    return out


def load_valid_cache(
    fixed: pd.DataFrame,
    method: str,
    seed: int,
) -> pd.DataFrame | None:
    path = cache_path(method, seed)
    if not path.is_file():
        return None

    try:
        frame = pd.read_csv(path)
    except Exception:
        return None

    if len(frame) != 201:
        return None

    required = {
        "seed",
        "image_key",
        "gt_name",
        "score_broken",
        "score_foreign",
        "score_bird",
        "prediction_name",
    }
    if not required.issubset(frame.columns):
        return None

    expected_keys = set(fixed["image_key"].astype(str))
    found_keys = set(frame["image_key"].astype(str))

    if expected_keys != found_keys:
        return None

    print(f"[reuse cache] {method} seed={seed}: {path}")
    return frame


def infer_a4(
    fixed: pd.DataFrame,
    seed: int,
) -> pd.DataFrame:
    cached = load_valid_cache(fixed, "Proposed-A4", seed)
    if cached is not None:
        return cached

    paths = fixed["image_path"].astype(str).tolist()

    seg_w = a4_seg_weight(seed)
    det_w = a4_det_weight(seed)

    print(f"\n[A4 seed={seed}] segmentation expert:", seg_w)
    clear_memory()

    seg = YOLO(str(seg_w))
    seg_ids = class_ids(seg)
    broken_id = seg_ids.get("broken", 0)

    seg_results = seg.predict(
        source=paths,
        imgsz=640,
        batch=16,
        device=DEVICE,
        conf=LOW_CONF,
        iou=IOU,
        half=True,
        max_det=300,
        save=False,
        verbose=False,
        stream=False,
    )

    sb = [
        max_conf(r, broken_id)
        for r in seg_results
    ]

    del seg, seg_results
    clear_memory()

    print(f"[A4 seed={seed}] foreign/bird expert:", det_w)

    det = YOLO(str(det_w))
    det_ids = class_ids(det)

    if "foreign" not in det_ids or "bird" not in det_ids:
        raise RuntimeError(
            f"A4 detector class mapping failed: {det.names}"
        )

    det_results = det.predict(
        source=paths,
        imgsz=960,
        batch=8,
        device=DEVICE,
        conf=LOW_CONF,
        iou=IOU,
        half=True,
        max_det=300,
        save=False,
        verbose=False,
        stream=False,
    )

    sf = [
        max_conf(r, det_ids["foreign"])
        for r in det_results
    ]
    sn = [
        max_conf(r, det_ids["bird"])
        for r in det_results
    ]

    del det, det_results
    clear_memory()

    return save_scores(
        fixed,
        "Proposed-A4",
        seed,
        sb,
        sf,
        sn,
    )


def infer_unified(
    fixed: pd.DataFrame,
    method: str,
    seed: int,
) -> pd.DataFrame:
    cached = load_valid_cache(fixed, method, seed)
    if cached is not None:
        return cached

    if method == "Fully-YOLOv8m":
        weight = y8_weight(seed)
        model = YOLO(str(weight))
        batch = 8
    elif method == "YOLO11m-180":
        weight = y11_weight(seed)
        model = YOLO(str(weight))
        batch = 8
    elif method == "RTDETR-L-120":
        weight = rtd_weight(seed)
        model = RTDETR(str(weight))
        batch = 4
    else:
        raise ValueError(method)

    print(f"\n[{method} seed={seed}] weight:", weight)

    ids = class_ids(model)
    if set(ids) != {"broken", "foreign", "bird"}:
        raise RuntimeError(
            f"{method} seed={seed} class mapping failed: "
            f"names={model.names}, mapped={ids}"
        )

    paths = fixed["image_path"].astype(str).tolist()

    results = model.predict(
        source=paths,
        imgsz=960,
        batch=batch,
        device=DEVICE,
        conf=LOW_CONF,
        iou=IOU,
        half=True,
        max_det=300,
        save=False,
        verbose=False,
        stream=False,
    )

    sb = [max_conf(r, ids["broken"]) for r in results]
    sf = [max_conf(r, ids["foreign"]) for r in results]
    sn = [max_conf(r, ids["bird"]) for r in results]

    del model, results
    clear_memory()

    return save_scores(
        fixed,
        method,
        seed,
        sb,
        sf,
        sn,
    )


def system_metrics(frame: pd.DataFrame) -> dict[str, float]:
    gt = frame["gt_name"].to_numpy(dtype=object)
    pred = frame["prediction_name"].to_numpy(dtype=object)

    normal = gt == "normal"
    anomaly = ~normal
    accepted = anomaly & (pred != "review")

    correct_accepted = accepted & (pred == gt)
    accepted_errors = accepted & (pred != gt)

    metrics: dict[str, float] = {
        "anomaly_coverage": float(
            accepted[anomaly].mean()
        ),
        "selective_accuracy": (
            float(correct_accepted.sum() / accepted.sum())
            if accepted.sum()
            else math.nan
        ),
        "accepted_errors": int(
            accepted_errors.sum()
        ),
        "normal_fpr": float(
            (pred[normal] != "review").mean()
        ),
        "combined_automatic_accuracy": float(
            np.mean(
                np.where(
                    normal,
                    pred == "review",
                    pred == gt,
                )
            )
        ),
    }

    recalls = []
    for cls in ["broken", "foreign", "bird"]:
        mask = gt == cls
        recall = float(
            (pred[mask] == cls).mean()
        )
        metrics[f"{cls}_recall"] = recall
        recalls.append(recall)

    metrics["macro_recall"] = float(
        np.mean(recalls)
    )

    return metrics


def build_metrics_tables(
    all_rows: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_seed_rows = []

    for method in METHODS:
        for seed in SEEDS:
            sub = all_rows[
                (all_rows["method"] == method)
                & (all_rows["seed"] == seed)
            ]

            row = {
                "method": method,
                "seed": seed,
            }
            row.update(system_metrics(sub))
            per_seed_rows.append(row)

    per_seed = pd.DataFrame(per_seed_rows)

    metric_cols = [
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

    summary_rows = []
    for method in METHODS:
        group = per_seed[
            per_seed["method"] == method
        ]

        row = {
            "method": method,
            "n": len(group),
        }

        for metric in metric_cols:
            row[f"{metric}_mean"] = float(
                group[metric].mean()
            )
            row[f"{metric}_std"] = float(
                group[metric].std(ddof=1)
            )

        summary_rows.append(row)

    return per_seed, pd.DataFrame(summary_rows)


def add_indicators(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    x = frame.copy()

    gt = x["gt_name"].to_numpy(dtype=object)
    pred = x["prediction_name"].to_numpy(dtype=object)

    normal = gt == "normal"
    anomaly = ~normal
    accepted = pred != "review"

    x["combined_correct"] = np.where(
        normal,
        pred == "review",
        pred == gt,
    ).astype(float)

    x["anomaly_accepted"] = (
        anomaly & accepted
    ).astype(float)

    x["accepted_error"] = (
        anomaly
        & accepted
        & (pred != gt)
    ).astype(float)

    x["normal_false_alarm"] = (
        normal & accepted
    ).astype(float)

    for cls in ["broken", "foreign", "bird"]:
        x[f"{cls}_correct"] = (
            (gt == cls)
            & (pred == cls)
        ).astype(float)

    return x


def cluster_delta(
    proposed: pd.DataFrame,
    baseline: pd.DataFrame,
    classes: set[str],
    value_col: str,
) -> pd.Series:
    a = (
        proposed[
            proposed["gt_name"].isin(classes)
        ]
        .groupby("image_key")[value_col]
        .mean()
    )

    b = (
        baseline[
            baseline["gt_name"].isin(classes)
        ]
        .groupby("image_key")[value_col]
        .mean()
    )

    paired = pd.concat(
        [
            a.rename("proposed"),
            b.rename("baseline"),
        ],
        axis=1,
        join="inner",
    ).dropna()

    return (
        paired["proposed"]
        - paired["baseline"]
    )


def bootstrap_ci(
    values: np.ndarray,
    rng: np.random.Generator,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    n = len(values)

    means = np.empty(
        BOOT_N,
        dtype=float,
    )

    chunk = 2000
    start = 0

    while start < BOOT_N:
        k = min(
            chunk,
            BOOT_N - start,
        )

        idx = rng.integers(
            0,
            n,
            size=(k, n),
        )

        means[
            start : start + k
        ] = values[idx].mean(axis=1)

        start += k

    return (
        float(
            np.quantile(
                means,
                0.025,
            )
        ),
        float(
            np.quantile(
                means,
                0.975,
            )
        ),
    )


def signflip_p(
    values: np.ndarray,
    rng: np.random.Generator,
) -> float:
    values = np.asarray(
        values,
        dtype=float,
    )

    obs = abs(
        float(values.mean())
    )

    n = len(values)

    if n <= 18:
        total = 1 << n
        exceed = 0

        for mask in range(total):
            signs = np.ones(
                n,
                dtype=float,
            )

            for j in range(n):
                if (mask >> j) & 1:
                    signs[j] = -1.0

            stat = abs(
                float(
                    np.mean(
                        values * signs
                    )
                )
            )

            if stat >= obs - 1e-15:
                exceed += 1

        return float(
            exceed / total
        )

    exceed = 0
    done = 0
    chunk = 2000

    while done < SIGNFLIP_N:
        k = min(
            chunk,
            SIGNFLIP_N - done,
        )

        signs = rng.choice(
            np.array(
                [-1.0, 1.0]
            ),
            size=(k, n),
        )

        stats = np.abs(
            (
                signs
                * values
            ).mean(axis=1)
        )

        exceed += int(
            np.sum(
                stats >= obs - 1e-15
            )
        )

        done += k

    return float(
        (exceed + 1)
        / (SIGNFLIP_N + 1)
    )


def exact_mcnemar(
    n10: int,
    n01: int,
) -> float:
    n = int(n10 + n01)

    if n == 0:
        return 1.0

    k = min(
        int(n10),
        int(n01),
    )

    tail = (
        sum(
            math.comb(n, i)
            for i in range(k + 1)
        )
        / (2 ** n)
    )

    return float(
        min(
            1.0,
            2.0 * tail,
        )
    )


def paired_statistics(
    all_rows: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ind = add_indicators(
        all_rows
    )

    proposed = ind[
        ind["method"] == "Proposed-A4"
    ].copy()

    specs = [
        (
            "combined_accuracy",
            {
                "normal",
                "broken",
                "foreign",
                "bird",
            },
            "combined_correct",
        ),
        (
            "anomaly_coverage",
            {
                "broken",
                "foreign",
                "bird",
            },
            "anomaly_accepted",
        ),
        (
            "broken_recall",
            {"broken"},
            "broken_correct",
        ),
        (
            "foreign_recall",
            {"foreign"},
            "foreign_correct",
        ),
        (
            "bird_recall",
            {"bird"},
            "bird_correct",
        ),
        (
            "normal_fpr",
            {"normal"},
            "normal_false_alarm",
        ),
        (
            "accepted_error_rate",
            {
                "broken",
                "foreign",
                "bird",
            },
            "accepted_error",
        ),
    ]

    rng = np.random.default_rng(
        RNG_SEED
    )

    rows = []
    mcnemar_rows = []

    for baseline_name in BASELINES:
        baseline = ind[
            ind["method"]
            == baseline_name
        ].copy()

        for metric, classes, value_col in specs:
            delta = cluster_delta(
                proposed,
                baseline,
                classes,
                value_col,
            )

            values = delta.to_numpy(
                dtype=float
            )

            low, high = bootstrap_ci(
                values,
                rng,
            )

            p = signflip_p(
                values,
                rng,
            )

            p_mean = (
                proposed[
                    proposed[
                        "gt_name"
                    ].isin(classes)
                ]
                .groupby(
                    "image_key"
                )[value_col]
                .mean()
                .mean()
            )

            b_mean = (
                baseline[
                    baseline[
                        "gt_name"
                    ].isin(classes)
                ]
                .groupby(
                    "image_key"
                )[value_col]
                .mean()
                .mean()
            )

            rows.append(
                {
                    "comparison":
                        f"Proposed-A4 - {baseline_name}",
                    "metric": metric,
                    "n_image_clusters":
                        len(values),
                    "proposed_mean":
                        float(p_mean),
                    "baseline_mean":
                        float(b_mean),
                    "mean_delta":
                        float(
                            values.mean()
                        ),
                    "ci95_low": low,
                    "ci95_high": high,
                    "signflip_p": p,
                }
            )

        # McNemar on final Combined correctness, per seed.
        for seed in SEEDS:
            a = (
                proposed[
                    proposed["seed"]
                    == seed
                ]
                .set_index(
                    "image_key"
                )["combined_correct"]
                .astype(int)
            )

            b = (
                baseline[
                    baseline["seed"]
                    == seed
                ]
                .set_index(
                    "image_key"
                )["combined_correct"]
                .astype(int)
            )

            pair = pd.concat(
                [
                    a.rename("a"),
                    b.rename("b"),
                ],
                axis=1,
                join="inner",
            ).dropna()

            a_only = int(
                (
                    (pair["a"] == 1)
                    & (pair["b"] == 0)
                ).sum()
            )

            b_only = int(
                (
                    (pair["a"] == 0)
                    & (pair["b"] == 1)
                ).sum()
            )

            mcnemar_rows.append(
                {
                    "comparison":
                        f"Proposed-A4 vs {baseline_name}",
                    "seed": seed,
                    "proposed_only_correct":
                        a_only,
                    "baseline_only_correct":
                        b_only,
                    "exact_mcnemar_p":
                        exact_mcnemar(
                            a_only,
                            b_only,
                        ),
                }
            )

    return (
        pd.DataFrame(rows),
        pd.DataFrame(mcnemar_rows),
    )


def main() -> None:
    random.seed(RNG_SEED)
    np.random.seed(RNG_SEED)

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )
    CACHE.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 118)
    print(
        "Stage11D6-V3 | Final re-inference + paired system comparison"
    )
    print(
        "No training. No threshold retuning."
    )
    print(
        "Fixed decision thresholds: "
        "Broken=0.30, Foreign=0.25, Bird=0.25"
    )
    print(
        "A4 is re-inferred directly from its formal "
        "HN-seg + baseline-det weights."
    )
    print("=" * 118)

    fixed = load_fixed201()

    frames = []

    for seed in SEEDS:
        frames.append(
            infer_a4(
                fixed,
                seed,
            )
        )

    for method in [
        "Fully-YOLOv8m",
        "YOLO11m-180",
        "RTDETR-L-120",
    ]:
        for seed in SEEDS:
            frames.append(
                infer_unified(
                    fixed,
                    method,
                    seed,
                )
            )

    all_rows = pd.concat(
        frames,
        ignore_index=True,
    )

    all_rows.to_csv(
        OUT
        / "all_methods_fixed201_reinference.csv",
        index=False,
        encoding="utf-8-sig",
    )

    per_seed, summary = (
        build_metrics_tables(
            all_rows
        )
    )

    per_seed.to_csv(
        OUT
        / "system_metrics_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary.to_csv(
        OUT
        / "system_metrics_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    paired, mcnemar = (
        paired_statistics(
            all_rows
        )
    )

    paired.to_csv(
        OUT
        / "paired_image_cluster_statistics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    mcnemar.to_csv(
        OUT
        / "paired_mcnemar_combined_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(
        "\n"
        + "=" * 118
    )
    print(
        "FINAL SYSTEM METRICS PER SEED"
    )
    print(
        "=" * 118
    )
    print(
        per_seed.to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 118
    )
    print(
        "FINAL SYSTEM METRICS MEAN / STD"
    )
    print(
        "=" * 118
    )
    print(
        summary.to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 118
    )
    print(
        "PAIRED IMAGE-CLUSTER STATISTICS"
    )
    print(
        "=" * 118
    )
    print(
        paired.to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 118
    )
    print(
        "MCNEMAR ON COMBINED CORRECTNESS"
    )
    print(
        "=" * 118
    )
    print(
        mcnemar.to_string(
            index=False
        )
    )

    print(
        "\nResults:",
        OUT,
    )


if __name__ == "__main__":
    main()
