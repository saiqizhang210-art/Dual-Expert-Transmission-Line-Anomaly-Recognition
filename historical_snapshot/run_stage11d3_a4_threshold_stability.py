from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO


VERSION = "stage11d3_a4_threshold_stability_v1_20260810"

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

STAGE7C = RUNS / "stage7c_3seed_leakage_free_v3"
STAGE9B2A = RUNS / "stage9b2a_matched_seed_pre_hn_baseline_training_v2"
STAGE9B2B = RUNS / "stage9b2b_matched_seed_system_ablation_evaluation_v2"

FIXED_MANIFEST = STAGE9B2B / "fixed_system_test_manifest.csv"
CONFUSION_COUNTS = STAGE9B2B / "confusion_counts_all_variants.csv"

OUT = RUNS / "stage11d3_a4_threshold_stability"

SEEDS = [42, 43, 44]

DEVICE = os.getenv("DEVICE", "0")
SEG_IMGSZ = int(os.getenv("SEG_IMGSZ", "640"))
DET_IMGSZ = int(os.getenv("DET_IMGSZ", "960"))
SEG_BATCH = int(os.getenv("SEG_BATCH", "8"))
DET_BATCH = int(os.getenv("DET_BATCH", "8"))
WORKERS = int(os.getenv("WORKERS", "8"))
LOW_CONF = float(os.getenv("LOW_CONF", "0.001"))
NMS_IOU = float(os.getenv("NMS_IOU", "0.70"))
REUSE_CACHE = int(os.getenv("REUSE_CACHE", "1"))

# Fixed formal operating point. DO NOT optimize these on fixed201.
TAU_B0 = float(os.getenv("TAU_B0", "0.30"))
TAU_F0 = float(os.getenv("TAU_F0", "0.25"))
TAU_N0 = float(os.getenv("TAU_N0", "0.25"))

TAU_B_GRID = [0.20, 0.25, 0.30, 0.35, 0.40]
TAU_F_GRID = [0.15, 0.20, 0.25, 0.30, 0.35]
TAU_N_GRID = [0.15, 0.20, 0.25, 0.30, 0.35]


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
        mapping[str(row["gt"]).strip()] = normalize_class(
            row["gt_name"]
        )

    return mapping


def load_fixed201() -> pd.DataFrame:
    require(FIXED_MANIFEST)
    frame = pd.read_csv(FIXED_MANIFEST).copy()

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

    if len(frame) != 201:
        print(
            f"WARNING: expected 201 fixed images, found {len(frame)}"
        )

    return frame


def env_path(name: str) -> Path | None:
    value = os.getenv(name, "").strip()
    if not value:
        return None
    return Path(value)


def discover_stage7c_seg(seed: int) -> Path:
    override = env_path(
        f"A4_SEG_SEED{seed}"
    )

    if override is not None:
        require(override)
        return override

    candidates = []

    for path in STAGE7C.rglob("best.pt"):
        s = str(path).lower()

        seed_match = (
            f"seed_{seed}" in s
            or f"seed{seed}" in s
        )

        seg_match = (
            "seg" in s
            or "broken" in s
        )

        if seed_match and seg_match:
            candidates.append(path)

    if not candidates:
        raise FileNotFoundError(
            "Cannot auto-discover A4 Stage7C segmentation weight "
            f"for seed={seed}. Set A4_SEG_SEED{seed}=..."
        )

    def score(path: Path) -> tuple[int, int]:
        s = str(path).lower()
        points = 0

        if "stage7c" in s:
            points += 100
        if "hn" in s:
            points += 30
        if "seg" in s:
            points += 20
        if "train" in s:
            points += 5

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
        f"A4 seg seed={seed} auto-selected:",
        candidates[0],
    )

    if len(candidates) > 1:
        print(
            "  other candidates:",
            *candidates[1:4],
            sep="\n  ",
        )

    return candidates[0]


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


def class_id_map(model: YOLO) -> dict[str, int]:
    names = model.names

    if isinstance(names, list):
        items = enumerate(names)
    else:
        items = names.items()

    output = {}

    for key, value in items:
        normalized = normalize_class(value)

        if normalized in {
            "foreign",
            "bird",
            "broken",
        }:
            output[normalized] = int(key)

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

    return (
        float(values.max())
        if len(values)
        else 0.0
    )


def infer_seed_scores(
    seed: int,
    fixed: pd.DataFrame,
) -> pd.DataFrame:
    cache = (
        OUT
        / "branch_score_cache"
        / f"seed_{seed}.csv"
    )

    if (
        REUSE_CACHE
        and cache.is_file()
    ):
        frame = pd.read_csv(cache)

        needed = {
            "seed",
            "image_path",
            "gt_name",
            "score_broken",
            "score_foreign",
            "score_bird",
        }

        if needed.issubset(
            frame.columns
        ):
            print(
                f"Reuse score cache: {cache}"
            )
            return frame

    seg_weight = discover_stage7c_seg(seed)
    det_weight = a4_det_weight(seed)

    seg_model = YOLO(str(seg_weight))
    det_model = YOLO(str(det_weight))

    seg_ids = class_id_map(seg_model)
    det_ids = class_id_map(det_model)

    broken_id = seg_ids.get("broken", 0)

    if "foreign" not in det_ids:
        # Historical 2-class detector normally uses
        # 0=foreign_object, 1=bird_nest.
        det_ids["foreign"] = 0

    if "bird" not in det_ids:
        det_ids["bird"] = 1

    paths = fixed[
        "image_path"
    ].astype(str).tolist()

    print(
        f"seed={seed}: infer SEG scores..."
    )
    seg_results = seg_model.predict(
        source=paths,
        imgsz=SEG_IMGSZ,
        batch=SEG_BATCH,
        device=DEVICE,
        workers=WORKERS,
        conf=LOW_CONF,
        iou=NMS_IOU,
        max_det=300,
        half=True,
        save=False,
        verbose=False,
        stream=True,
    )

    broken_scores = []

    for result in seg_results:
        broken_scores.append(
            max_confidence(
                result,
                broken_id,
            )
        )

    print(
        f"seed={seed}: infer DET scores..."
    )
    det_results = det_model.predict(
        source=paths,
        imgsz=DET_IMGSZ,
        batch=DET_BATCH,
        device=DEVICE,
        workers=WORKERS,
        conf=LOW_CONF,
        iou=NMS_IOU,
        max_det=300,
        half=True,
        save=False,
        verbose=False,
        stream=True,
    )

    foreign_scores = []
    bird_scores = []

    for result in det_results:
        foreign_scores.append(
            max_confidence(
                result,
                det_ids["foreign"],
            )
        )
        bird_scores.append(
            max_confidence(
                result,
                det_ids["bird"],
            )
        )

    frame = fixed[
        [
            "image_path",
            "gt_name",
        ]
    ].copy()

    frame.insert(
        0,
        "seed",
        seed,
    )

    frame["score_broken"] = broken_scores
    frame["score_foreign"] = foreign_scores
    frame["score_bird"] = bird_scores

    frame["seg_weight"] = str(seg_weight)
    frame["det_weight"] = str(det_weight)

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


def predict_name(
    score_b: float,
    score_f: float,
    score_n: float,
    tau_b: float,
    tau_f: float,
    tau_n: float,
) -> str:
    candidates = []

    if score_b >= tau_b:
        candidates.append(
            ("broken", score_b)
        )

    if score_f >= tau_f:
        candidates.append(
            ("foreign", score_f)
        )

    if score_n >= tau_n:
        candidates.append(
            ("bird", score_n)
        )

    if not candidates:
        return "review"

    # Formal winner rule:
    # raw maximum confidence among classes passing their fixed gates.
    candidates.sort(
        key=lambda x: x[1],
        reverse=True,
    )

    return candidates[0][0]


def evaluate(
    frame: pd.DataFrame,
    tau_b: float,
    tau_f: float,
    tau_n: float,
) -> dict[str, float]:
    pred = [
        predict_name(
            row.score_broken,
            row.score_foreign,
            row.score_bird,
            tau_b,
            tau_f,
            tau_n,
        )
        for row in frame.itertuples()
    ]

    gt = frame[
        "gt_name"
    ].to_numpy(dtype=object)
    pred = np.asarray(
        pred,
        dtype=object,
    )

    anomaly = gt != "normal"
    normal = gt == "normal"

    accepted = (
        pred[anomaly]
        != "review"
    )

    anomaly_coverage = float(
        accepted.mean()
    )

    accepted_count = int(
        accepted.sum()
    )

    if accepted_count:
        accepted_gt = gt[
            anomaly
        ][accepted]
        accepted_pred = pred[
            anomaly
        ][accepted]

        accepted_correct = (
            accepted_pred
            == accepted_gt
        )

        selective_accuracy = float(
            accepted_correct.mean()
        )

        accepted_errors = int(
            (~accepted_correct).sum()
        )
    else:
        selective_accuracy = math.nan
        accepted_errors = 0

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

    correct_anomaly = int(
        (
            pred[anomaly]
            == gt[anomaly]
        ).sum()
    )

    correct_normal = int(
        (
            pred[normal]
            == "review"
        ).sum()
    )

    combined = (
        correct_anomaly
        + correct_normal
    ) / len(frame)

    return {
        "anomaly_coverage": anomaly_coverage,
        "selective_accuracy": selective_accuracy,
        "accepted_errors": accepted_errors,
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
            combined
        ),
    }


def one_factor_rows(
    all_scores: pd.DataFrame,
) -> pd.DataFrame:
    sweeps = {
        "tau_broken": (
            TAU_B_GRID,
            TAU_B0,
        ),
        "tau_foreign": (
            TAU_F_GRID,
            TAU_F0,
        ),
        "tau_bird": (
            TAU_N_GRID,
            TAU_N0,
        ),
    }

    rows = []

    for parameter, (
        values,
        default_value,
    ) in sweeps.items():
        for value in values:
            for seed in SEEDS:
                seed_frame = all_scores[
                    all_scores["seed"].eq(
                        seed
                    )
                ]

                tau_b = (
                    value
                    if parameter
                    == "tau_broken"
                    else TAU_B0
                )

                tau_f = (
                    value
                    if parameter
                    == "tau_foreign"
                    else TAU_F0
                )

                tau_n = (
                    value
                    if parameter
                    == "tau_bird"
                    else TAU_N0
                )

                metrics = evaluate(
                    seed_frame,
                    tau_b,
                    tau_f,
                    tau_n,
                )

                row = {
                    "parameter": parameter,
                    "value": float(value),
                    "default_value": float(
                        default_value
                    ),
                    "is_default": bool(
                        abs(
                            value
                            - default_value
                        )
                        < 1e-12
                    ),
                    "seed": seed,
                    "tau_broken": tau_b,
                    "tau_foreign": tau_f,
                    "tau_bird": tau_n,
                }

                row.update(metrics)
                rows.append(row)

    return pd.DataFrame(rows)


def mean_std(
    frame: pd.DataFrame,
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
        parameter,
        value,
        default_value,
        is_default,
    ), group in frame.groupby(
        [
            "parameter",
            "value",
            "default_value",
            "is_default",
        ],
        sort=False,
    ):
        row = {
            "parameter": parameter,
            "value": value,
            "default_value": default_value,
            "is_default": is_default,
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

    return pd.DataFrame(rows)


def local_stability(
    summary: pd.DataFrame,
) -> pd.DataFrame:
    metrics = [
        "combined_automatic_accuracy_mean",
        "anomaly_coverage_mean",
        "selective_accuracy_mean",
        "normal_fpr_mean",
        "broken_recall_mean",
        "foreign_recall_mean",
        "bird_recall_mean",
    ]

    rows = []

    for parameter, group in summary.groupby(
        "parameter"
    ):
        default = group[
            group["is_default"]
        ]

        if len(default) != 1:
            raise RuntimeError(
                f"{parameter}: default row count={len(default)}"
            )

        default = default.iloc[0]

        # local neighborhood = default ±0.05 when available
        local = group[
            (
                group["value"]
                - float(
                    default["value"]
                )
            ).abs()
            <= 0.0500001
        ].copy()

        row = {
            "parameter": parameter,
            "default_value": float(
                default["value"]
            ),
            "n_local_points": len(local),
        }

        for metric in metrics:
            base = float(
                default[metric]
            )

            delta = (
                pd.to_numeric(
                    local[metric],
                    errors="coerce",
                )
                - base
            )

            row[
                f"{metric}_max_abs_delta_local"
            ] = float(
                delta.abs().max()
            )

            row[
                f"{metric}_local_min"
            ] = float(
                pd.to_numeric(
                    local[metric],
                    errors="coerce",
                ).min()
            )

            row[
                f"{metric}_local_max"
            ] = float(
                pd.to_numeric(
                    local[metric],
                    errors="coerce",
                ).max()
            )

        rows.append(row)

    return pd.DataFrame(rows)


def plot_metric(
    summary: pd.DataFrame,
    metric: str,
    ylabel: str,
    filename: str,
) -> None:
    label_map = {
        "tau_broken": "Broken threshold",
        "tau_foreign": "Foreign-object threshold",
        "tau_bird": "Bird-nest threshold",
    }

    fig, ax = plt.subplots(
        figsize=(7.2, 5.0)
    )

    for parameter in [
        "tau_broken",
        "tau_foreign",
        "tau_bird",
    ]:
        group = (
            summary[
                summary[
                    "parameter"
                ].eq(parameter)
            ]
            .sort_values(
                "value"
            )
        )

        ax.plot(
            group["value"],
            group[metric],
            marker="o",
            linewidth=1.8,
            label=label_map[
                parameter
            ],
        )

        default = group[
            group["is_default"]
        ]

        if len(default) == 1:
            ax.scatter(
                default["value"],
                default[metric],
                s=80,
                marker="*",
                zorder=5,
            )

    ax.set_xlabel(
        "Class-specific confidence threshold"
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


def write_json(
    path: Path,
    value: Any,
) -> None:
    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    fixed = load_fixed201()

    score_frames = []

    for seed in SEEDS:
        score_frames.append(
            infer_seed_scores(
                seed,
                fixed,
            )
        )

    all_scores = pd.concat(
        score_frames,
        ignore_index=True,
    )

    all_scores.to_csv(
        OUT
        / "a4_fixed201_branch_scores_all_seeds.csv",
        index=False,
        encoding="utf-8-sig",
    )

    per_seed = one_factor_rows(
        all_scores
    )

    summary = mean_std(
        per_seed
    )

    stability = local_stability(
        summary
    )

    per_seed.to_csv(
        OUT
        / "threshold_sensitivity_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary.to_csv(
        OUT
        / "threshold_sensitivity_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    stability.to_csv(
        OUT
        / "threshold_local_stability_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plot_metric(
        summary,
        "combined_automatic_accuracy_mean",
        "Combined automatic accuracy",
        "fig_d3_combined_accuracy_vs_threshold.png",
    )

    plot_metric(
        summary,
        "normal_fpr_mean",
        "Normal false-positive rate",
        "fig_d3_normal_fpr_vs_threshold.png",
    )

    plot_metric(
        summary,
        "anomaly_coverage_mean",
        "Anomaly coverage",
        "fig_d3_coverage_vs_threshold.png",
    )

    plot_metric(
        summary,
        "selective_accuracy_mean",
        "Selective accuracy",
        "fig_d3_selective_accuracy_vs_threshold.png",
    )

    plot_metric(
        summary,
        "broken_recall_mean",
        "Broken-strand recall",
        "fig_d3_broken_recall_vs_threshold.png",
    )

    metadata = {
        "version": VERSION,
        "experiment": (
            "A4 class-specific threshold stability analysis"
        ),
        "formal_default_thresholds": {
            "broken": TAU_B0,
            "foreign": TAU_F0,
            "bird": TAU_N0,
        },
        "one_factor_grids": {
            "broken": TAU_B_GRID,
            "foreign": TAU_F_GRID,
            "bird": TAU_N_GRID,
        },
        "important_interpretation": [
            (
                "The fixed201 set is used only for descriptive "
                "post-hoc sensitivity/stability characterization."
            ),
            (
                "The formal operating point remains "
                "0.30/0.25/0.25 and must not be replaced by the "
                "best-performing point on fixed201."
            ),
            (
                "Only one class threshold is varied at a time; "
                "the other two remain at the predetermined formal values."
            ),
            (
                "Winner rule is the raw maximum confidence among "
                "classes that pass their class-specific thresholds."
            ),
        ],
    }

    write_json(
        OUT
        / "stage11d3_metadata.json",
        metadata,
    )

    print(
        "\n"
        + "=" * 110
    )
    print(
        "THRESHOLD SENSITIVITY MEAN/STD"
    )
    print(
        "=" * 110
    )

    columns = [
        "parameter",
        "value",
        "is_default",
        "combined_automatic_accuracy_mean",
        "anomaly_coverage_mean",
        "selective_accuracy_mean",
        "normal_fpr_mean",
        "broken_recall_mean",
        "foreign_recall_mean",
        "bird_recall_mean",
    ]

    print(
        summary[
            columns
        ].to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 110
    )
    print(
        "LOCAL STABILITY AROUND FORMAL DEFAULT (±0.05)"
    )
    print(
        "=" * 110
    )

    print(
        stability.to_string(
            index=False
        )
    )

    print(
        "\nResults:",
        OUT,
    )


if __name__ == "__main__":
    main()
