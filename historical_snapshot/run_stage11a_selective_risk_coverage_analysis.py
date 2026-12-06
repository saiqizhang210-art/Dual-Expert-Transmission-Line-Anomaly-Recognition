from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

VERSION = "stage11a_v1_20260808"

ROOT = Path("/root/autodl-tmp")
SOURCE_ROOT = Path(
    os.getenv(
        "SOURCE_ROOT",
        str(ROOT / "runs" / "stage9b2b_matched_seed_system_ablation_evaluation_v2"),
    )
)
OUT = Path(
    os.getenv(
        "OUT",
        str(ROOT / "runs" / "stage11a_selective_risk_coverage_analysis"),
    )
)

TARGET_VARIANTS = [
    x.strip().upper()
    for x in os.getenv("TARGET_VARIANTS", "A3,A4,A5,A7").split(",")
    if x.strip()
]
TARGET_SEEDS = [
    int(x.strip())
    for x in os.getenv("TARGET_SEEDS", "42,43,44").split(",")
    if x.strip()
]

TAU_B = float(os.getenv("TAU_B", "0.30"))
TAU_F = float(os.getenv("TAU_F", "0.25"))
TAU_N = float(os.getenv("TAU_N", "0.25"))

BUFFER_MIN = float(os.getenv("BUFFER_MIN", "0.00"))
BUFFER_MAX = float(os.getenv("BUFFER_MAX", "0.60"))
BUFFER_STEP = float(os.getenv("BUFFER_STEP", "0.01"))

INPUT_CSV = os.getenv("INPUT_CSV", "").strip()
TRUE_LABEL_MAP_RAW = os.getenv("TRUE_LABEL_MAP", "").strip()

CLASS_ORDER = ["broken", "foreign", "bird"]

IMAGE_ALIASES = [
    "image_path", "img_path", "file_path", "filepath", "path",
    "image", "filename", "file",
]
TRUE_LABEL_ALIASES = [
    "true_label", "gt_label", "ground_truth", "ground_truth_label",
    "y_true", "target_label", "target", "label_true", "class_true",
]
VARIANT_ALIASES = [
    "variant", "ablation", "config", "configuration", "setting", "method",
]
SEED_ALIASES = ["seed", "random_seed", "run_seed"]

BROKEN_SCORE_ALIASES = [
    "broken_score", "broken_conf", "broken_confidence",
    "broken_strand_score", "score_b", "b_score", "seg_score",
    "seg_conf", "seg_confidence", "max_seg_conf", "max_seg_score",
]
FOREIGN_SCORE_ALIASES = [
    "foreign_score", "foreign_conf", "foreign_confidence",
    "foreign_object_score", "score_f", "f_score",
    "det_foreign_score", "foreign_max_conf",
]
BIRD_SCORE_ALIASES = [
    "bird_score", "bird_conf", "bird_confidence",
    "bird_nest_score", "score_n", "n_score",
    "det_bird_score", "bird_max_conf", "nest_score", "nest_conf",
]

TRUE_BROKEN_ALIASES = ["is_broken", "gt_broken", "true_broken", "broken_gt"]
TRUE_FOREIGN_ALIASES = ["is_foreign", "gt_foreign", "true_foreign", "foreign_gt"]
TRUE_BIRD_ALIASES = ["is_bird", "gt_bird", "true_bird", "bird_gt", "is_nest"]
TRUE_NORMAL_ALIASES = ["is_normal", "gt_normal", "true_normal", "normal_gt"]

STRING_LABEL_MAP = {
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
}


def norm_col(value: str) -> str:
    value = str(value).strip().lower()
    value = re.sub(r"[^a-z0-9_\u4e00-\u9fff]+", "_", value)
    return re.sub(r"_+", "_", value).strip("_")


def first_matching_column(columns: list[str], aliases: list[str]) -> str | None:
    normalized = {norm_col(col): col for col in columns}
    for alias in aliases:
        key = norm_col(alias)
        if key in normalized:
            return normalized[key]
    return None


def parse_seed_from_path(path: Path) -> int | None:
    text = str(path).lower()
    for pattern in [r"seed[_\- ]?(\d+)", r"/(\d{2})/"]:
        match = re.search(pattern, text)
        if match:
            value = int(match.group(1))
            if value in TARGET_SEEDS:
                return value
    return None


def parse_variant_from_path(path: Path) -> str | None:
    match = re.search(r"(?<![A-Z0-9])(A[1-7])(?![A-Z0-9])", str(path).upper())
    return match.group(1) if match else None


def parse_bool(value: Any) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "t", "positive"}


def parse_true_label_map() -> dict[str, str]:
    if not TRUE_LABEL_MAP_RAW:
        return {}
    parsed = json.loads(TRUE_LABEL_MAP_RAW)
    if not isinstance(parsed, dict):
        raise ValueError("TRUE_LABEL_MAP必须是JSON字典")
    return {str(k).strip(): str(v).strip().lower() for k, v in parsed.items()}


def normalize_label(value: Any, numeric_map: dict[str, str]) -> str | None:
    if pd.isna(value):
        return None
    raw = str(value).strip()
    if raw in numeric_map:
        mapped = numeric_map[raw]
        if mapped not in {"broken", "foreign", "bird", "normal"}:
            raise ValueError(f"TRUE_LABEL_MAP包含未知类别：{mapped}")
        return mapped
    text = re.sub(r"[\s\-]+", "_", raw.lower())
    if text in STRING_LABEL_MAP:
        return STRING_LABEL_MAP[text]
    if re.fullmatch(r"-?\d+(?:\.0+)?", text):
        return None
    return STRING_LABEL_MAP.get(text)


def inspect_csv(path: Path) -> dict[str, Any]:
    try:
        sample = pd.read_csv(path, nrows=5)
    except Exception as exc:
        return {
            "path": str(path), "readable": False, "error": repr(exc),
            "n_columns": 0, "columns": "", "score_alias_hits": 0,
            "has_true_label": False, "has_image": False,
            "seed_from_path": parse_seed_from_path(path),
            "variant_from_path": parse_variant_from_path(path),
        }

    columns = list(sample.columns)
    score_hits = sum(
        first_matching_column(columns, aliases) is not None
        for aliases in [BROKEN_SCORE_ALIASES, FOREIGN_SCORE_ALIASES, BIRD_SCORE_ALIASES]
    )
    has_true_label = (
        first_matching_column(columns, TRUE_LABEL_ALIASES) is not None
        or all(
            first_matching_column(columns, aliases) is not None
            for aliases in [
                TRUE_BROKEN_ALIASES, TRUE_FOREIGN_ALIASES,
                TRUE_BIRD_ALIASES, TRUE_NORMAL_ALIASES
            ]
        )
    )
    return {
        "path": str(path), "readable": True, "error": "",
        "n_columns": len(columns),
        "columns": " | ".join(str(c) for c in columns),
        "score_alias_hits": score_hits,
        "has_true_label": has_true_label,
        "has_image": first_matching_column(columns, IMAGE_ALIASES) is not None,
        "seed_from_path": parse_seed_from_path(path),
        "variant_from_path": parse_variant_from_path(path),
    }


def discover_csvs() -> list[Path]:
    if INPUT_CSV:
        path = Path(INPUT_CSV)
        if not path.is_file():
            raise FileNotFoundError(path)
        return [path]
    if not SOURCE_ROOT.is_dir():
        raise FileNotFoundError(SOURCE_ROOT)
    return sorted(SOURCE_ROOT.rglob("*.csv"))


def build_candidate_report(paths: list[Path]) -> list[dict[str, Any]]:
    rows = [inspect_csv(path) for path in paths]
    rows.sort(
        key=lambda row: (
            int(row["score_alias_hits"]),
            int(row["has_true_label"]),
            int(row["has_image"]),
            int(row["n_columns"]),
        ),
        reverse=True,
    )
    return rows


def load_and_normalize_table(
    path: Path,
    numeric_map: dict[str, str],
) -> pd.DataFrame | None:
    try:
        frame = pd.read_csv(path)
    except Exception:
        return None
    if frame.empty:
        return None

    columns = list(frame.columns)
    image_col = first_matching_column(columns, IMAGE_ALIASES)
    true_col = first_matching_column(columns, TRUE_LABEL_ALIASES)
    variant_col = first_matching_column(columns, VARIANT_ALIASES)
    seed_col = first_matching_column(columns, SEED_ALIASES)

    broken_col = first_matching_column(columns, BROKEN_SCORE_ALIASES)
    foreign_col = first_matching_column(columns, FOREIGN_SCORE_ALIASES)
    bird_col = first_matching_column(columns, BIRD_SCORE_ALIASES)

    if image_col is None or not all([broken_col, foreign_col, bird_col]):
        return None

    out = pd.DataFrame()
    out["image_path"] = frame[image_col].astype(str)

    if true_col is not None:
        out["true_label"] = [
            normalize_label(value, numeric_map)
            for value in frame[true_col]
        ]
    else:
        bcol = first_matching_column(columns, TRUE_BROKEN_ALIASES)
        fcol = first_matching_column(columns, TRUE_FOREIGN_ALIASES)
        ncol = first_matching_column(columns, TRUE_BIRD_ALIASES)
        normal_col = first_matching_column(columns, TRUE_NORMAL_ALIASES)
        if not all([bcol, fcol, ncol, normal_col]):
            return None

        labels = []
        for _, row in frame.iterrows():
            flags = {
                "broken": parse_bool(row[bcol]),
                "foreign": parse_bool(row[fcol]),
                "bird": parse_bool(row[ncol]),
                "normal": parse_bool(row[normal_col]),
            }
            active = [name for name, flag in flags.items() if flag]
            labels.append(active[0] if len(active) == 1 else None)
        out["true_label"] = labels

    if variant_col is not None:
        out["variant"] = frame[variant_col].astype(str).str.upper().str.strip()
    else:
        variant = parse_variant_from_path(path)
        if variant is None:
            return None
        out["variant"] = variant

    if seed_col is not None:
        out["seed"] = pd.to_numeric(frame[seed_col], errors="coerce")
    else:
        seed = parse_seed_from_path(path)
        if seed is None:
            return None
        out["seed"] = seed

    out["broken_score"] = pd.to_numeric(frame[broken_col], errors="coerce")
    out["foreign_score"] = pd.to_numeric(frame[foreign_col], errors="coerce")
    out["bird_score"] = pd.to_numeric(frame[bird_col], errors="coerce")
    out["source_csv"] = str(path)

    out = out[
        out["variant"].isin(TARGET_VARIANTS)
        & out["seed"].isin(TARGET_SEEDS)
    ].copy()
    out = out.dropna(
        subset=["seed", "broken_score", "foreign_score", "bird_score"]
    )
    out["seed"] = out["seed"].astype(int)
    return out


def collect_prediction_rows(
    paths: list[Path],
    numeric_map: dict[str, str],
) -> pd.DataFrame:
    frames = []
    for path in paths:
        normalized = load_and_normalize_table(path, numeric_map)
        if normalized is not None and not normalized.empty:
            frames.append(normalized)
    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined["_label_valid"] = combined["true_label"].notna().astype(int)
    combined = combined.sort_values(
        ["seed", "variant", "image_path", "_label_valid"],
        ascending=[True, True, True, False],
    )
    combined = combined.drop_duplicates(
        subset=["seed", "variant", "image_path"],
        keep="first",
    )
    return combined.drop(columns=["_label_valid"]).reset_index(drop=True)


def validate_prediction_table(frame: pd.DataFrame) -> None:
    if frame.empty:
        raise RuntimeError("未找到可用于风险-覆盖率分析的逐图分数表")

    missing_labels = int(frame["true_label"].isna().sum())
    if missing_labels:
        frame[frame["true_label"].isna()].head(50).to_csv(
            OUT / "rows_with_unresolved_true_labels.csv",
            index=False,
            encoding="utf-8-sig",
        )
        raise RuntimeError(
            f"有{missing_labels}行真实标签无法解析。"
            "若标签是数字，请通过TRUE_LABEL_MAP提供映射。"
        )

    expected = {
        (seed, variant)
        for seed in TARGET_SEEDS
        for variant in TARGET_VARIANTS
    }
    counts = frame.groupby(["seed", "variant"]).size().reset_index(name="n")
    counts.to_csv(
        OUT / "prediction_group_counts.csv",
        index=False,
        encoding="utf-8-sig",
    )
    actual = set(zip(counts["seed"], counts["variant"]))
    missing = sorted(expected - actual)
    if missing:
        raise RuntimeError(
            "逐图预测表缺少："
            + ", ".join(f"seed{seed}-{variant}" for seed, variant in missing)
        )


def add_reliability_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()

    out["margin_broken"] = (out["broken_score"] - TAU_B) / (1.0 - TAU_B)
    out["margin_foreign"] = (out["foreign_score"] - TAU_F) / (1.0 - TAU_F)
    out["margin_bird"] = (out["bird_score"] - TAU_N) / (1.0 - TAU_N)

    matrix = out[
        ["margin_broken", "margin_foreign", "margin_bird"]
    ].to_numpy(dtype=float)

    order = np.argsort(matrix, axis=1)
    top_idx = order[:, -1]
    second_idx = order[:, -2]
    rows = np.arange(len(out))

    out["top_class"] = np.asarray(CLASS_ORDER, dtype=object)[top_idx]
    out["top_margin"] = matrix[rows, top_idx]
    out["second_margin"] = matrix[rows, second_idx]
    out["conflict_gap"] = out["top_margin"] - out["second_margin"]
    out["base_pass"] = out["top_margin"] >= 0.0
    return out


def evaluate_group(group: pd.DataFrame, safety_buffer: float) -> dict[str, Any]:
    accepted = group["top_margin"].to_numpy(dtype=float) >= safety_buffer
    truth = group["true_label"].to_numpy(dtype=object)
    pred = group["top_class"].to_numpy(dtype=object)

    is_normal = truth == "normal"
    is_anomaly = ~is_normal
    correct = pred == truth

    n = len(group)
    n_accept = int(accepted.sum())
    n_review = n - n_accept
    n_normal = int(is_normal.sum())
    n_anomaly = int(is_anomaly.sum())

    accepted_correct = int(np.sum(accepted & correct))
    accepted_errors = int(np.sum(accepted & ~correct))
    normal_fp = int(np.sum(accepted & is_normal))
    anomaly_accepted = int(np.sum(accepted & is_anomaly))
    anomaly_correct = int(np.sum(accepted & is_anomaly & correct))

    result = {
        "safety_buffer": float(safety_buffer),
        "n_total": n,
        "n_accepted": n_accept,
        "n_review": n_review,
        "coverage": n_accept / n if n else math.nan,
        "review_rate": n_review / n if n else math.nan,
        "selective_accuracy": accepted_correct / n_accept if n_accept else math.nan,
        "selective_risk": accepted_errors / n_accept if n_accept else math.nan,
        "accepted_errors": accepted_errors,
        "normal_images": n_normal,
        "normal_fp": normal_fp,
        "normal_fpr": normal_fp / n_normal if n_normal else math.nan,
        "anomaly_images": n_anomaly,
        "anomaly_accepted": anomaly_accepted,
        "anomaly_coverage": anomaly_accepted / n_anomaly if n_anomaly else math.nan,
        "anomaly_correct_recall": anomaly_correct / n_anomaly if n_anomaly else math.nan,
    }

    for class_name in CLASS_ORDER:
        mask = truth == class_name
        denominator = int(mask.sum())
        numerator = int(np.sum(mask & accepted & correct))
        result[f"{class_name}_recall"] = (
            numerator / denominator if denominator else math.nan
        )

    return result


def build_curves(frame: pd.DataFrame) -> pd.DataFrame:
    buffers = np.arange(
        BUFFER_MIN,
        BUFFER_MAX + BUFFER_STEP / 2.0,
        BUFFER_STEP,
    )
    rows = []
    for (seed, variant), group in frame.groupby(["seed", "variant"]):
        for value in buffers:
            row = evaluate_group(group, float(value))
            row["seed"] = int(seed)
            row["variant"] = str(variant)
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_curves(curves: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "coverage", "review_rate", "selective_accuracy", "selective_risk",
        "accepted_errors", "normal_fpr", "normal_fp",
        "anomaly_coverage", "anomaly_correct_recall",
        "broken_recall", "foreign_recall", "bird_recall",
    ]

    rows = []
    for (variant, safety_buffer), group in curves.groupby(
        ["variant", "safety_buffer"]
    ):
        row = {
            "variant": variant,
            "safety_buffer": safety_buffer,
            "n_seeds": int(group["seed"].nunique()),
        }
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1))
        rows.append(row)

    return pd.DataFrame(rows).sort_values(
        ["variant", "safety_buffer"]
    ).reset_index(drop=True)


def plot_curve(
    summary: pd.DataFrame,
    x_col: str,
    y_mean_col: str,
    y_std_col: str,
    xlabel: str,
    ylabel: str,
    title: str,
    filename: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 5.4))

    for variant in TARGET_VARIANTS:
        data = summary[summary["variant"] == variant].copy()
        if data.empty:
            continue
        data = data.sort_values(x_col)
        x = data[x_col].to_numpy(dtype=float)
        y = data[y_mean_col].to_numpy(dtype=float)
        std = data[y_std_col].to_numpy(dtype=float)

        ax.plot(x, y, linewidth=1.6, label=variant)
        ax.fill_between(x, y - std, y + std, alpha=0.12)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 110)
    print("Stage 11A 选择性风险-覆盖率分析")
    print("=" * 110)
    print(f"脚本版本：{VERSION}")
    print(f"源目录：{SOURCE_ROOT}")
    print(f"输出目录：{OUT}")
    print(f"方案：{TARGET_VARIANTS}")
    print(f"种子：{TARGET_SEEDS}")
    print(f"固定阈值：B={TAU_B}, F={TAU_F}, N={TAU_N}")
    print("本阶段只做后验风险-覆盖率表征，不重新选择固定测试阈值。")

    numeric_map = parse_true_label_map()
    paths = discover_csvs()

    candidates = build_candidate_report(paths)
    pd.DataFrame(candidates).to_csv(
        OUT / "candidate_tables.csv",
        index=False,
        encoding="utf-8-sig",
    )

    predictions = collect_prediction_rows(paths, numeric_map)

    if predictions.empty:
        print("未自动识别到含B/F/N逐图分数的CSV。")
        print(f"候选表：{OUT / 'candidate_tables.csv'}")
        raise SystemExit(2)

    validate_prediction_table(predictions)
    predictions = add_reliability_features(predictions)
    predictions.to_csv(
        OUT / "normalized_per_image_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    curves = build_curves(predictions)
    curves.to_csv(
        OUT / "risk_coverage_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = summarize_curves(curves)
    summary.to_csv(
        OUT / "risk_coverage_summary_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    base = curves[np.isclose(curves["safety_buffer"], 0.0)].copy()
    base = base.sort_values(["variant", "seed"]).reset_index(drop=True)
    base.to_csv(
        OUT / "base_operating_point_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plot_curve(
        summary,
        "coverage_mean",
        "selective_accuracy_mean",
        "selective_accuracy_std",
        "Coverage",
        "Selective Accuracy",
        "Coverage–Selective Accuracy",
        "fig_coverage_vs_selective_accuracy.png",
    )
    plot_curve(
        summary,
        "coverage_mean",
        "selective_risk_mean",
        "selective_risk_std",
        "Coverage",
        "Selective Risk",
        "Coverage–Selective Risk",
        "fig_coverage_vs_selective_risk.png",
    )
    plot_curve(
        summary,
        "review_rate_mean",
        "normal_fpr_mean",
        "normal_fpr_std",
        "Review Rate",
        "Normal FPR",
        "Review Rate–Normal FPR",
        "fig_review_rate_vs_normal_fpr.png",
    )
    plot_curve(
        summary,
        "safety_buffer",
        "accepted_errors_mean",
        "accepted_errors_std",
        "Post-hoc Safety Buffer",
        "Accepted Errors",
        "Safety Buffer–Accepted Errors",
        "fig_safety_buffer_vs_accepted_errors.png",
    )

    metadata = {
        "version": VERSION,
        "source_root": str(SOURCE_ROOT),
        "target_variants": TARGET_VARIANTS,
        "target_seeds": TARGET_SEEDS,
        "thresholds": {"broken": TAU_B, "foreign": TAU_F, "bird": TAU_N},
        "buffer_grid": {
            "min": BUFFER_MIN,
            "max": BUFFER_MAX,
            "step": BUFFER_STEP,
        },
        "n_prediction_rows": int(len(predictions)),
        "fixed_test_rethresholding_allowed": False,
        "interpretation": (
            "These curves are descriptive post-hoc analyses. "
            "Do not use them to retune the deployed class thresholds on the fixed test set."
        ),
    }
    (OUT / "stage11a_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print()
    print("=" * 110)
    print("Stage 11A 当前固定工作点（safety_buffer=0）")
    print("=" * 110)

    for variant in TARGET_VARIANTS:
        rows = base[base["variant"] == variant]
        if rows.empty:
            continue
        print(
            f"{variant} | "
            f"Coverage={rows['coverage'].mean():.6f}±{rows['coverage'].std(ddof=1):.6f} | "
            f"SelectiveAcc={rows['selective_accuracy'].mean():.6f}±"
            f"{rows['selective_accuracy'].std(ddof=1):.6f} | "
            f"AcceptedErrors={rows['accepted_errors'].mean():.3f}±"
            f"{rows['accepted_errors'].std(ddof=1):.3f} | "
            f"NormalFPR={rows['normal_fpr'].mean():.6f}±"
            f"{rows['normal_fpr'].std(ddof=1):.6f} | "
            f"AnomalyCoverage={rows['anomaly_coverage'].mean():.6f}±"
            f"{rows['anomaly_coverage'].std(ddof=1):.6f}"
        )

    print()
    print("结果目录：", OUT)
    for name in [
        "candidate_tables.csv",
        "normalized_per_image_predictions.csv",
        "risk_coverage_per_seed.csv",
        "risk_coverage_summary_mean_std.csv",
        "base_operating_point_per_seed.csv",
        "fig_coverage_vs_selective_accuracy.png",
        "fig_coverage_vs_selective_risk.png",
        "fig_review_rate_vs_normal_fpr.png",
        "fig_safety_buffer_vs_accepted_errors.png",
        "stage11a_metadata.json",
    ]:
        print(OUT / name)


if __name__ == "__main__":
    main()
