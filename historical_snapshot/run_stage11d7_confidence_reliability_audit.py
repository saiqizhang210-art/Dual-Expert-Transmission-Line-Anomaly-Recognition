from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)


VERSION = "stage11d7_confidence_reliability_audit_v1_20260819"

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

INFILE = (
    RUNS
    / "stage11d6_v3_final_reinference_paired_comparison"
    / "all_methods_fixed201_reinference.csv"
)

OUT = RUNS / "stage11d7_confidence_reliability_audit"

SEEDS = [42, 43, 44]
CLASSES = ["broken", "foreign", "bird"]

THRESHOLDS = {
    "broken": 0.30,
    "foreign": 0.25,
    "bird": 0.25,
}

SCORE_COL = {
    "broken": "score_broken",
    "foreign": "score_foreign",
    "bird": "score_bird",
}

N_BINS = 10


def require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def ece_equal_width(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_bins: int = N_BINS,
) -> tuple[float, list[dict]]:
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    ece = 0.0
    n = len(y_true)

    for i in range(n_bins):
        lo = edges[i]
        hi = edges[i + 1]

        if i == n_bins - 1:
            mask = (y_score >= lo) & (y_score <= hi)
        else:
            mask = (y_score >= lo) & (y_score < hi)

        count = int(mask.sum())

        if count == 0:
            rows.append(
                {
                    "bin": i,
                    "bin_low": lo,
                    "bin_high": hi,
                    "count": 0,
                    "mean_confidence": math.nan,
                    "empirical_frequency": math.nan,
                    "abs_gap": math.nan,
                }
            )
            continue

        mean_conf = float(y_score[mask].mean())
        empirical = float(y_true[mask].mean())
        gap = abs(mean_conf - empirical)

        ece += (count / n) * gap

        rows.append(
            {
                "bin": i,
                "bin_low": lo,
                "bin_high": hi,
                "count": count,
                "mean_confidence": mean_conf,
                "empirical_frequency": empirical,
                "abs_gap": gap,
            }
        )

    return float(ece), rows


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    if len(np.unique(y_true)) < 2:
        return math.nan
    return float(roc_auc_score(y_true, y_score))


def safe_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    if y_true.sum() == 0:
        return math.nan
    return float(average_precision_score(y_true, y_score))


def per_seed_class_metrics(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows = []
    curve_rows = []

    for method in sorted(frame["method"].unique()):
        mdf = frame[frame["method"] == method].copy()

        for seed in SEEDS:
            sdf = mdf[mdf["seed"] == seed].copy()

            for cls in CLASSES:
                y_true = (sdf["gt_name"].to_numpy(dtype=object) == cls).astype(int)
                y_score = sdf[SCORE_COL[cls]].to_numpy(dtype=float)

                ece, bins = ece_equal_width(y_true, y_score)

                metric_rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "class_name": cls,
                        "n_images": len(sdf),
                        "n_positive": int(y_true.sum()),
                        "prevalence": float(y_true.mean()),
                        "brier": float(brier_score_loss(y_true, y_score)),
                        "ece_10bin": ece,
                        "auroc": safe_auc(y_true, y_score),
                        "auprc": safe_ap(y_true, y_score),
                        "positive_score_mean": float(y_score[y_true == 1].mean()),
                        "positive_score_median": float(np.median(y_score[y_true == 1])),
                        "negative_score_mean": float(y_score[y_true == 0].mean()),
                        "negative_score_median": float(np.median(y_score[y_true == 0])),
                        "fixed_threshold": THRESHOLDS[cls],
                    }
                )

                for row in bins:
                    row.update(
                        {
                            "method": method,
                            "seed": seed,
                            "class_name": cls,
                        }
                    )
                    curve_rows.append(row)

    return pd.DataFrame(metric_rows), pd.DataFrame(curve_rows)


def summarize_metrics(per_seed: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "brier",
        "ece_10bin",
        "auroc",
        "auprc",
        "positive_score_mean",
        "positive_score_median",
        "negative_score_mean",
        "negative_score_median",
    ]

    rows = []

    for (method, cls), g in per_seed.groupby(["method", "class_name"]):
        row = {
            "method": method,
            "class_name": cls,
            "n_seeds": len(g),
            "n_positive_per_seed": int(g["n_positive"].iloc[0]),
            "fixed_threshold": float(g["fixed_threshold"].iloc[0]),
        }

        for c in cols:
            row[f"{c}_mean"] = float(g[c].mean())
            row[f"{c}_std"] = float(g[c].std(ddof=1))

        rows.append(row)

    return pd.DataFrame(rows)


def a4_threshold_audit(a4: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for seed in SEEDS:
        sdf = a4[a4["seed"] == seed].copy()

        for cls in CLASSES:
            score = sdf[SCORE_COL[cls]].to_numpy(dtype=float)
            gt = sdf["gt_name"].to_numpy(dtype=object)
            threshold = THRESHOLDS[cls]

            passed = score >= threshold
            positive = gt == cls
            normal = gt == "normal"
            other_anomaly = (~positive) & (~normal)

            tp = int(np.sum(passed & positive))
            fp_normal = int(np.sum(passed & normal))
            fp_other_anomaly = int(np.sum(passed & other_anomaly))
            pass_total = int(passed.sum())

            rows.append(
                {
                    "seed": seed,
                    "class_name": cls,
                    "threshold": threshold,
                    "positive_images": int(positive.sum()),
                    "normal_images": int(normal.sum()),
                    "other_anomaly_images": int(other_anomaly.sum()),
                    "passed_total": pass_total,
                    "true_positive_passes": tp,
                    "normal_passes": fp_normal,
                    "other_anomaly_passes": fp_other_anomaly,
                    "threshold_sensitivity": (
                        tp / positive.sum()
                        if positive.sum()
                        else math.nan
                    ),
                    "threshold_pass_precision": (
                        tp / pass_total
                        if pass_total
                        else math.nan
                    ),
                    "normal_pass_rate": (
                        fp_normal / normal.sum()
                        if normal.sum()
                        else math.nan
                    ),
                }
            )

    return pd.DataFrame(rows)


def a4_conflict_audit(a4: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = a4.copy()

    for cls in CLASSES:
        x[f"pass_{cls}"] = x[SCORE_COL[cls]] >= THRESHOLDS[cls]

    x["n_pass"] = x[[f"pass_{c}" for c in CLASSES]].sum(axis=1)

    scores = x[[SCORE_COL[c] for c in CLASSES]].to_numpy(dtype=float)
    sorted_scores = np.sort(scores, axis=1)

    x["top_score"] = sorted_scores[:, -1]
    x["runner_up_score"] = sorted_scores[:, -2]
    x["raw_top_gap"] = x["top_score"] - x["runner_up_score"]

    x["is_conflict"] = x["n_pass"] >= 2
    x["is_review"] = x["prediction_name"] == "review"

    x["decision_correct"] = np.where(
        x["gt_name"] == "normal",
        x["prediction_name"] == "review",
        x["prediction_name"] == x["gt_name"],
    )

    conflict_cases = x[x["is_conflict"]].copy()

    summary_rows = []

    for seed in SEEDS:
        sdf = x[x["seed"] == seed]
        cdf = sdf[sdf["is_conflict"]]

        summary_rows.append(
            {
                "seed": seed,
                "n_images": len(sdf),
                "conflict_images": len(cdf),
                "conflict_rate": len(cdf) / len(sdf),
                "conflict_decision_accuracy": (
                    float(cdf["decision_correct"].mean())
                    if len(cdf)
                    else math.nan
                ),
                "conflict_top_score_mean": (
                    float(cdf["top_score"].mean())
                    if len(cdf)
                    else math.nan
                ),
                "conflict_raw_top_gap_mean": (
                    float(cdf["raw_top_gap"].mean())
                    if len(cdf)
                    else math.nan
                ),
                "conflict_raw_top_gap_min": (
                    float(cdf["raw_top_gap"].min())
                    if len(cdf)
                    else math.nan
                ),
                "review_images": int(sdf["is_review"].sum()),
            }
        )

    return pd.DataFrame(summary_rows), conflict_cases


def decision_confidence_audit(a4: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for seed in SEEDS:
        sdf = a4[a4["seed"] == seed].copy()

        score_matrix = sdf[[SCORE_COL[c] for c in CLASSES]].to_numpy(dtype=float)
        sdf["max_raw_score"] = score_matrix.max(axis=1)

        accepted_anomaly = (
            (sdf["gt_name"] != "normal")
            & (sdf["prediction_name"] != "review")
        )

        accepted_correct = (
            accepted_anomaly
            & (sdf["prediction_name"] == sdf["gt_name"])
        )

        accepted_error = (
            accepted_anomaly
            & (sdf["prediction_name"] != sdf["gt_name"])
        )

        normal_false_alarm = (
            (sdf["gt_name"] == "normal")
            & (sdf["prediction_name"] != "review")
        )

        normal_clean = (
            (sdf["gt_name"] == "normal")
            & (sdf["prediction_name"] == "review")
        )

        groups = {
            "accepted_correct_anomaly": accepted_correct,
            "accepted_error_anomaly": accepted_error,
            "normal_false_alarm": normal_false_alarm,
            "normal_clean_review": normal_clean,
        }

        for group_name, mask in groups.items():
            vals = sdf.loc[mask, "max_raw_score"].to_numpy(dtype=float)

            rows.append(
                {
                    "seed": seed,
                    "group": group_name,
                    "count": int(mask.sum()),
                    "max_raw_score_mean": (
                        float(vals.mean())
                        if len(vals)
                        else math.nan
                    ),
                    "max_raw_score_median": (
                        float(np.median(vals))
                        if len(vals)
                        else math.nan
                    ),
                    "max_raw_score_min": (
                        float(vals.min())
                        if len(vals)
                        else math.nan
                    ),
                    "max_raw_score_max": (
                        float(vals.max())
                        if len(vals)
                        else math.nan
                    ),
                }
            )

    return pd.DataFrame(rows)


def make_reliability_plots(curves: pd.DataFrame) -> None:
    # Main-paper-oriented plot: A4 only, one figure per class.
    a4 = curves[curves["method"] == "Proposed-A4"].copy()

    for cls in CLASSES:
        cdf = a4[a4["class_name"] == cls].copy()

        # Aggregate calibration-bin counts across seeds.
        rows = []
        for bin_id, g in cdf.groupby("bin"):
            count = int(g["count"].sum())

            if count == 0:
                continue

            conf = np.average(
                g["mean_confidence"].fillna(0.0),
                weights=g["count"],
            )
            freq = np.average(
                g["empirical_frequency"].fillna(0.0),
                weights=g["count"],
            )

            rows.append(
                {
                    "bin": int(bin_id),
                    "count": count,
                    "mean_confidence": float(conf),
                    "empirical_frequency": float(freq),
                }
            )

        plot_df = pd.DataFrame(rows)

        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.0)
        ax.plot(
            plot_df["mean_confidence"],
            plot_df["empirical_frequency"],
            marker="o",
            linewidth=1.5,
        )
        ax.set_xlabel("Mean confidence")
        ax.set_ylabel("Empirical class frequency")
        ax.set_title(f"A4 Reliability Diagram: {cls}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()

        fig.savefig(
            OUT / f"reliability_A4_{cls}.png",
            dpi=300,
            bbox_inches="tight",
        )
        fig.savefig(
            OUT / f"reliability_A4_{cls}.pdf",
            bbox_inches="tight",
        )
        plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 118)
    print("Stage11D7 | Confidence Reliability Audit")
    print("Descriptive audit only. No calibration fitting. No threshold retuning.")
    print("Input:", INFILE)
    print("=" * 118)

    frame = pd.read_csv(require(INFILE))

    required = {
        "method",
        "seed",
        "image_key",
        "gt_name",
        "prediction_name",
        "score_broken",
        "score_foreign",
        "score_bird",
    }

    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"Missing columns: {sorted(missing)}")

    expected_rows = 4 * 3 * 201
    if len(frame) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} rows = 4 methods × 3 seeds × 201, got {len(frame)}"
        )

    per_seed, curves = per_seed_class_metrics(frame)
    summary = summarize_metrics(per_seed)

    a4 = frame[frame["method"] == "Proposed-A4"].copy()

    threshold_audit = a4_threshold_audit(a4)
    conflict_summary, conflict_cases = a4_conflict_audit(a4)
    decision_conf = decision_confidence_audit(a4)

    per_seed.to_csv(
        OUT / "classwise_reliability_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary.to_csv(
        OUT / "classwise_reliability_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )
    curves.to_csv(
        OUT / "reliability_curve_bins.csv",
        index=False,
        encoding="utf-8-sig",
    )
    threshold_audit.to_csv(
        OUT / "a4_fixed_threshold_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    conflict_summary.to_csv(
        OUT / "a4_conflict_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    conflict_cases.to_csv(
        OUT / "a4_conflict_cases.csv",
        index=False,
        encoding="utf-8-sig",
    )
    decision_conf.to_csv(
        OUT / "a4_decision_confidence_groups.csv",
        index=False,
        encoding="utf-8-sig",
    )

    make_reliability_plots(curves)

    print("\n" + "=" * 118)
    print("A4 CLASSWISE RELIABILITY MEAN / STD")
    print("=" * 118)
    print(
        summary[
            summary["method"] == "Proposed-A4"
        ].to_string(index=False)
    )

    print("\n" + "=" * 118)
    print("A4 FIXED-THRESHOLD AUDIT")
    print("=" * 118)
    print(threshold_audit.to_string(index=False))

    print("\n" + "=" * 118)
    print("A4 CONFLICT AUDIT")
    print("=" * 118)
    print(conflict_summary.to_string(index=False))

    print("\n" + "=" * 118)
    print("A4 DECISION CONFIDENCE GROUPS")
    print("=" * 118)
    print(decision_conf.to_string(index=False))

    print("\nResults:", OUT)


if __name__ == "__main__":
    main()
