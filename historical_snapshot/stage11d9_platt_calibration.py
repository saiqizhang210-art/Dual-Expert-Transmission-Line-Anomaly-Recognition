#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression


# ============================================================
# 1. 路径与参数
# ============================================================

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

STAGE4 = RUNS / "stage4_parallel_branch_conflict_fusion_20260719_133424"
STAGE7C = RUNS / "stage7c_3seed_leakage_free_v3"

OUT = RUNS / "stage11d9_platt_calibration"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44]

B, F, N, NORMAL, REJECT = 0, 1, 2, 3, 4

NAMES = {
    B: "broken_strand",
    F: "foreign_object",
    N: "bird_nest",
    NORMAL: "normal",
    REJECT: "reject",
}

THRESHOLDS = {
    B: 0.30,
    F: 0.25,
    N: 0.25,
}

EXPECTED_TEST = {
    B: 59,
    F: 15,
    N: 12,
    NORMAL: 115,
}


# ============================================================
# 2. 基础IO
# ============================================================

def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return

    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def latest_stage6b() -> Path:
    candidates = []

    for p in STAGE4.glob("stage6b_true_normal_eval_*"):
        if not p.is_dir():
            continue

        val_file = p / "validation_normal_predictions.json"
        test_file = p / "test_normal_predictions.json"

        if val_file.is_file() and test_file.is_file():
            candidates.append(p)

    if not candidates:
        raise FileNotFoundError(
            f"没有找到 Stage6B 正常样本结果：{STAGE4}"
        )

    return max(candidates, key=lambda p: p.stat().st_mtime)


def scene_key(name: str) -> str:
    stem = Path(name).stem

    patterns = [
        r"^hardneg_patch_\d+_(.+?)_x\d+_y\d+$",
        r"^(.+?)_x\d+_y\d+$",
    ]

    for pattern in patterns:
        m = re.match(pattern, stem)
        if m:
            return m.group(1)

    m = re.search(r"(\d{10,}-ganta)", stem)

    return m.group(1) if m else stem


# ============================================================
# 3. 校准指标
# ============================================================

def clip_prob(x):
    return np.clip(
        np.asarray(x, dtype=float),
        1e-6,
        1.0 - 1e-6,
    )


def logit(x):
    p = clip_prob(x)
    return np.log(p / (1.0 - p))


def brier_score(y_true, y_prob):
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)

    return float(np.mean((y_prob - y_true) ** 2))


def ece10(y_true, y_prob):
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)

    edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0

    for i in range(10):

        if i == 9:
            mask = (
                (y_prob >= edges[i])
                & (y_prob <= edges[i + 1])
            )
        else:
            mask = (
                (y_prob >= edges[i])
                & (y_prob < edges[i + 1])
            )

        n = int(mask.sum())

        if n == 0:
            continue

        accuracy = float(y_true[mask].mean())
        confidence = float(y_prob[mask].mean())

        ece += (
            n / len(y_true)
            * abs(accuracy - confidence)
        )

    return float(ece)


# ============================================================
# 4. Platt calibration
# ============================================================

class PlattCalibrator:

    def __init__(self):
        self.model = None
        self.constant = None

    def fit(self, scores, labels):

        scores = np.asarray(scores, dtype=float)
        labels = np.asarray(labels, dtype=int)

        if len(np.unique(labels)) < 2:
            self.constant = float(labels.mean())
            return self

        x = logit(scores).reshape(-1, 1)

        self.model = LogisticRegression(
            C=10.0,
            solver="lbfgs",
            max_iter=5000,
            random_state=0,
        )

        self.model.fit(x, labels)

        return self

    def predict(self, scores):

        scores = np.asarray(scores, dtype=float)

        if self.constant is not None:
            return np.full(
                scores.shape,
                self.constant,
                dtype=float,
            )

        x = logit(scores).reshape(-1, 1)

        return (
            self.model
            .predict_proba(x)[:, 1]
            .reshape(scores.shape)
        )

    def parameters(self):

        if self.constant is not None:
            return {
                "type": "constant",
                "constant": self.constant,
            }

        return {
            "type": "platt",
            "a": float(self.model.coef_[0, 0]),
            "b": float(self.model.intercept_[0]),
        }


# ============================================================
# 5. 找正式 validation / test 数据
# ============================================================

STAGE6B = latest_stage6b()

VAL_ANOMALY = (
    STAGE4 / "val_branch_predictions.json"
)

TEST_ANOMALY = (
    STAGE4 / "test_branch_predictions.json"
)

VAL_NORMAL = (
    STAGE6B / "validation_normal_predictions.json"
)

TEST_NORMAL = (
    STAGE6B / "test_normal_predictions.json"
)

NORMAL_SPLIT = (
    STAGE7C / "normal_scene_split.json"
)

for path in [
    VAL_ANOMALY,
    TEST_ANOMALY,
    VAL_NORMAL,
    TEST_NORMAL,
    NORMAL_SPLIT,
]:
    if not path.is_file():
        raise FileNotFoundError(
            f"缺少输入文件：{path}"
        )


normal_split = read_json(NORMAL_SPLIT)

calibration_scene_keys = set(
    normal_split["calibration_scene_keys"]
)

test_scene_keys = set(
    normal_split["test_scene_keys"]
)


def build_rows():

    rows = []

    for split_name, json_path in [
        ("validation", VAL_ANOMALY),
        ("test", TEST_ANOMALY),
    ]:

        records = read_json(json_path)

        for record in records:

            gt_classes = record.get(
                "gt_classes",
                [],
            )

            if len(gt_classes) != 1:
                continue

            image_path = str(
                Path(
                    os.path.abspath(
                        record["image_path"]
                    )
                )
            )

            rows.append({
                "split": split_name,
                "image": record["image"],
                "image_path": image_path,
                "gt": int(gt_classes[0]),
            })

    normal_records = (
        read_json(VAL_NORMAL)
        + read_json(TEST_NORMAL)
    )

    for record in normal_records:

        key = scene_key(
            record["image"]
        )

        if key in calibration_scene_keys:
            split_name = "validation"

        elif key in test_scene_keys:
            split_name = "test"

        else:
            continue

        image_path = str(
            Path(
                os.path.abspath(
                    record["image_path"]
                )
            )
        )

        rows.append({
            "split": split_name,
            "image": record["image"],
            "image_path": image_path,
            "gt": NORMAL,
        })

    return rows


ROWS = build_rows()

VAL_ROWS = [
    row
    for row in ROWS
    if row["split"] == "validation"
]

TEST_ROWS = [
    row
    for row in ROWS
    if row["split"] == "test"
]


def count_rows(rows):

    counts = {
        B: 0,
        F: 0,
        N: 0,
        NORMAL: 0,
    }

    for row in rows:
        counts[int(row["gt"])] += 1

    return counts


VAL_COUNTS = count_rows(
    VAL_ROWS
)

TEST_COUNTS = count_rows(
    TEST_ROWS
)


print("=" * 100)
print("数据检查")
print("=" * 100)

print(
    "Validation:",
    {
        NAMES[k]: v
        for k, v in VAL_COUNTS.items()
    }
)

print(
    "Fixed201:",
    {
        NAMES[k]: v
        for k, v in TEST_COUNTS.items()
    }
)


if TEST_COUNTS != EXPECTED_TEST:

    print("\n实际：")
    print(TEST_COUNTS)

    print("\n预期：")
    print(EXPECTED_TEST)

    raise RuntimeError(
        "fixed201组成不匹配，停止运行。"
    )


# ============================================================
# 6. 读取 Stage7C 已缓存 confidence
# ============================================================

def load_seed_scores(seed):

    seed_dir = (
        STAGE7C / f"seed_{seed}"
    )

    seg_file = (
        seed_dir / "seg_scores.json"
    )

    det_file = (
        seed_dir / "det_scores.json"
    )

    if not seg_file.is_file():
        raise FileNotFoundError(
            seg_file
        )

    if not det_file.is_file():
        raise FileNotFoundError(
            det_file
        )

    seg_scores = read_json(
        seg_file
    )

    det_scores = read_json(
        det_file
    )

    output = {}

    for row in ROWS:

        path = row["image_path"]

        if path not in seg_scores:
            raise KeyError(
                f"seed{seed} Seg缓存缺少：{path}"
            )

        if path not in det_scores:
            raise KeyError(
                f"seed{seed} Det缓存缺少：{path}"
            )

        output[path] = {
            B: float(
                seg_scores[path]
            ),

            F: float(
                det_scores[path]["foreign"]
            ),

            N: float(
                det_scores[path]["bird"]
            ),
        }

    return output


ALL_SCORES = {
    seed: load_seed_scores(seed)
    for seed in SEEDS
}


# ============================================================
# 7. validation 拟合校准器
# ============================================================

CALIBRATORS = {}

PARAMETER_ROWS = []

QUALITY_ROWS = []


for seed in SEEDS:

    CALIBRATORS[seed] = {}

    for class_id in [B, F, N]:

        raw = np.array([
            ALL_SCORES[seed][
                row["image_path"]
            ][class_id]
            for row in VAL_ROWS
        ])

        labels = np.array([
            int(
                row["gt"]
                == class_id
            )
            for row in VAL_ROWS
        ])

        calibrator = (
            PlattCalibrator()
            .fit(raw, labels)
        )

        CALIBRATORS[seed][
            class_id
        ] = calibrator

        calibrated = (
            calibrator.predict(raw)
        )

        params = (
            calibrator.parameters()
        )

        PARAMETER_ROWS.append({
            "seed": seed,
            "class": NAMES[class_id],
            "positive_validation":
                int(labels.sum()),
            "negative_validation":
                int(
                    len(labels)
                    - labels.sum()
                ),
            "type":
                params["type"],
            "a":
                params.get("a", ""),
            "b":
                params.get("b", ""),
            "constant":
                params.get(
                    "constant",
                    "",
                ),
        })

        QUALITY_ROWS.append({
            "seed": seed,
            "split": "validation",
            "class":
                NAMES[class_id],
            "raw_ECE10":
                ece10(
                    labels,
                    raw,
                ),
            "calibrated_ECE10":
                ece10(
                    labels,
                    calibrated,
                ),
            "raw_Brier":
                brier_score(
                    labels,
                    raw,
                ),
            "calibrated_Brier":
                brier_score(
                    labels,
                    calibrated,
                ),
        })


write_csv(
    OUT / "platt_parameters.csv",
    PARAMETER_ROWS,
)


# ============================================================
# 8. fixed201上评价校准质量
# ============================================================

for seed in SEEDS:

    for class_id in [B, F, N]:

        raw = np.array([
            ALL_SCORES[seed][
                row["image_path"]
            ][class_id]
            for row in TEST_ROWS
        ])

        labels = np.array([
            int(
                row["gt"]
                == class_id
            )
            for row in TEST_ROWS
        ])

        calibrated = (
            CALIBRATORS[seed][class_id]
            .predict(raw)
        )

        QUALITY_ROWS.append({
            "seed": seed,
            "split":
                "fixed201_test",
            "class":
                NAMES[class_id],
            "raw_ECE10":
                ece10(
                    labels,
                    raw,
                ),
            "calibrated_ECE10":
                ece10(
                    labels,
                    calibrated,
                ),
            "raw_Brier":
                brier_score(
                    labels,
                    raw,
                ),
            "calibrated_Brier":
                brier_score(
                    labels,
                    calibrated,
                ),
        })


write_csv(
    OUT / "calibration_quality_by_seed.csv",
    QUALITY_ROWS,
)


# ============================================================
# 9. 校准质量三种子汇总
# ============================================================

QUALITY_SUMMARY = []


for split_name in [
    "validation",
    "fixed201_test",
]:

    for class_id in [B, F, N]:

        cname = NAMES[class_id]

        subset = [
            row
            for row in QUALITY_ROWS
            if row["split"]
            == split_name
            and row["class"]
            == cname
        ]

        result = {
            "split": split_name,
            "class": cname,
        }

        for metric in [
            "raw_ECE10",
            "calibrated_ECE10",
            "raw_Brier",
            "calibrated_Brier",
        ]:

            values = np.array([
                float(row[metric])
                for row in subset
            ])

            result[
                metric + "_mean"
            ] = float(
                values.mean()
            )

            result[
                metric + "_std"
            ] = float(
                values.std(ddof=1)
            )

        QUALITY_SUMMARY.append(
            result
        )


write_csv(
    OUT / "calibration_quality_summary.csv",
    QUALITY_SUMMARY,
)


# ============================================================
# 10. 判决函数
# ============================================================

def calibrated_scores(
    seed,
    raw,
):

    return {
        class_id: float(
            CALIBRATORS[
                seed
            ][class_id]
            .predict(
                raw[class_id]
            )
        )
        for class_id
        in [B, F, N]
    }


def active_candidates(raw):

    return [
        class_id
        for class_id
        in [B, F, N]
        if (
            raw[class_id]
            >= THRESHOLDS[
                class_id
            ]
        )
    ]


def raw_decision(raw):

    active = (
        active_candidates(raw)
    )

    if len(active) == 0:
        return REJECT

    return max(
        active,
        key=lambda k:
            raw[k],
    )


def calibrated_decision(
    raw,
    calibrated,
):

    active = (
        active_candidates(raw)
    )

    if len(active) == 0:
        return REJECT

    if len(active) == 1:
        return active[0]

    return max(
        active,
        key=lambda k:
            calibrated[k],
    )


# ============================================================
# 11. 系统级评价
# ============================================================

def evaluate(
    seed,
    use_calibration,
):

    anomaly_total = 0
    anomaly_accepted = 0
    anomaly_correct = 0

    normal_total = 0
    normal_fp = 0

    support = {
        B: 0,
        F: 0,
        N: 0,
    }

    correct = {
        B: 0,
        F: 0,
        N: 0,
    }

    details = []

    for row in TEST_ROWS:

        path = row["image_path"]

        gt = int(
            row["gt"]
        )

        raw = (
            ALL_SCORES[
                seed
            ][path]
        )

        calibrated = (
            calibrated_scores(
                seed,
                raw,
            )
        )

        active = (
            active_candidates(raw)
        )

        pred_raw = (
            raw_decision(raw)
        )

        pred_cal = (
            calibrated_decision(
                raw,
                calibrated,
            )
        )

        pred = (
            pred_cal
            if use_calibration
            else pred_raw
        )

        if gt == NORMAL:

            normal_total += 1

            if pred != REJECT:
                normal_fp += 1

        else:

            anomaly_total += 1

            support[gt] += 1

            if pred != REJECT:

                anomaly_accepted += 1

                if pred == gt:

                    anomaly_correct += 1

                    correct[gt] += 1

        details.append({
            "seed": seed,
            "image":
                row["image"],
            "gt":
                NAMES[gt],

            "active_count":
                len(active),

            "active_classes":
                "|".join(
                    NAMES[k]
                    for k in active
                ),

            "raw_broken":
                raw[B],

            "raw_foreign":
                raw[F],

            "raw_bird":
                raw[N],

            "cal_broken":
                calibrated[B],

            "cal_foreign":
                calibrated[F],

            "cal_bird":
                calibrated[N],

            "raw_prediction":
                NAMES[pred_raw],

            "calibrated_prediction":
                NAMES[pred_cal],

            "prediction_changed":
                int(
                    pred_raw
                    != pred_cal
                ),

            "raw_correct":
                int(
                    pred_raw
                    == gt
                ),

            "calibrated_correct":
                int(
                    pred_cal
                    == gt
                ),
        })

    coverage = (
        anomaly_accepted
        / anomaly_total
    )

    selective_accuracy = (
        anomaly_correct
        / anomaly_accepted
        if anomaly_accepted
        else 0.0
    )

    broken_recall = (
        correct[B]
        / support[B]
    )

    foreign_recall = (
        correct[F]
        / support[F]
    )

    bird_recall = (
        correct[N]
        / support[N]
    )

    normal_fpr = (
        normal_fp
        / normal_total
    )

    combined = (
        anomaly_correct
        + normal_total
        - normal_fp
    ) / (
        anomaly_total
        + normal_total
    )

    return {
        "seed": seed,

        "mode":
            (
                "calibrated_conflict"
                if use_calibration
                else "raw_conflict"
            ),

        "Coverage":
            coverage,

        "SelectiveAccuracy":
            selective_accuracy,

        "BrokenRecall":
            broken_recall,

        "ForeignRecall":
            foreign_recall,

        "BirdRecall":
            bird_recall,

        "NormalFPR":
            normal_fpr,

        "CombinedAccuracy":
            combined,

        "AnomalyAccepted":
            anomaly_accepted,

        "AnomalyCorrect":
            anomaly_correct,

        "NormalFP":
            normal_fp,

    }, details


# ============================================================
# 12. 三随机种子正式评价
# ============================================================

METRIC_ROWS = []

DETAIL_ROWS = []


for seed in SEEDS:

    raw_metrics, _ = evaluate(
        seed,
        use_calibration=False,
    )

    cal_metrics, details = evaluate(
        seed,
        use_calibration=True,
    )

    METRIC_ROWS.append(
        raw_metrics
    )

    METRIC_ROWS.append(
        cal_metrics
    )

    DETAIL_ROWS.extend(
        details
    )


write_csv(
    OUT / "system_metrics_by_seed.csv",
    METRIC_ROWS,
)

write_csv(
    OUT / "fixed201_prediction_comparison.csv",
    DETAIL_ROWS,
)


# ============================================================
# 13. 系统指标均值±标准差
# ============================================================

METRIC_NAMES = [
    "Coverage",
    "SelectiveAccuracy",
    "BrokenRecall",
    "ForeignRecall",
    "BirdRecall",
    "NormalFPR",
    "CombinedAccuracy",
]

SYSTEM_SUMMARY = []


for mode in [
    "raw_conflict",
    "calibrated_conflict",
]:

    subset = [
        row
        for row in METRIC_ROWS
        if row["mode"]
        == mode
    ]

    result = {
        "mode": mode
    }

    for metric in METRIC_NAMES:

        values = np.array([
            float(row[metric])
            for row in subset
        ])

        result[
            metric + "_mean"
        ] = float(
            values.mean()
        )

        result[
            metric + "_std"
        ] = float(
            values.std(ddof=1)
        )

    SYSTEM_SUMMARY.append(
        result
    )


write_csv(
    OUT / "system_metrics_summary.csv",
    SYSTEM_SUMMARY,
)


# ============================================================
# 14. 导出真正多候选冲突样本
# ============================================================

CONFLICT_ROWS = [
    row
    for row in DETAIL_ROWS
    if int(
        row["active_count"]
    ) > 1
]


write_csv(
    OUT / "conflict_cases_only.csv",
    CONFLICT_ROWS,
)


# ============================================================
# 15. 统计校准后冲突变化
# ============================================================

change_stats = {
    "total_conflict_rows":
        len(CONFLICT_ROWS),

    "prediction_changed":
        0,

    "corrected_by_calibration":
        0,

    "worsened_by_calibration":
        0,
}


for row in CONFLICT_ROWS:

    if (
        row["raw_prediction"]
        != row[
            "calibrated_prediction"
        ]
    ):
        change_stats[
            "prediction_changed"
        ] += 1

    if (
        int(row["raw_correct"]) == 0
        and
        int(
            row[
                "calibrated_correct"
            ]
        ) == 1
    ):
        change_stats[
            "corrected_by_calibration"
        ] += 1

    if (
        int(row["raw_correct"]) == 1
        and
        int(
            row[
                "calibrated_correct"
            ]
        ) == 0
    ):
        change_stats[
            "worsened_by_calibration"
        ] += 1


# ============================================================
# 16. 保存总报告
# ============================================================

report = {

    "experiment":
        "cross-expert Platt calibration",

    "training_performed":
        False,

    "model_inference_performed":
        False,

    "calibration_fit_split":
        "validation",

    "fixed201_used_for_calibration_fit":
        False,

    "fixed201_used_for_threshold_tuning":
        False,

    "thresholds": {
        NAMES[k]: v
        for k, v
        in THRESHOLDS.items()
    },

    "decision_rule": {

        "gating":
            "raw class-specific thresholds",

        "zero_candidate":
            "reject",

        "single_candidate":
            "direct accept",

        "multi_candidate":
            (
                "argmax calibrated "
                "probability among gated "
                "candidates"
            ),
    },

    "validation_counts": {
        NAMES[k]: v
        for k, v
        in VAL_COUNTS.items()
    },

    "fixed201_counts": {
        NAMES[k]: v
        for k, v
        in TEST_COUNTS.items()
    },

    "conflict_change_stats":
        change_stats,

    "output_dir":
        str(OUT),
}


write_json(
    OUT / "final_report.json",
    report,
)


# ============================================================
# 17. 打印结果
# ============================================================

print("\n" + "=" * 100)
print("Platt calibration 完成")
print("=" * 100)

print(
    "\n原则：validation拟合，"
    "fixed201仅用于最终评价。"
)

print(
    "原始阈值保持："
    "Broken=0.30, "
    "Foreign=0.25, "
    "Bird=0.25"
)

print(
    "只有多个类别同时通过门控时，"
    "才比较校准后的概率。\n"
)


print("=" * 100)
print("三随机种子系统结果")
print("=" * 100)


for row in METRIC_ROWS:

    print(
        f"seed{row['seed']} "
        f"{row['mode']:21s} | "
        f"Cov={row['Coverage']:.4f} "
        f"SelAcc={row['SelectiveAccuracy']:.4f} "
        f"Rb={row['BrokenRecall']:.4f} "
        f"Rf={row['ForeignRecall']:.4f} "
        f"Rn={row['BirdRecall']:.4f} "
        f"FPR={row['NormalFPR']:.4f} "
        f"Combined="
        f"{row['CombinedAccuracy']:.4f}"
    )


print("\n" + "=" * 100)
print("多候选冲突变化")
print("=" * 100)

for key, value in change_stats.items():
    print(
        f"{key}: {value}"
    )


print("\n" + "=" * 100)
print("输出文件")
print("=" * 100)

for name in [
    "platt_parameters.csv",
    "calibration_quality_by_seed.csv",
    "calibration_quality_summary.csv",
    "system_metrics_by_seed.csv",
    "system_metrics_summary.csv",
    "fixed201_prediction_comparison.csv",
    "conflict_cases_only.csv",
    "final_report.json",
]:

    print(
        OUT / name
    )


print("\nDONE.")
