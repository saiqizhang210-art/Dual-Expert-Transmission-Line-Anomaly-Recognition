from __future__ import annotations

import csv
import json
import math
import os
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"
STAGE4 = RUNS / "stage4_parallel_branch_conflict_fusion_20260719_133424"
STAGE7C = RUNS / "stage7c_3seed_leakage_free_v3"
OUT = RUNS / "stage9b_full_system_component_ablation_evaluation_v3"

SEEDS = [42, 43, 44]
B, F, N, NORMAL, REVIEW = 0, 1, 2, 3, 4
NAMES = {B: "broken_strand", F: "foreign_object", N: "bird_nest",
         NORMAL: "normal", REVIEW: "normal_or_review"}
THR = {B: 0.30, F: 0.25, N: 0.25}
GLOBAL_THR = 0.25
VERSION = "stage9b_v3_20260802"

VARIANTS = [
    dict(id="A1", name="Original dual experts", seg="old", det="old",
         gate="none", fallback=True,
         desc="Old segmentation + old detector, raw maximum, forced prediction."),
    dict(id="A2", name="Global threshold only", seg="old", det="old",
         gate="global", fallback=False,
         desc="Old experts, global threshold 0.25, review if all fail."),
    dict(id="A3", name="Class thresholds only", seg="old", det="old",
         gate="class", fallback=False,
         desc="Old experts, thresholds B/F/N=0.30/0.25/0.25, with review."),
    dict(id="A4", name="Segmentation HN only", seg="new", det="old",
         gate="class", fallback=False,
         desc="New segmentation HN + old detector, class thresholds and review."),
    dict(id="A5", name="Detector HN only", seg="old", det="new",
         gate="class", fallback=False,
         desc="Old segmentation + new detector HN, class thresholds and review."),
    dict(id="A6", name="Both HN without reject", seg="new", det="new",
         gate="class", fallback=True,
         desc="Both HN models; class-gated decision with forced raw fallback."),
    dict(id="A7", name="Full method", seg="new", det="new",
         gate="class", fallback=False,
         desc="Both HN models, class thresholds and review."),
]


def rjson(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def wjson(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def wcsv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.unlink(missing_ok=True)
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def latest(parent: Path, pattern: str, required: list[str]) -> Path:
    items = [p for p in parent.glob(pattern)
             if p.is_dir() and all((p / name).is_file() for name in required)]
    if not items:
        raise FileNotFoundError(f"未找到：{parent}/{pattern}")
    return max(items, key=lambda p: p.stat().st_mtime)


def scene_key(name: str) -> str:
    stem = Path(name).stem
    for pattern in [r"^hardneg_patch_\d+_(.+?)_x\d+_y\d+$", r"^(.+?)_x\d+_y\d+$"]:
        match = re.match(pattern, stem)
        if match:
            return match.group(1)
    match = re.search(r"(\d{10,}-ganta)", stem)
    return match.group(1) if match else stem


def norm_path(value: str) -> str:
    return os.path.abspath(os.path.expanduser(str(value)))


def flatten(value: Any, prefix: str = "") -> list[tuple[str, Any]]:
    if isinstance(value, dict):
        out = []
        for key, child in value.items():
            out += flatten(child, f"{prefix}.{key}" if prefix else str(key))
        return out
    if isinstance(value, (list, tuple)):
        out = []
        for index, child in enumerate(value):
            out += flatten(child, f"{prefix}.{index}" if prefix else str(index))
        return out
    return [(prefix.lower(), value)]


ALIASES = {
    B: ["broken_score", "broken_conf", "broken_max_conf", "broken_strand_score",
        "seg_score", "seg_conf", "seg_max_conf", "max_seg_conf",
        "mask_score", "mask_conf", "max_mask_conf"],
    F: ["foreign_score", "foreign_conf", "foreign_max_conf",
        "foreign_object_score", "foreign_object_conf",
        "det_foreign_score", "det_foreign_conf",
        "class0_score", "class_0_score", "score_0", "conf_0"],
    N: ["bird_score", "bird_conf", "bird_max_conf", "bird_nest_score",
        "bird_nest_conf", "nest_score", "nest_conf",
        "det_bird_score", "det_bird_conf",
        "class1_score", "class_1_score", "score_1", "conf_1"],
}
NEGATIVE = ["gt", "ground_truth", "label", "threshold", "iou", "area",
            "count", "recall", "precision", "prediction_class",
            "pred_class", "class_id"]


def numeric_candidates(record: dict[str, Any]) -> list[tuple[str, float]]:
    out = []
    for path, value in flatten(record):
        if isinstance(value, bool):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number) and 0 <= number <= 1:
            out.append((path, number))
    return out


def path_score(path: str, class_id: int) -> int:
    leaf, score = path.split(".")[-1], 0
    for rank, alias in enumerate(ALIASES[class_id]):
        if leaf == alias or path.endswith("." + alias):
            score = max(score, 1000 - rank)
        elif alias in path:
            score = max(score, 700 - rank)

    semantic = (
        any(x in path for x in ["broken", "seg", "mask"]) if class_id == B
        else "foreign" in path if class_id == F
        else ("bird" in path or "nest" in path)
    )
    score += 100 if semantic else 0
    score += 40 if any(x in path for x in ["score", "conf", "prob", "confidence"]) else 0
    score += 10 if "max" in path else 0
    score -= 1000 if any(x in path for x in NEGATIVE) else 0
    return score


def best_specific(candidates: list[tuple[str, float]], class_id: int) -> tuple[float | None, str]:
    ranked = [(path_score(path, class_id), path, value) for path, value in candidates]
    ranked = [x for x in ranked if x[0] > 0]
    if not ranked:
        return None, ""
    ranked.sort(key=lambda x: (x[0], len(x[1])), reverse=True)
    return float(ranked[0][2]), ranked[0][1]


def detector_top(record: dict[str, Any]) -> int | None:
    leaves = flatten(record)
    for path, value in leaves:
        if not isinstance(value, str):
            continue
        if ("det" not in path and "detect" not in path) or not any(
            x in path for x in ["class", "label", "name"]
        ):
            continue
        low = value.lower()
        if "foreign" in low:
            return F
        if "bird" in low or "nest" in low:
            return N

    for path, value in leaves:
        if ("det" not in path and "detect" not in path) or not any(
            x in path for x in ["class", "label"]
        ) or any(x in path for x in ["gt", "ground_truth"]):
            continue
        try:
            class_id = int(value)
        except (TypeError, ValueError):
            continue
        if class_id == 0:
            return F
        if class_id == 1:
            return N
    return None


def detector_max(candidates: list[tuple[str, float]]) -> tuple[float | None, str]:
    ranked = []
    for path, value in candidates:
        score = 100 if ("det" in path or "detect" in path) else 0
        score += 30 if "max" in path else 0
        score += 30 if any(x in path for x in ["conf", "score", "prob"]) else 0
        score -= 30 if any(x in path for x in ["foreign", "bird", "nest"]) else 0
        score -= 1000 if any(x in path for x in NEGATIVE) else 0
        if score > 0:
            ranked.append((score, path, value))
    if not ranked:
        return None, ""
    ranked.sort(key=lambda x: (x[0], len(x[1])), reverse=True)
    return float(ranked[0][2]), ranked[0][1]


def extract_candidate_scores(
    candidates: Any,
    image_name: str,
) -> tuple[float, float]:
    """
    Stage 4异常记录使用det_candidates；
    Stage 6B正常记录使用detections。
    两者均应为候选字典列表，class_id采用融合后的全局编号：
      1 = foreign_object
      2 = bird_nest
    """
    if candidates is None:
        candidates = []

    if not isinstance(candidates, list):
        raise TypeError(
            f"检测候选字段不是列表：{image_name}"
        )

    foreign = 0.0
    bird = 0.0

    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue

        try:
            class_id = int(candidate["class_id"])
            confidence = float(candidate["confidence"])
        except (KeyError, TypeError, ValueError):
            continue

        if not math.isfinite(confidence):
            continue

        if class_id == F:
            foreign = max(foreign, confidence)
        elif class_id == N:
            bird = max(bird, confidence)

    return foreign, bird


def extract_old_scores(record: dict[str, Any]) -> tuple[dict[int, float], dict[str, str]]:
    """
    分别处理两种真实缓存结构。

    1. Stage 4异常记录：
       seg_raw_max_confidence + det_candidates

    2. Stage 6B正常记录：
       seg_score + detections

    正常记录没有seg_raw_max_confidence，因此必须使用Stage 6B保存的seg_score。
    该字段正是Stage 6B旧系统正常误报评价所使用的分割分数。
    """
    image_name = str(record.get("image", "[unknown]"))

    if "seg_raw_max_confidence" in record:
        broken = float(record["seg_raw_max_confidence"])
        candidates = record.get("det_candidates", [])
        seg_source = "seg_raw_max_confidence"
        det_source = "det_candidates"

    elif "seg_score" in record:
        broken = float(record["seg_score"])
        candidates = record.get("detections", [])
        seg_source = "seg_score"
        det_source = "detections"

    else:
        raise KeyError(
            "旧预测记录既没有seg_raw_max_confidence，也没有seg_score："
            + image_name
        )

    if not math.isfinite(broken):
        raise ValueError(
            f"分割分数不是有限值：{image_name}"
        )

    foreign, bird = extract_candidate_scores(
        candidates,
        image_name,
    )

    scores = {
        B: broken,
        F: foreign,
        N: bird,
    }

    sources = {
        "old_broken_source": seg_source,
        "old_foreign_source": f"max({det_source}[class_id=1].confidence)",
        "old_bird_source": f"max({det_source}[class_id=2].confidence)",
    }

    return scores, sources


STAGE6B = latest(
    STAGE4, "stage6b_true_normal_eval_*",
    ["validation_normal_predictions.json", "test_normal_predictions.json"],
)
TEST_ANOMALY = STAGE4 / "test_branch_predictions.json"
VAL_NORMAL = STAGE6B / "validation_normal_predictions.json"
TEST_NORMAL = STAGE6B / "test_normal_predictions.json"
NORMAL_SPLIT = STAGE7C / "normal_scene_split.json"

for required in [TEST_ANOMALY, VAL_NORMAL, TEST_NORMAL, NORMAL_SPLIT]:
    if not required.is_file():
        raise FileNotFoundError(required)

test_scenes = set(rjson(NORMAL_SPLIT)["test_scene_keys"])


def build_test_rows() -> list[dict[str, Any]]:
    rows, audit = [], []

    for record in rjson(TEST_ANOMALY):
        gt = record.get("gt_classes", [])
        if len(gt) != 1:
            continue
        old, sources = extract_old_scores(record)
        path = norm_path(record["image_path"])
        rows.append(dict(type="anomaly", image=record["image"],
                         image_path=path, gt=int(gt[0]), old=old))
        audit.append(dict(image=record["image"], image_path=path, type="anomaly",
                          old_broken=old[B], old_foreign=old[F], old_bird=old[N],
                          **sources))

    for record in rjson(VAL_NORMAL) + rjson(TEST_NORMAL):
        if scene_key(record["image"]) not in test_scenes:
            continue
        old, sources = extract_old_scores(record)
        path = norm_path(record["image_path"])
        rows.append(dict(type="normal", image=record["image"],
                         image_path=path, gt=NORMAL, old=old))
        audit.append(dict(image=record["image"], image_path=path, type="normal",
                          old_broken=old[B], old_foreign=old[F], old_bird=old[N],
                          **sources))

    unique = {}
    for row in rows:
        path = row["image_path"]
        if path in unique and int(unique[path]["gt"]) != int(row["gt"]):
            raise RuntimeError(f"同一图像出现冲突标签：{path}")
        unique.setdefault(path, row)

    wcsv(OUT / "old_score_extraction_audit.csv", audit)
    return list(unique.values())


TEST_ROWS = build_test_rows()


def load_new(seed: int) -> dict[str, dict[int, float]]:
    seed_dir = STAGE7C / f"seed_{seed}"
    seg_path, det_path = seed_dir / "seg_scores.json", seed_dir / "det_scores.json"
    if not seg_path.is_file() or not det_path.is_file():
        raise FileNotFoundError(f"seed{seed}缺少缓存：\n{seg_path}\n{det_path}")

    seg, det, out = rjson(seg_path), rjson(det_path), {}
    for row in TEST_ROWS:
        path = row["image_path"]
        if path not in seg or path not in det:
            raise KeyError(f"seed{seed}缓存缺少：{path}")
        out[path] = {B: float(seg[path]),
                     F: float(det[path]["foreign"]),
                     N: float(det[path]["bird"])}
    return out


NEW = {seed: load_new(seed) for seed in SEEDS}


def compose(row: dict[str, Any], seed: int, variant: dict[str, Any]) -> dict[int, float]:
    old, new = row["old"], NEW[seed][row["image_path"]]
    return {
        B: new[B] if variant["seg"] == "new" else old[B],
        F: new[F] if variant["det"] == "new" else old[F],
        N: new[N] if variant["det"] == "new" else old[N],
    }


def decide(scores: dict[int, float], variant: dict[str, Any]) -> int:
    if variant["gate"] == "none":
        active = [B, F, N]
    elif variant["gate"] == "global":
        active = [c for c in [B, F, N] if scores[c] >= GLOBAL_THR]
    else:
        active = [c for c in [B, F, N] if scores[c] >= THR[c]]

    if active:
        return max(active, key=lambda c: (scores[c], -c))
    if variant["fallback"]:
        return max([B, F, N], key=lambda c: (scores[c], -c))
    return REVIEW


def evaluate(seed: int, variant: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    support = {B: 0, F: 0, N: 0}
    correct = {B: 0, F: 0, N: 0}
    fp = {B: 0, F: 0, N: 0}
    accepted = correct_total = errors = normals = 0
    details = []

    for row in TEST_ROWS:
        scores = compose(row, seed, variant)
        pred, gt = decide(scores, variant), int(row["gt"])

        if gt == NORMAL:
            normals += 1
            if pred != REVIEW:
                fp[pred] += 1
        else:
            support[gt] += 1
            if pred != REVIEW:
                accepted += 1
                if pred == gt:
                    correct[gt] += 1
                    correct_total += 1
                else:
                    errors += 1

        details.append({
            "variant_id": variant["id"], "variant_name": variant["name"],
            "seed": seed, "image": row["image"], "image_path": row["image_path"],
            "gt": gt, "gt_name": NAMES[gt], "prediction": pred,
            "prediction_name": NAMES[pred], "broken_score": scores[B],
            "foreign_score": scores[F], "bird_score": scores[N],
            "is_review": int(pred == REVIEW),
            "is_accepted_error": int(gt != NORMAL and pred != REVIEW and pred != gt),
            "is_normal_false_alarm": int(gt == NORMAL and pred != REVIEW),
        })

    n_anom, n_fp = sum(support.values()), sum(fp.values())
    recall = {c: correct[c] / support[c] if support[c] else 0 for c in [B, F, N]}
    sel_acc = correct_total / accepted if accepted else 0

    metrics = {
        "variant_id": variant["id"], "variant_name": variant["name"], "seed": seed,
        "seg_source": variant["seg"], "det_source": variant["det"],
        "gate": variant["gate"], "fallback_without_review": int(variant["fallback"]),
        "broken_support": support[B], "foreign_support": support[F],
        "bird_support": support[N], "broken_correct": correct[B],
        "foreign_correct": correct[F], "bird_correct": correct[N],
        "anomaly_images": n_anom, "anomaly_accepted": accepted,
        "anomaly_reviewed": n_anom - accepted, "anomaly_correct": correct_total,
        "accepted_errors": errors, "anomaly_coverage": accepted / n_anom,
        "review_rate": (n_anom - accepted) / n_anom,
        "selective_accuracy": sel_acc, "selective_risk": 1 - sel_acc,
        "broken_recall": recall[B], "foreign_recall": recall[F],
        "bird_recall": recall[N], "macro_recall": float(np.mean(list(recall.values()))),
        "normal_images": normals, "normal_false_alarms": n_fp,
        "normal_fpr": n_fp / normals, "false_broken": fp[B],
        "false_foreign": fp[F], "false_bird": fp[N],
        "combined_automatic_accuracy":
            (correct_total + normals - n_fp) / (n_anom + normals),
    }
    return metrics, details


def mean_std(values: list[float]) -> tuple[float, float]:
    return (
        (float(values[0]), 0.0) if len(values) == 1
        else (statistics.mean(values), statistics.stdev(values))
    )


PER_SEED, DETAILS = [], []
for variant in VARIANTS:
    for seed in SEEDS:
        metrics, details = evaluate(seed, variant)
        PER_SEED.append(metrics)
        DETAILS += details

wcsv(OUT / "variant_definitions.csv", [
    dict(variant_id=v["id"], variant_name=v["name"], seg_source=v["seg"],
         det_source=v["det"], gate=v["gate"],
         fallback_without_review=int(v["fallback"]), description=v["desc"])
    for v in VARIANTS
])
wcsv(OUT / "per_seed_ablation_metrics.csv", PER_SEED)


def summarize() -> list[dict[str, Any]]:
    metrics = [
        "accepted_errors", "anomaly_coverage", "review_rate",
        "selective_accuracy", "selective_risk", "broken_recall",
        "foreign_recall", "bird_recall", "macro_recall",
        "normal_false_alarms", "normal_fpr", "false_broken",
        "false_foreign", "false_bird", "combined_automatic_accuracy",
    ]
    out = []
    for variant in VARIANTS:
        rows = [r for r in PER_SEED if r["variant_id"] == variant["id"]]
        effective = 1 if variant["id"] in {"A1", "A2", "A3"} else 3
        used = rows[:effective]
        summary = {
            "variant_id": variant["id"], "variant_name": variant["name"],
            "description": variant["desc"], "effective_independent_runs": effective,
            "reported_seed_rows": len(rows),
        }
        for metric in metrics:
            mean, std = mean_std([float(r[metric]) for r in used])
            summary[f"{metric}_mean"], summary[f"{metric}_std"] = mean, std
        summary["unique_accepted_error_images"] = len({
            d["image_path"] for d in DETAILS
            if d["variant_id"] == variant["id"] and d["is_accepted_error"]
        })
        summary["unique_normal_false_alarm_images"] = len({
            d["image_path"] for d in DETAILS
            if d["variant_id"] == variant["id"] and d["is_normal_false_alarm"]
        })
        out.append(summary)
    return out


SUMMARY = summarize()
wcsv(OUT / "ablation_summary_mean_std.csv", SUMMARY)
BY_ID = {row["variant_id"]: row for row in SUMMARY}


def delta(label: str, source: str, reference: str) -> dict[str, Any]:
    s, r = BY_ID[source], BY_ID[reference]
    return {
        "comparison": label, "source_variant": source, "reference_variant": reference,
        "delta_accepted_errors": s["accepted_errors_mean"] - r["accepted_errors_mean"],
        "delta_normal_fpr": s["normal_fpr_mean"] - r["normal_fpr_mean"],
        "delta_anomaly_coverage": s["anomaly_coverage_mean"] - r["anomaly_coverage_mean"],
        "delta_selective_accuracy":
            s["selective_accuracy_mean"] - r["selective_accuracy_mean"],
        "delta_broken_recall": s["broken_recall_mean"] - r["broken_recall_mean"],
        "delta_foreign_recall": s["foreign_recall_mean"] - r["foreign_recall_mean"],
        "delta_bird_recall": s["bird_recall_mean"] - r["bird_recall_mean"],
        "delta_combined_accuracy":
            s["combined_automatic_accuracy_mean"] - r["combined_automatic_accuracy_mean"],
    }


CONTRIBUTIONS = [
    delta("Segmentation HN contribution", "A4", "A3"),
    delta("Detector HN contribution", "A5", "A3"),
    delta("Both HN plus full fusion contribution", "A7", "A3"),
    delta("Review mechanism contribution", "A7", "A6"),
    delta("Class-specific versus global threshold", "A3", "A2"),
]
wcsv(OUT / "component_contribution_deltas.csv", CONTRIBUTIONS)
wcsv(OUT / "accepted_error_cases_all_variants.csv",
     [d for d in DETAILS if d["is_accepted_error"]])
wcsv(OUT / "normal_false_alarm_cases_all_variants.csv",
     [d for d in DETAILS if d["is_normal_false_alarm"]])


def verify() -> list[str]:
    expected = {
        42: dict(normal_fpr=3/115, anomaly_coverage=79/86, accepted_errors=1),
        43: dict(normal_fpr=2/115, anomaly_coverage=78/86, accepted_errors=1),
        44: dict(normal_fpr=6/115, anomaly_coverage=77/86, accepted_errors=0),
    }
    warnings = []
    for seed in SEEDS:
        row = next(r for r in PER_SEED if r["variant_id"] == "A7" and r["seed"] == seed)
        for metric, target in expected[seed].items():
            if abs(float(row[metric]) - target) > 1e-6:
                warnings.append(
                    f"A7 seed{seed} {metric}: actual={row[metric]}, expected={target}"
                )
    if abs(BY_ID["A3"]["normal_fpr_mean"] - 31/115) > 1e-6:
        warnings.append(
            f"A3 Normal FPR未复现31/115：actual={BY_ID['A3']['normal_fpr_mean']}"
        )
    return warnings


WARNINGS = verify()
wjson(OUT / "stage9b_full_system_component_ablation_report.json", {
    "experiment": "Stage 9B V3 full-system component ablation evaluation",
    "script_version": VERSION, "training_performed": False,
    "test_set_used_for_parameter_selection": False,
    "old_baseline_note":
        "A1-A3 use one frozen pre-HN baseline; effective independent runs=1.",
    "new_model_note": "A4-A7 use seed-specific Stage 7C caches.",
    "class_thresholds": {NAMES[c]: value for c, value in THR.items()},
    "global_threshold": GLOBAL_THR, "test_images": len(TEST_ROWS),
    "test_anomaly_images": sum(r["gt"] != NORMAL for r in TEST_ROWS),
    "test_normal_images": sum(r["gt"] == NORMAL for r in TEST_ROWS),
    "variants": VARIANTS, "per_seed_metrics": PER_SEED,
    "summary": SUMMARY, "component_contributions": CONTRIBUTIONS,
    "verification_warnings": WARNINGS,
})

print("=" * 118)
print("Stage 9B V3 输入与复现审计")
print("=" * 118)
print(f"脚本版本：{VERSION}")
print(f"固定测试图像={len(TEST_ROWS)} | "
      f"异常={sum(r['gt'] != NORMAL for r in TEST_ROWS)} | "
      f"正常={sum(r['gt'] == NORMAL for r in TEST_ROWS)}")
print(f"A3旧模型类别阈值FPR={BY_ID['A3']['normal_fpr_mean']:.4f}")
print(f"A7完整方法FPR={BY_ID['A7']['normal_fpr_mean']:.4f}")
source_counts = defaultdict(int)
for row in TEST_ROWS:
    source_counts["normal_schema" if row["type"] == "normal" else "anomaly_schema"] += 1
print(
    f"缓存结构审计：异常结构={source_counts['anomaly_schema']}，"
    f"正常结构={source_counts['normal_schema']}"
)
if WARNINGS:
    print("复现警告：")
    for warning in WARNINGS:
        print("  -", warning)
else:
    print("复现检查通过：A7与Stage 7C既有结果一致。")

print("\n" + "=" * 118)
print("Stage 9B V3 七组正式消融实验汇总")
print("=" * 118)
for row in SUMMARY:
    print(
        f"{row['variant_id']} {row['variant_name']} | "
        f"FPR={row['normal_fpr_mean']:.4f}±{row['normal_fpr_std']:.4f} | "
        f"Coverage={row['anomaly_coverage_mean']:.4f}±{row['anomaly_coverage_std']:.4f} | "
        f"SelAcc={row['selective_accuracy_mean']:.4f}±{row['selective_accuracy_std']:.4f} | "
        f"Errors={row['accepted_errors_mean']:.3f}±{row['accepted_errors_std']:.3f} | "
        f"Rb={row['broken_recall_mean']:.4f} | "
        f"Rf={row['foreign_recall_mean']:.4f} | "
        f"Rn={row['bird_recall_mean']:.4f} | "
        f"Combined={row['combined_automatic_accuracy_mean']:.4f}"
        f"±{row['combined_automatic_accuracy_std']:.4f}"
    )

print("\n" + "=" * 118)
print("Stage 9B V3 关键组件贡献")
print("=" * 118)
for row in CONTRIBUTIONS:
    print(
        f"{row['comparison']} | "
        f"ΔFPR={row['delta_normal_fpr']:+.4f} | "
        f"ΔCoverage={row['delta_anomaly_coverage']:+.4f} | "
        f"ΔSelAcc={row['delta_selective_accuracy']:+.4f} | "
        f"ΔErrors={row['delta_accepted_errors']:+.3f} | "
        f"ΔCombined={row['delta_combined_accuracy']:+.4f}"
    )

print("\n结果目录：", OUT)
for name in [
    "variant_definitions.csv", "old_score_extraction_audit.csv",
    "per_seed_ablation_metrics.csv", "ablation_summary_mean_std.csv",
    "component_contribution_deltas.csv",
    "accepted_error_cases_all_variants.csv",
    "normal_false_alarm_cases_all_variants.csv",
    "stage9b_full_system_component_ablation_report.json",
]:
    print(OUT / name)
