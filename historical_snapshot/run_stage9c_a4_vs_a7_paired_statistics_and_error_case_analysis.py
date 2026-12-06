from __future__ import annotations

import csv
import json
import math
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import binomtest


ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"
ABL = RUNS / "stage9b2b_matched_seed_system_ablation_evaluation_v2"
HN = RUNS / "stage7c_3seed_leakage_free_v3"
OUT = RUNS / "stage9c_a4_vs_a7_paired_statistics_and_error_analysis"

SEEDS = [42, 43, 44]
B, F, N, NORMAL, REVIEW = 0, 1, 2, 3, 4
NAMES = {
    B: "broken_strand",
    F: "foreign_object",
    N: "bird_nest",
    NORMAL: "normal",
    REVIEW: "review",
}
THR = {B: 0.30, F: 0.25, N: 0.25}

N_BOOT = int(os.getenv("N_BOOT", "50000"))
N_PERM = int(os.getenv("N_PERM", "100000"))
RNG_SEED = int(os.getenv("RANDOM_SEED", "20260802"))
MAX_MONTAGE_ITEMS = int(os.getenv("MAX_MONTAGE_ITEMS", "16"))
VERSION = "stage9c_v1_20260802"


def rjson(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def wjson(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def rcsv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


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


def lookup(cache: dict[str, Any], path: str) -> Any:
    if path in cache:
        return cache[path]
    resolved = [
        value for key, value in cache.items()
        if str(Path(key).resolve()) == path
    ]
    if len(resolved) == 1:
        return resolved[0]
    basename = [
        value for key, value in cache.items()
        if Path(key).name == Path(path).name
    ]
    if len(basename) == 1:
        return basename[0]
    raise KeyError(f"缓存中无法唯一找到：{path}")


def load_manifest() -> list[dict[str, Any]]:
    rows = []
    for row in rcsv(ABL / "fixed_system_test_manifest.csv"):
        path = str(Path(row["image_path"]).resolve())
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        rows.append({
            "image": row["image"],
            "image_path": path,
            "type": row["type"],
            "gt": int(row["gt"]),
        })
    support = Counter(row["gt"] for row in rows)
    expected = {B: 59, F: 15, N: 12, NORMAL: 115}
    if len(rows) != 201 or dict(support) != expected:
        raise RuntimeError(f"固定测试集错误：n={len(rows)}, support={dict(support)}")
    return rows


def load_scores(seed: int, manifest: list[dict[str, Any]]):
    base_det = rjson(
        ABL / "baseline_score_cache" / f"seed_{seed}" / "detect_scores.json"
    )
    hn_seg = rjson(HN / f"seed_{seed}" / "seg_scores.json")
    hn_det = rjson(HN / f"seed_{seed}" / "det_scores.json")

    a4, a7 = {}, {}
    for row in manifest:
        path = row["image_path"]
        seg = float(lookup(hn_seg, path))
        base = lookup(base_det, path)
        det = lookup(hn_det, path)
        a4[path] = {
            "broken": seg,
            "foreign": float(base["foreign"]),
            "bird": float(base["bird"]),
        }
        a7[path] = {
            "broken": seg,
            "foreign": float(det["foreign"]),
            "bird": float(det["bird"]),
        }
    return a4, a7


def decide(scores: dict[str, float]) -> int:
    values = {
        B: float(scores["broken"]),
        F: float(scores["foreign"]),
        N: float(scores["bird"]),
    }
    active = [c for c in [B, F, N] if values[c] >= THR[c]]
    return max(active, key=lambda c: (values[c], -c)) if active else REVIEW


def flags(gt: int, pred: int) -> dict[str, int]:
    normal = gt == NORMAL
    anomaly = not normal
    return {
        "normal_false_alarm": int(normal and pred != REVIEW),
        "combined_automatic_correct": int(
            (normal and pred == REVIEW) or (anomaly and pred == gt)
        ),
        "anomaly_automatic_correct": int(anomaly and pred == gt),
        "anomaly_accepted_error": int(
            anomaly and pred != REVIEW and pred != gt
        ),
        "anomaly_coverage": int(anomaly and pred != REVIEW),
        "broken_correct": int(gt == B and pred == B),
        "foreign_correct": int(gt == F and pred == F),
        "bird_correct": int(gt == N and pred == N),
        "normal_false_broken": int(normal and pred == B),
        "normal_false_foreign": int(normal and pred == F),
        "normal_false_bird": int(normal and pred == N),
    }


def transition(gt: int, p4: int, p7: int) -> str:
    if p4 == p7:
        return "unchanged"
    if gt == NORMAL:
        if p4 != REVIEW and p7 == REVIEW:
            return "normal_fp_resolved_by_a7"
        if p4 == REVIEW and p7 != REVIEW:
            return "normal_fp_introduced_by_a7"
        if p4 != REVIEW and p7 != REVIEW:
            return "normal_fp_class_changed"
        return "normal_other"

    c4, c7 = p4 == gt, p7 == gt
    w4 = p4 != REVIEW and not c4
    w7 = p7 != REVIEW and not c7
    if w4 and c7:
        return "anomaly_wrong_to_correct"
    if w4 and p7 == REVIEW:
        return "anomaly_wrong_to_review"
    if c4 and w7:
        return "anomaly_correct_to_wrong"
    if p4 == REVIEW and w7:
        return "anomaly_review_to_wrong"
    if p4 == REVIEW and c7:
        return "anomaly_review_to_correct"
    if c4 and p7 == REVIEW:
        return "anomaly_correct_to_review"
    if w4 and w7:
        return "anomaly_wrong_class_changed"
    if p4 == REVIEW and p7 != REVIEW:
        return "anomaly_review_to_accept"
    if p4 != REVIEW and p7 == REVIEW:
        return "anomaly_accept_to_review"
    return "anomaly_other_change"


def build_records(manifest: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for seed in SEEDS:
        a4, a7 = load_scores(seed, manifest)
        for row in manifest:
            path, gt = row["image_path"], int(row["gt"])
            s4, s7 = a4[path], a7[path]
            p4, p7 = decide(s4), decide(s7)
            f4, f7 = flags(gt, p4), flags(gt, p7)
            record = {
                "seed": seed,
                "image": row["image"],
                "image_path": path,
                "type": row["type"],
                "gt": gt,
                "gt_name": NAMES[gt],
                "a4_prediction": p4,
                "a4_prediction_name": NAMES[p4],
                "a7_prediction": p7,
                "a7_prediction_name": NAMES[p7],
                "a4_broken_score": s4["broken"],
                "a4_foreign_score": s4["foreign"],
                "a4_bird_score": s4["bird"],
                "a7_broken_score": s7["broken"],
                "a7_foreign_score": s7["foreign"],
                "a7_bird_score": s7["bird"],
                "delta_foreign_score": s7["foreign"] - s4["foreign"],
                "delta_bird_score": s7["bird"] - s4["bird"],
                "transition_category": transition(gt, p4, p7),
            }
            for metric, value in f4.items():
                record[f"a4_{metric}"] = value
            for metric, value in f7.items():
                record[f"a7_{metric}"] = value
            output.append(record)
    return output


def verify(records: list[dict[str, Any]]) -> list[str]:
    reference = {
        (row["variant_id"], int(row["seed"])): row
        for row in rcsv(ABL / "per_seed_matched_ablation_metrics.csv")
        if row["variant_id"] in {"A4", "A7"}
    }
    warnings = []
    for seed in SEEDS:
        seed_rows = [r for r in records if int(r["seed"]) == seed]
        anomaly = [r for r in seed_rows if int(r["gt"]) != NORMAL]
        normal = [r for r in seed_rows if int(r["gt"]) == NORMAL]
        for variant in ["a4", "a7"]:
            actual = {
                "normal_fpr": sum(
                    r[f"{variant}_normal_false_alarm"] for r in normal
                ) / len(normal),
                "anomaly_coverage": sum(
                    r[f"{variant}_anomaly_coverage"] for r in anomaly
                ) / len(anomaly),
                "accepted_errors": sum(
                    r[f"{variant}_anomaly_accepted_error"] for r in anomaly
                ),
                "combined_automatic_accuracy": sum(
                    r[f"{variant}_combined_automatic_correct"] for r in seed_rows
                ) / len(seed_rows),
            }
            target = reference[(variant.upper(), seed)]
            for metric, value in actual.items():
                if abs(value - float(target[metric])) > 1e-9:
                    warnings.append(
                        f"{variant.upper()} seed{seed} {metric}: "
                        f"actual={value}, expected={target[metric]}"
                    )
    return warnings


ENDPOINTS = [
    ("normal_false_alarm", "Normal false-alarm event", "lower", lambda r: r["gt"] == NORMAL),
    ("combined_automatic_correct", "Combined automatic correctness", "higher", lambda r: True),
    ("anomaly_automatic_correct", "Anomaly automatic correctness", "higher", lambda r: r["gt"] != NORMAL),
    ("anomaly_accepted_error", "Accepted anomaly error event", "lower", lambda r: r["gt"] != NORMAL),
    ("anomaly_coverage", "Anomaly automatic coverage", "higher", lambda r: r["gt"] != NORMAL),
    ("broken_correct", "Broken-strand correct recognition", "higher", lambda r: r["gt"] == B),
    ("foreign_correct", "Foreign-object correct recognition", "higher", lambda r: r["gt"] == F),
    ("bird_correct", "Bird-nest correct recognition", "higher", lambda r: r["gt"] == N),
    ("normal_false_broken", "Normal false broken-strand event", "lower", lambda r: r["gt"] == NORMAL),
    ("normal_false_foreign", "Normal false foreign-object event", "lower", lambda r: r["gt"] == NORMAL),
    ("normal_false_bird", "Normal false bird-nest event", "lower", lambda r: r["gt"] == NORMAL),
]


def mcnemar(a4: np.ndarray, a7: np.ndarray) -> dict[str, Any]:
    n00 = int(np.sum((a4 == 0) & (a7 == 0)))
    n01 = int(np.sum((a4 == 0) & (a7 == 1)))
    n10 = int(np.sum((a4 == 1) & (a7 == 0)))
    n11 = int(np.sum((a4 == 1) & (a7 == 1)))
    discordant = n01 + n10
    p = 1.0 if discordant == 0 else float(
        binomtest(min(n01, n10), discordant, 0.5).pvalue
    )
    return {
        "n00": n00,
        "n01_a4_0_a7_1": n01,
        "n10_a4_1_a7_0": n10,
        "n11": n11,
        "discordant_pairs": discordant,
        "a4_rate": float(a4.mean()),
        "a7_rate": float(a7.mean()),
        "risk_difference_a7_minus_a4": float((a7 - a4).mean()),
        "mcnemar_exact_p": p,
    }


def per_seed_tests(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for metric, label, direction, subset_fn in ENDPOINTS:
        for seed in SEEDS:
            subset = [
                r for r in records
                if int(r["seed"]) == seed and subset_fn(r)
            ]
            a4 = np.array([r[f"a4_{metric}"] for r in subset], dtype=int)
            a7 = np.array([r[f"a7_{metric}"] for r in subset], dtype=int)
            rows.append({
                "endpoint": metric,
                "endpoint_label": label,
                "direction": direction,
                "seed": seed,
                "sample_size": len(subset),
                **mcnemar(a4, a7),
            })
    return rows


def cluster_values(
    records: list[dict[str, Any]],
    metric: str,
    subset_fn,
) -> tuple[np.ndarray, np.ndarray]:
    subset = [r for r in records if subset_fn(r)]
    by_image: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for row in subset:
        by_image[row["image_path"]][int(row["seed"])] = row
    paths = sorted(by_image)
    if any(set(by_image[path]) != set(SEEDS) for path in paths):
        raise RuntimeError(f"{metric}存在缺失种子")
    a4 = np.array([
        [by_image[path][seed][f"a4_{metric}"] for seed in SEEDS]
        for path in paths
    ], dtype=float)
    a7 = np.array([
        [by_image[path][seed][f"a7_{metric}"] for seed in SEEDS]
        for path in paths
    ], dtype=float)
    return a4, a7


def bootstrap_ci(d: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    n = len(d)
    values = np.empty(N_BOOT)
    step, offset = min(5000, N_BOOT), 0
    while offset < N_BOOT:
        current = min(step, N_BOOT - offset)
        idx = rng.integers(0, n, size=(current, n))
        values[offset:offset + current] = d[idx].mean(axis=1)
        offset += current
    return tuple(float(x) for x in np.quantile(values, [0.025, 0.975]))


def sign_flip_p(d: np.ndarray, rng: np.random.Generator):
    d = d[np.abs(d) > 1e-15]
    if len(d) == 0:
        return 1.0, "no_discordance", 1
    observed, n = abs(float(d.mean())), len(d)
    if n <= 20:
        total, extreme = 1 << n, 0
        for mask in range(total):
            signs = np.ones(n)
            for bit in range(n):
                if (mask >> bit) & 1:
                    signs[bit] = -1
            if abs(float((d * signs).mean())) >= observed - 1e-15:
                extreme += 1
        return extreme / total, "exact_cluster_sign_flip", total

    extreme = completed = 0
    step = min(5000, N_PERM)
    while completed < N_PERM:
        current = min(step, N_PERM - completed)
        signs = rng.choice([-1.0, 1.0], size=(current, n))
        stats = np.abs((signs * d).mean(axis=1))
        extreme += int(np.sum(stats >= observed - 1e-15))
        completed += current
    return (extreme + 1) / (N_PERM + 1), "monte_carlo_cluster_sign_flip", N_PERM


def cluster_tests(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for index, (metric, label, direction, subset_fn) in enumerate(ENDPOINTS):
        a4, a7 = cluster_values(records, metric, subset_fn)
        d = (a7 - a4).mean(axis=1)
        observed = float(d.mean())
        low, high = bootstrap_ci(
            d, np.random.default_rng(RNG_SEED + index * 100 + 11)
        )
        p, method, repetitions = sign_flip_p(
            d, np.random.default_rng(RNG_SEED + index * 100 + 37)
        )
        favorable = observed if direction == "higher" else -observed
        rows.append({
            "endpoint": metric,
            "endpoint_label": label,
            "direction": direction,
            "image_clusters": len(d),
            "seed_image_observations": int(a4.size),
            "a4_rate": float(a4.mean()),
            "a7_rate": float(a7.mean()),
            "risk_difference_a7_minus_a4": observed,
            "risk_difference_percent_points": observed * 100,
            "bootstrap_95ci_low": low,
            "bootstrap_95ci_high": high,
            "bootstrap_95ci_low_percent_points": low * 100,
            "bootstrap_95ci_high_percent_points": high * 100,
            "cluster_sign_flip_p": float(p),
            "cluster_sign_flip_method": method,
            "cluster_sign_flip_repetitions": repetitions,
            "favorable_effect_for_a7": favorable,
            "a7_better_directionally": int(favorable > 0),
            "statistically_significant_0_05": int(p < 0.05),
        })
    return rows


def transition_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for seed in SEEDS:
        subset = [r for r in records if int(r["seed"]) == seed]
        counts = Counter(r["transition_category"] for r in subset)
        for category, count in sorted(counts.items()):
            rows.append({
                "scope": "per_seed",
                "seed": seed,
                "transition_category": category,
                "count": count,
                "unique_images": len({
                    r["image_path"] for r in subset
                    if r["transition_category"] == category
                }),
            })
    counts = Counter(r["transition_category"] for r in records)
    for category, count in sorted(counts.items()):
        rows.append({
            "scope": "all_seed_image_pairs",
            "seed": "all",
            "transition_category": category,
            "count": count,
            "unique_images": len({
                r["image_path"] for r in records
                if r["transition_category"] == category
            }),
        })
    return rows


def unique_changed(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_image[row["image_path"]].append(row)
    rows = []
    for path, items in sorted(by_image.items()):
        changed = [r for r in items if r["transition_category"] != "unchanged"]
        if not changed:
            continue
        categories = Counter(r["transition_category"] for r in changed)
        rows.append({
            "image": items[0]["image"],
            "image_path": path,
            "gt": items[0]["gt"],
            "gt_name": items[0]["gt_name"],
            "changed_seed_count": len(changed),
            "changed_seeds": "|".join(str(r["seed"]) for r in changed),
            "transition_categories": "|".join(
                f"{key}:{value}" for key, value in sorted(categories.items())
            ),
            "a4_predictions": "|".join(
                f"{r['seed']}:{r['a4_prediction_name']}"
                for r in sorted(items, key=lambda x: int(x["seed"]))
            ),
            "a7_predictions": "|".join(
                f"{r['seed']}:{r['a7_prediction_name']}"
                for r in sorted(items, key=lambda x: int(x["seed"]))
            ),
        })
    return rows


def make_montage(rows: list[dict[str, Any]], path: Path) -> None:
    rows = rows[:MAX_MONTAGE_ITEMS]
    if not rows:
        return
    columns, thumb_w, thumb_h, caption_h = min(4, len(rows)), 340, 250, 88
    nrows = math.ceil(len(rows) / columns)
    canvas = Image.new("RGB", (columns * thumb_w, nrows * (thumb_h + caption_h)), "white")
    draw, font = ImageDraw.Draw(canvas), ImageFont.load_default()

    for index, row in enumerate(rows):
        x = (index % columns) * thumb_w
        y = (index // columns) * (thumb_h + caption_h)
        try:
            image = Image.open(row["image_path"]).convert("RGB")
            image.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            tile = Image.new("RGB", (thumb_w, thumb_h), "white")
            tile.paste(image, ((thumb_w - image.width) // 2, (thumb_h - image.height) // 2))
        except Exception:
            tile = Image.new("RGB", (thumb_w, thumb_h), "gray")
        canvas.paste(tile, (x, y))
        lines = [
            f"seed{row['seed']} GT={row['gt_name']}",
            f"A4={row['a4_prediction_name']} A7={row['a7_prediction_name']}",
            f"A4 F/N={row['a4_foreign_score']:.3f}/{row['a4_bird_score']:.3f}",
            f"A7 F/N={row['a7_foreign_score']:.3f}/{row['a7_bird_score']:.3f}",
        ]
        for line_index, line in enumerate(lines):
            draw.text((x + 4, y + thumb_h + 4 + 19 * line_index), line, fill="black", font=font)
        draw.rectangle((x, y, x + thumb_w - 1, y + thumb_h + caption_h - 1), outline="black")

    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=92)


def montage_manifest(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    categories = sorted({
        r["transition_category"] for r in records
        if r["transition_category"] != "unchanged"
    })
    for category in categories:
        for seed in SEEDS:
            subset = sorted(
                [
                    r for r in records
                    if r["transition_category"] == category
                    and int(r["seed"]) == seed
                ],
                key=lambda r: (r["gt"], r["image"]),
            )
            if not subset:
                continue
            path = OUT / "case_montages" / f"{category}_seed{seed}.jpg"
            make_montage(subset, path)
            rows.append({
                "transition_category": category,
                "seed": seed,
                "case_count": len(subset),
                "montage_items": min(len(subset), MAX_MONTAGE_ITEMS),
                "montage_path": str(path),
            })
    return rows


def main() -> None:
    print("=" * 116)
    print("Stage 9C A4与A7图像级配对统计检验及误差案例对比")
    print("=" * 116)
    print(f"脚本版本：{VERSION}")
    print(f"Bootstrap={N_BOOT} | permutation={N_PERM}")
    print(f"输出目录：{OUT}")

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    records = build_records(manifest)

    if len(records) != 603:
        raise RuntimeError(f"应有603条图像-种子记录，当前={len(records)}")

    warnings = verify(records)
    if warnings:
        wjson(OUT / "reproduction_failure.json", warnings)
        raise RuntimeError("A4/A7复现失败：\n" + "\n".join(warnings))

    print("\n复现审计通过：A4、A7完全复现Stage 9B-2B。")

    seed_tests = per_seed_tests(records)
    cluster_rows = cluster_tests(records)
    transition_rows = transition_summary(records)
    unique_rows = unique_changed(records)
    changed = [r for r in records if r["transition_category"] != "unchanged"]
    montage_rows = montage_manifest(records)

    wcsv(OUT / "a4_a7_all_image_level_outcomes.csv", records)
    wcsv(OUT / "a4_a7_changed_prediction_cases.csv", changed)
    wcsv(OUT / "per_seed_exact_mcnemar_tests.csv", seed_tests)
    wcsv(OUT / "image_cluster_bootstrap_permutation_tests.csv", cluster_rows)
    wcsv(OUT / "transition_category_summary.csv", transition_rows)
    wcsv(OUT / "unique_changed_image_summary.csv", unique_rows)
    wcsv(OUT / "case_montage_manifest.csv", montage_rows)

    key_names = {
        "normal_false_alarm",
        "combined_automatic_correct",
        "anomaly_accepted_error",
        "anomaly_coverage",
        "foreign_correct",
        "bird_correct",
    }
    key_rows = [r for r in cluster_rows if r["endpoint"] in key_names]
    wcsv(OUT / "paper_ready_key_paired_tests.csv", key_rows)

    report = {
        "experiment": "Stage 9C A4 versus A7 paired analysis",
        "script_version": VERSION,
        "comparison": {
            "A4": "HN segmentation + baseline detector",
            "A7": "HN segmentation + HN detector",
            "isolated_component": "Detector hard-negative fine-tuning",
        },
        "fixed_test": {
            "images": 201,
            "seed_image_pairs": 603,
            "broken": 59,
            "foreign_object": 15,
            "bird_nest": 12,
            "normal": 115,
        },
        "methods": {
            "per_seed": "two-sided exact McNemar test",
            "across_seeds": (
                "image-cluster bootstrap CI and image-cluster sign-flip test; "
                "three seed outcomes remain grouped by image"
            ),
            "bootstrap_repetitions": N_BOOT,
            "permutation_repetitions": N_PERM,
            "random_seed": RNG_SEED,
        },
        "cluster_tests": cluster_rows,
        "transition_summary": transition_rows,
        "unique_changed_images": len(unique_rows),
        "montages": montage_rows,
    }
    wjson(OUT / "stage9c_a4_vs_a7_paired_analysis_report.json", report)

    print("\n" + "=" * 116)
    print("Stage 9C 图像聚类配对检验")
    print("=" * 116)
    for row in key_rows:
        print(
            f"{row['endpoint']} | A4={row['a4_rate']:.4f} | "
            f"A7={row['a7_rate']:.4f} | "
            f"Δ={row['risk_difference_percent_points']:+.2f} pp | "
            f"95%CI=[{row['bootstrap_95ci_low_percent_points']:+.2f}, "
            f"{row['bootstrap_95ci_high_percent_points']:+.2f}] pp | "
            f"p={row['cluster_sign_flip_p']:.6f}"
        )

    print("\n" + "=" * 116)
    print("Stage 9C 关键误差转移")
    print("=" * 116)
    counts = Counter(r["transition_category"] for r in records)
    for category in [
        "normal_fp_resolved_by_a7",
        "normal_fp_introduced_by_a7",
        "normal_fp_class_changed",
        "anomaly_wrong_to_correct",
        "anomaly_wrong_to_review",
        "anomaly_correct_to_wrong",
        "anomaly_review_to_wrong",
        "anomaly_review_to_correct",
        "anomaly_correct_to_review",
        "anomaly_wrong_class_changed",
    ]:
        if not counts[category]:
            continue
        unique_count = len({
            r["image_path"] for r in records
            if r["transition_category"] == category
        })
        print(
            f"{category} | seed-image pairs={counts[category]} | "
            f"unique images={unique_count}"
        )

    print("\n结果目录：", OUT)
    for name in [
        "a4_a7_all_image_level_outcomes.csv",
        "a4_a7_changed_prediction_cases.csv",
        "per_seed_exact_mcnemar_tests.csv",
        "image_cluster_bootstrap_permutation_tests.csv",
        "paper_ready_key_paired_tests.csv",
        "transition_category_summary.csv",
        "unique_changed_image_summary.csv",
        "case_montage_manifest.csv",
        "stage9c_a4_vs_a7_paired_analysis_report.json",
    ]:
        print(OUT / name)
    print(OUT / "case_montages")


if __name__ == "__main__":
    main()
