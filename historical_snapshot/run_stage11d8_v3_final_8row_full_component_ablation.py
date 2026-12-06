from pathlib import Path
import json
import math
import numpy as np
import pandas as pd

# ============================================================
# Stage11D8-V3
# Final 8-row matched full-component ablation
#
# IMPORTANT:
#   - NO training
#   - NO GPU inference
#   - NO threshold retuning
#   - Reuses existing matched 3-seed per-image confidence caches
# ============================================================

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

SRC = RUNS / "stage9b2b_matched_seed_system_ablation_evaluation_v2"
HN_ROOT = RUNS / "stage7c_3seed_leakage_free_v3"

FIXED = SRC / "fixed_system_test_manifest.csv"

OUT = RUNS / "stage11d8_v3_final_8row_full_component_ablation"

SEEDS = [42, 43, 44]

# Formal fixed class-specific thresholds
TAU_B = 0.30
TAU_F = 0.25
TAU_N = 0.25

# Global-threshold ablation
GLOBAL_TAU = 0.25

CLASSES = ["broken", "foreign", "bird"]

EXPECTED = {
    "normal": 115,
    "broken": 59,
    "foreign": 15,
    "bird": 12,
}

BOOT_N = 20000
SIGN_N = 50000
RNG_SEED = 20260830


# ============================================================
# Final paper 8-row ablation design
#
# C0 Basic:
#   baseline experts + no gate + forced raw-max prediction
#
# C1 + Class Gate:
#   baseline experts + class-specific thresholds
#   + forced raw fallback if no class passes
#
# C2 + Selective:
#   baseline experts + class-specific thresholds
#   + selective reject if no class passes
#   == locked matched baseline (old A3)
#
# C3 Proposed:
#   Seg-HN + baseline detector + class gate + selective
#   == formal final method (old A4)
#
# C4 Proposed w/o Class Gate:
#   Seg-HN + baseline detector + global gate + selective
#
# C5 Proposed w/o Selective:
#   Seg-HN + baseline detector + class gate + forced fallback
#
# C6 Det-HN:
#   baseline segmentation + HN detector + class gate + selective
#   == old A5
#
# C7 Dual-HN:
#   HN segmentation + HN detector + class gate + selective
#   == old A7
# ============================================================

VARIANTS = [
    {
        "id": "C0",
        "name": "Basic",
        "seg": "baseline",
        "det": "baseline",
        "gate": "none",
        "selective": False,
        "seg_hn": 0,
        "det_hn": 0,
        "class_gate": 0,
        "selective_decision": 0,
        "newly_computed": 1,
    },
    {
        "id": "C1",
        "name": "+ Class Gate",
        "seg": "baseline",
        "det": "baseline",
        "gate": "class",
        "selective": False,
        "seg_hn": 0,
        "det_hn": 0,
        "class_gate": 1,
        "selective_decision": 0,
        "newly_computed": 1,
    },
    {
        "id": "C2",
        "name": "+ Selective",
        "seg": "baseline",
        "det": "baseline",
        "gate": "class",
        "selective": True,
        "seg_hn": 0,
        "det_hn": 0,
        "class_gate": 1,
        "selective_decision": 1,
        "newly_computed": 0,
    },
    {
        "id": "C3",
        "name": "Proposed",
        "seg": "hn",
        "det": "baseline",
        "gate": "class",
        "selective": True,
        "seg_hn": 1,
        "det_hn": 0,
        "class_gate": 1,
        "selective_decision": 1,
        "newly_computed": 0,
    },
    {
        "id": "C4",
        "name": "Proposed w/o Class Gate",
        "seg": "hn",
        "det": "baseline",
        "gate": "global",
        "selective": True,
        "seg_hn": 1,
        "det_hn": 0,
        "class_gate": 0,
        "selective_decision": 1,
        "newly_computed": 1,
    },
    {
        "id": "C5",
        "name": "Proposed w/o Selective",
        "seg": "hn",
        "det": "baseline",
        "gate": "class",
        "selective": False,
        "seg_hn": 1,
        "det_hn": 0,
        "class_gate": 1,
        "selective_decision": 0,
        "newly_computed": 1,
    },
    {
        "id": "C6",
        "name": "Det-HN",
        "seg": "baseline",
        "det": "hn",
        "gate": "class",
        "selective": True,
        "seg_hn": 0,
        "det_hn": 1,
        "class_gate": 1,
        "selective_decision": 1,
        "newly_computed": 0,
    },
    {
        "id": "C7",
        "name": "Dual-HN",
        "seg": "hn",
        "det": "hn",
        "gate": "class",
        "selective": True,
        "seg_hn": 1,
        "det_hn": 1,
        "class_gate": 1,
        "selective_decision": 1,
        "newly_computed": 0,
    },
]


# Main module effects used in paper discussion.
# The two final-method leave-one-component-out comparisons
# are especially important:
#   C3 vs C4 -> class-specific gate
#   C3 vs C5 -> selective decision
MODULE_EFFECTS = [
    {
        "effect": "Class Gate incremental effect (baseline experts)",
        "source": "C1",
        "reference": "C0",
    },
    {
        "effect": "Selective Decision incremental effect (baseline experts)",
        "source": "C2",
        "reference": "C1",
    },
    {
        "effect": "Seg-HN contribution",
        "source": "C3",
        "reference": "C2",
    },
    {
        "effect": "Class-specific Gate contribution in Proposed",
        "source": "C3",
        "reference": "C4",
    },
    {
        "effect": "Selective Decision contribution in Proposed",
        "source": "C3",
        "reference": "C5",
    },
    {
        "effect": "Detector-HN contribution",
        "source": "C6",
        "reference": "C2",
    },
    {
        "effect": "Dual-HN contribution",
        "source": "C7",
        "reference": "C2",
    },
    {
        "effect": "Proposed versus Dual-HN",
        "source": "C3",
        "reference": "C7",
    },
]


def require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def read_json(path: Path):
    return json.loads(require(path).read_text(encoding="utf-8"))


def normalize_label(value):
    s = (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

    if "broken" in s or "strand" in s:
        return "broken"
    if "foreign" in s:
        return "foreign"
    if "bird" in s or "nest" in s:
        return "bird"
    if "normal" in s or "negative" in s or "background" in s:
        return "normal"

    return s


def load_fixed201():
    frame = pd.read_csv(require(FIXED))

    if len(frame) != 201:
        raise RuntimeError(
            f"fixed201 row count = {len(frame)}, expected 201"
        )

    if "image_path" not in frame.columns:
        raise RuntimeError(
            f"fixed201 manifest has no image_path column: {list(frame.columns)}"
        )

    resolved = False

    # First try textual GT columns.
    for col in ["gt_name", "gt", "type"]:
        if col not in frame.columns:
            continue

        mapped = frame[col].map(normalize_label)
        counts = mapped.value_counts().to_dict()

        if all(
            int(counts.get(k, 0)) == v
            for k, v in EXPECTED.items()
        ):
            frame["gt_name"] = mapped
            resolved = True
            print(f"GT labels resolved directly from column: {col}")
            break

    # If GT is numeric, use the unique fixed201 class frequencies.
    if not resolved:
        for col in ["gt", "type"]:
            if col not in frame.columns:
                continue

            counts = frame[col].value_counts(dropna=False).to_dict()

            if sorted(int(v) for v in counts.values()) != sorted(
                EXPECTED.values()
            ):
                continue

            count_to_label = {
                115: "normal",
                59: "broken",
                15: "foreign",
                12: "bird",
            }

            mapping = {
                raw_code: count_to_label[int(count)]
                for raw_code, count in counts.items()
            }

            frame["gt_name"] = frame[col].map(mapping)
            resolved = True

            print(
                f"GT labels resolved by fixed201 frequency audit "
                f"from column: {col}"
            )
            print("Raw code -> label mapping:", mapping)
            break

    if not resolved:
        raise RuntimeError(
            "Cannot resolve fixed201 GT labels. "
            f"Columns = {list(frame.columns)}"
        )

    frame["image_key"] = frame["image_path"].astype(str).map(
        lambda x: Path(x).name
    )

    # Avoid possible duplicated basenames from different directories.
    if frame["image_key"].nunique() != 201:
        frame["image_key"] = frame["image_path"].astype(str)

    final_counts = frame["gt_name"].value_counts().to_dict()

    print("fixed201 GT counts:", final_counts)

    if final_counts != EXPECTED:
        raise RuntimeError(
            f"GT count mismatch: {final_counts} != {EXPECTED}"
        )

    return frame


def cache_lookup(cache, image_path):
    image_path = str(image_path)

    if image_path in cache:
        return cache[image_path]

    # Try exact resolved path.
    target = str(Path(image_path).resolve())

    resolved_matches = [
        value
        for key, value in cache.items()
        if str(Path(key).resolve()) == target
    ]

    if len(resolved_matches) == 1:
        return resolved_matches[0]

    # Last fallback: unique basename.
    basename_matches = [
        value
        for key, value in cache.items()
        if Path(key).name == Path(image_path).name
    ]

    if len(basename_matches) == 1:
        return basename_matches[0]

    raise KeyError(
        f"Cannot uniquely find image in cache: {image_path}"
    )


def load_existing_seed_scores(fixed, seed):
    # Matched pre-HN baseline caches from Stage9B-2B.
    baseline_seg_path = (
        SRC
        / "baseline_score_cache"
        / f"seed_{seed}"
        / "segment_scores.json"
    )

    baseline_det_path = (
        SRC
        / "baseline_score_cache"
        / f"seed_{seed}"
        / "detect_scores.json"
    )

    # HN expert caches from formal Stage7C.
    hn_seg_path = (
        HN_ROOT
        / f"seed_{seed}"
        / "seg_scores.json"
    )

    hn_det_path = (
        HN_ROOT
        / f"seed_{seed}"
        / "det_scores.json"
    )

    baseline_seg = read_json(baseline_seg_path)
    baseline_det = read_json(baseline_det_path)
    hn_seg = read_json(hn_seg_path)
    hn_det = read_json(hn_det_path)

    print("\n" + "-" * 110)
    print(f"seed={seed} | reusing existing confidence caches")
    print("-" * 110)
    print("baseline seg:", baseline_seg_path)
    print("baseline det:", baseline_det_path)
    print("HN seg      :", hn_seg_path)
    print("HN det      :", hn_det_path)

    rows = []

    for _, row in fixed.iterrows():
        image_path = str(row["image_path"])

        bs = cache_lookup(
            baseline_seg,
            image_path,
        )

        bd = cache_lookup(
            baseline_det,
            image_path,
        )

        hs = cache_lookup(
            hn_seg,
            image_path,
        )

        hd = cache_lookup(
            hn_det,
            image_path,
        )

        rows.append(
            {
                "image_key": row["image_key"],
                "image_path": image_path,
                "gt_name": row["gt_name"],
                "seed": seed,
                "baseline_broken": float(bs),
                "baseline_foreign": float(bd["foreign"]),
                "baseline_bird": float(bd["bird"]),
                "hn_broken": float(hs),
                "hn_foreign": float(hd["foreign"]),
                "hn_bird": float(hd["bird"]),
            }
        )

    output = pd.DataFrame(rows)

    if len(output) != 201:
        raise RuntimeError(
            f"seed {seed}: cached score rows={len(output)}, expected 201"
        )

    return output


def raw_max(scores):
    # Deterministic tie rule:
    # broken > foreign > bird only for exact numerical ties.
    return max(
        CLASSES,
        key=lambda cls: (
            scores[cls],
            -CLASSES.index(cls),
        ),
    )


def decision_rule(
    broken,
    foreign,
    bird,
    gate,
    selective,
):
    scores = {
        "broken": float(broken),
        "foreign": float(foreign),
        "bird": float(bird),
    }

    # C0: no confidence gate at all.
    if gate == "none":
        return raw_max(scores)

    # Global-gate leave-one-out ablation.
    if gate == "global":
        thresholds = {
            "broken": GLOBAL_TAU,
            "foreign": GLOBAL_TAU,
            "bird": GLOBAL_TAU,
        }

    # Formal class-specific gate.
    elif gate == "class":
        thresholds = {
            "broken": TAU_B,
            "foreign": TAU_F,
            "bird": TAU_N,
        }

    else:
        raise ValueError(f"Unknown gate: {gate}")

    passed = [
        cls
        for cls in CLASSES
        if scores[cls] >= thresholds[cls]
    ]

    # Formal conflict rule:
    # raw maximum confidence among candidates that pass.
    if passed:
        return max(
            passed,
            key=lambda cls: (
                scores[cls],
                -CLASSES.index(cls),
            ),
        )

    # Selective decision:
    # no valid anomaly candidate -> review/reject state.
    if selective:
        return "review"

    # Forced-decision ablation:
    # no candidate passes -> still force raw max anomaly class.
    return raw_max(scores)


def build_all_variants(score_frame):
    frames = []

    for variant in VARIANTS:
        x = score_frame[
            [
                "image_key",
                "image_path",
                "gt_name",
                "seed",
            ]
        ].copy()

        x["variant_id"] = variant["id"]
        x["variant_name"] = variant["name"]
        x["seg_hn"] = variant["seg_hn"]
        x["det_hn"] = variant["det_hn"]
        x["class_gate"] = variant["class_gate"]
        x["selective_decision"] = variant["selective_decision"]
        x["newly_computed"] = variant["newly_computed"]

        x["score_broken"] = score_frame[
            f"{variant['seg']}_broken"
        ]

        x["score_foreign"] = score_frame[
            f"{variant['det']}_foreign"
        ]

        x["score_bird"] = score_frame[
            f"{variant['det']}_bird"
        ]

        x["prediction_name"] = [
            decision_rule(
                broken,
                foreign,
                bird,
                gate=variant["gate"],
                selective=variant["selective"],
            )
            for broken, foreign, bird in zip(
                x["score_broken"],
                x["score_foreign"],
                x["score_bird"],
            )
        ]

        frames.append(x)

    return pd.concat(
        frames,
        ignore_index=True,
    )


def calculate_metrics(frame):
    gt = frame["gt_name"].to_numpy(dtype=object)
    pred = frame["prediction_name"].to_numpy(dtype=object)

    normal = gt == "normal"
    anomaly = ~normal

    accepted_anomaly = (
        anomaly
        & (pred != "review")
    )

    correct_anomaly = (
        anomaly
        & (pred == gt)
    )

    accepted_error = (
        anomaly
        & (pred != "review")
        & (pred != gt)
    )

    normal_false_alarm = (
        normal
        & (pred != "review")
    )

    combined_correct = np.where(
        normal,
        pred == "review",
        pred == gt,
    )

    output = {
        "anomaly_coverage": float(
            accepted_anomaly[anomaly].mean()
        ),
        "selective_accuracy": (
            float(
                correct_anomaly.sum()
                / accepted_anomaly.sum()
            )
            if accepted_anomaly.sum() > 0
            else math.nan
        ),
        "accepted_errors": int(
            accepted_error.sum()
        ),
        "normal_fpr": float(
            normal_false_alarm[normal].mean()
        ),
        "combined_accuracy": float(
            combined_correct.mean()
        ),
    }

    for cls in CLASSES:
        mask = gt == cls

        output[f"{cls}_recall"] = float(
            (pred[mask] == cls).mean()
        )

    output["macro_recall"] = float(
        np.mean(
            [
                output["broken_recall"],
                output["foreign_recall"],
                output["bird_recall"],
            ]
        )
    )

    return output


def make_metric_tables(all_rows):
    per_seed_rows = []

    for variant in VARIANTS:
        vid = variant["id"]

        for seed in SEEDS:
            sub = all_rows[
                (all_rows["variant_id"] == vid)
                & (all_rows["seed"] == seed)
            ]

            row = {
                "variant_id": vid,
                "variant_name": variant["name"],
                "seed": seed,
                "newly_computed": variant["newly_computed"],
            }

            row.update(
                calculate_metrics(sub)
            )

            per_seed_rows.append(row)

    per_seed = pd.DataFrame(
        per_seed_rows
    )

    metric_cols = [
        "anomaly_coverage",
        "selective_accuracy",
        "accepted_errors",
        "broken_recall",
        "foreign_recall",
        "bird_recall",
        "macro_recall",
        "normal_fpr",
        "combined_accuracy",
    ]

    summary_rows = []

    for variant in VARIANTS:
        vid = variant["id"]

        group = per_seed[
            per_seed["variant_id"] == vid
        ]

        row = {
            "variant_id": vid,
            "variant_name": variant["name"],
            "seg_hn": variant["seg_hn"],
            "det_hn": variant["det_hn"],
            "class_gate": variant["class_gate"],
            "selective_decision": variant["selective_decision"],
            "newly_computed": variant["newly_computed"],
        }

        for col in metric_cols:
            row[f"{col}_mean"] = float(
                group[col].mean()
            )

            row[f"{col}_std"] = float(
                group[col].std(ddof=1)
            )

        summary_rows.append(row)

    return (
        per_seed,
        pd.DataFrame(summary_rows),
    )


def add_indicators(frame):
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
        normal
        & accepted
    ).astype(float)

    for cls in CLASSES:
        x[f"{cls}_correct"] = (
            (gt == cls)
            & (pred == cls)
        ).astype(float)

    return x


def bootstrap_ci(values, rng):
    values = np.asarray(
        values,
        dtype=float,
    )

    n = len(values)

    if n == 0:
        return math.nan, math.nan

    means = np.empty(
        BOOT_N,
        dtype=float,
    )

    done = 0

    while done < BOOT_N:
        k = min(
            2000,
            BOOT_N - done,
        )

        indices = rng.integers(
            0,
            n,
            size=(k, n),
        )

        means[done : done + k] = (
            values[indices].mean(axis=1)
        )

        done += k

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


def signflip_p(values, rng):
    values = np.asarray(
        values,
        dtype=float,
    )

    if len(values) == 0:
        return math.nan

    observed = abs(
        float(
            values.mean()
        )
    )

    exceed = 0
    done = 0

    while done < SIGN_N:
        k = min(
            2000,
            SIGN_N - done,
        )

        signs = rng.choice(
            [-1.0, 1.0],
            size=(k, len(values)),
        )

        stats = np.abs(
            (
                signs
                * values
            ).mean(axis=1)
        )

        exceed += int(
            (
                stats
                >= observed
                - 1e-15
            ).sum()
        )

        done += k

    return float(
        (exceed + 1)
        / (SIGN_N + 1)
    )


def paired_module_statistics(all_rows):
    indicators = add_indicators(
        all_rows
    )

    rng = np.random.default_rng(
        RNG_SEED
    )

    metric_specs = [
        (
            "combined_accuracy",
            {"normal", "broken", "foreign", "bird"},
            "combined_correct",
        ),
        (
            "anomaly_coverage",
            {"broken", "foreign", "bird"},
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
            {"broken", "foreign", "bird"},
            "accepted_error",
        ),
    ]

    rows = []

    for effect in MODULE_EFFECTS:
        source = effect["source"]
        reference = effect["reference"]

        for (
            metric,
            classes,
            value_col,
        ) in metric_specs:

            source_values = (
                indicators[
                    (indicators["variant_id"] == source)
                    & (indicators["gt_name"].isin(classes))
                ]
                .groupby("image_key")[value_col]
                .mean()
            )

            reference_values = (
                indicators[
                    (indicators["variant_id"] == reference)
                    & (indicators["gt_name"].isin(classes))
                ]
                .groupby("image_key")[value_col]
                .mean()
            )

            paired = pd.concat(
                [
                    source_values.rename("source"),
                    reference_values.rename("reference"),
                ],
                axis=1,
                join="inner",
            ).dropna()

            delta = (
                paired["source"]
                - paired["reference"]
            ).to_numpy(dtype=float)

            ci_low, ci_high = bootstrap_ci(
                delta,
                rng,
            )

            p_value = signflip_p(
                delta,
                rng,
            )

            rows.append(
                {
                    "effect": effect["effect"],
                    "source_variant": source,
                    "reference_variant": reference,
                    "metric": metric,
                    "n_image_clusters": len(delta),
                    "source_mean": float(
                        paired["source"].mean()
                    ),
                    "reference_mean": float(
                        paired["reference"].mean()
                    ),
                    "mean_delta": float(
                        delta.mean()
                    ),
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "signflip_p": p_value,
                }
            )

    return pd.DataFrame(rows)


def format_paper_table(summary):
    rows = []

    for _, row in summary.iterrows():

        def pct(metric):
            return (
                f"{100.0 * row[metric + '_mean']:.2f}"
                f"±"
                f"{100.0 * row[metric + '_std']:.2f}"
            )

        rows.append(
            {
                "Configuration": row["variant_name"],
                "Seg-HN": (
                    "✓"
                    if int(row["seg_hn"])
                    else "×"
                ),
                "Det-HN": (
                    "✓"
                    if int(row["det_hn"])
                    else "×"
                ),
                "Class Gate": (
                    "✓"
                    if int(row["class_gate"])
                    else "×"
                ),
                "Selective": (
                    "✓"
                    if int(row["selective_decision"])
                    else "×"
                ),
                "Coverage (%)": pct(
                    "anomaly_coverage"
                ),
                "Selective Accuracy (%)": pct(
                    "selective_accuracy"
                ),
                "Accepted Errors": (
                    f"{row['accepted_errors_mean']:.2f}"
                    f"±"
                    f"{row['accepted_errors_std']:.2f}"
                ),
                "Broken Recall (%)": pct(
                    "broken_recall"
                ),
                "Foreign Recall (%)": pct(
                    "foreign_recall"
                ),
                "Bird Recall (%)": pct(
                    "bird_recall"
                ),
                "Normal FPR (%)": pct(
                    "normal_fpr"
                ),
                "Combined Accuracy (%)": pct(
                    "combined_accuracy"
                ),
            }
        )

    return pd.DataFrame(rows)


def locked_result_audit(summary):
    # Locked formal matched Stage9B-2B results.
    # These four configurations must reproduce previous numbers.
    expected = {
        "C2": {
            "anomaly_coverage_mean": 0.9070,
            "selective_accuracy_mean": 0.9787,
            "accepted_errors_mean": 1.667,
            "broken_recall_mean": 0.8927,
            "foreign_recall_mean": 0.8444,
            "bird_recall_mean": 0.9167,
            "normal_fpr_mean": 0.0841,
            "combined_accuracy_mean": 0.9038,
        },
        "C3": {
            "anomaly_coverage_mean": 0.9109,
            "selective_accuracy_mean": 0.9872,
            "accepted_errors_mean": 1.000,
            "broken_recall_mean": 0.9040,
            "foreign_recall_mean": 0.8444,
            "bird_recall_mean": 0.9444,
            "normal_fpr_mean": 0.0232,
            "combined_accuracy_mean": 0.9436,
        },
        "C6": {
            "anomaly_coverage_mean": 0.9070,
            "selective_accuracy_mean": 0.9829,
            "accepted_errors_mean": 1.333,
            "broken_recall_mean": 0.8927,
            "foreign_recall_mean": 0.8667,
            "bird_recall_mean": 0.9167,
            "normal_fpr_mean": 0.0928,
            "combined_accuracy_mean": 0.9005,
        },
        "C7": {
            "anomaly_coverage_mean": 0.9070,
            "selective_accuracy_mean": 0.9915,
            "accepted_errors_mean": 0.667,
            "broken_recall_mean": 0.9040,
            "foreign_recall_mean": 0.8667,
            "bird_recall_mean": 0.9167,
            "normal_fpr_mean": 0.0319,
            "combined_accuracy_mean": 0.9386,
        },
    }

    warnings = []

    for variant_id, targets in expected.items():
        matched = summary[
            summary["variant_id"] == variant_id
        ]

        if len(matched) != 1:
            warnings.append(
                f"{variant_id}: summary row missing or duplicated"
            )
            continue

        row = matched.iloc[0]

        for metric, locked_value in targets.items():
            actual = float(
                row[metric]
            )

            # Allow only small rounding/reconstruction tolerance.
            tolerance = (
                0.0025
                if metric != "accepted_errors_mean"
                else 0.02
            )

            if abs(
                actual
                - locked_value
            ) > tolerance:
                warnings.append(
                    f"{variant_id} {metric}: "
                    f"actual={actual:.6f}, "
                    f"locked={locked_value:.6f}, "
                    f"delta={actual - locked_value:+.6f}"
                )

    return warnings


def main():
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 120)
    print(
        "Stage11D8-V3 | FINAL 8-ROW MATCHED FULL-COMPONENT ABLATION"
    )
    print(
        "NO TRAINING | NO GPU INFERENCE | NO THRESHOLD RETUNING"
    )
    print(
        "Reuse Stage9B-2B matched baseline caches + Stage7C HN caches"
    )
    print(
        f"Formal thresholds: Broken={TAU_B:.2f}, "
        f"Foreign={TAU_F:.2f}, Bird={TAU_N:.2f}"
    )
    print(
        f"Global-gate ablation threshold: {GLOBAL_TAU:.2f}"
    )
    print("=" * 120)

    fixed = load_fixed201()

    score_frames = [
        load_existing_seed_scores(
            fixed,
            seed,
        )
        for seed in SEEDS
    ]

    scores = pd.concat(
        score_frames,
        ignore_index=True,
    )

    scores.to_csv(
        OUT
        / "reused_branch_scores_all_seeds.csv",
        index=False,
        encoding="utf-8-sig",
    )

    all_rows = build_all_variants(
        scores
    )

    all_rows.to_csv(
        OUT
        / "all_8_variants_fixed201_per_image.csv",
        index=False,
        encoding="utf-8-sig",
    )

    per_seed, summary = make_metric_tables(
        all_rows
    )

    per_seed.to_csv(
        OUT
        / "8row_ablation_metrics_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary.to_csv(
        OUT
        / "8row_ablation_metrics_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    paper = format_paper_table(
        summary
    )

    paper.to_csv(
        OUT
        / "paper_final_8row_ablation_table.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Only newly supplemented rows.
    new_ids = {
        variant["id"]
        for variant in VARIANTS
        if variant["newly_computed"]
    }

    summary[
        summary["variant_id"].isin(
            new_ids
        )
    ].to_csv(
        OUT
        / "newly_supplemented_rows_only.csv",
        index=False,
        encoding="utf-8-sig",
    )

    statistics = paired_module_statistics(
        all_rows
    )

    statistics.to_csv(
        OUT
        / "paired_module_effect_statistics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    audit_warnings = locked_result_audit(
        summary
    )

    metadata = {
        "experiment": (
            "Final 8-row matched full-component ablation"
        ),
        "training_performed": False,
        "gpu_inference_performed": False,
        "threshold_retuning_performed": False,
        "fixed_test_set_size": 201,
        "seeds": SEEDS,
        "baseline_cache_root": str(
            SRC / "baseline_score_cache"
        ),
        "hn_cache_root": str(
            HN_ROOT
        ),
        "formal_class_thresholds": {
            "broken": TAU_B,
            "foreign": TAU_F,
            "bird": TAU_N,
        },
        "global_threshold_ablation": GLOBAL_TAU,
        "newly_supplemented_variants": sorted(
            new_ids
        ),
        "variants": VARIANTS,
        "module_effects": MODULE_EFFECTS,
        "locked_result_audit_warnings": audit_warnings,
    }

    (
        OUT
        / "stage11d8_v3_metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 120)
    print(
        "FINAL 8-ROW FULL COMPONENT ABLATION TABLE"
    )
    print("=" * 120)

    print(
        paper.to_string(
            index=False
        )
    )

    print("\n" + "=" * 120)
    print(
        "NEWLY SUPPLEMENTED ROWS"
    )
    print("=" * 120)

    print(
        paper[
            paper["Configuration"].isin(
                [
                    "Basic",
                    "+ Class Gate",
                    "Proposed w/o Class Gate",
                    "Proposed w/o Selective",
                ]
            )
        ].to_string(
            index=False
        )
    )

    print("\n" + "=" * 120)
    print(
        "KEY PAIRED MODULE EFFECTS"
    )
    print("=" * 120)

    key_metrics = statistics[
        statistics["metric"].isin(
            [
                "combined_accuracy",
                "anomaly_coverage",
                "broken_recall",
                "normal_fpr",
                "accepted_error_rate",
            ]
        )
    ]

    print(
        key_metrics.to_string(
            index=False
        )
    )

    print("\n" + "=" * 120)
    print(
        "LOCKED MATCHED RESULT REPRODUCTION AUDIT"
    )
    print("=" * 120)

    if audit_warnings:
        for warning in audit_warnings:
            print(
                "[WARNING]",
                warning,
            )
    else:
        print(
            "PASS: C2/C3/C6/C7 reproduce the locked matched "
            "Stage9B-2B results within tolerance."
        )

    print("\nOutput directory:")
    print(OUT)


if __name__ == "__main__":
    main()
