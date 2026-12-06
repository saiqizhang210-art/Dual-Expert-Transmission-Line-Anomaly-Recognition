from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


VERSION = "stage11d6_final_paired_system_comparison_v1_20260819"

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

OUT = RUNS / "stage11d6_final_paired_system_comparison"

A4_ROOT = RUNS / "stage9b2b_matched_seed_system_ablation_evaluation_v2"
Y8_ROOT = RUNS / "stage11d1e_fully_trained_unified_baselines"
Y11_ROOT = RUNS / "stage11d5c_yolo11m_180ep_clean_rerun"
RTD_ROOT = RUNS / "stage11d5b_v2_stable_fully_trained_rtdetr_l"

SEEDS = [42, 43, 44]

TAU_B = 0.30
TAU_F = 0.25
TAU_N = 0.25

BOOT_N = 20000
SIGNFLIP_MC_N = 50000
RNG_SEED = 20260819

METHOD_ORDER = [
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


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def norm_name(x: object) -> str:
    s = str(x).strip().lower().replace("-", "_").replace(" ", "_")
    if "broken" in s:
        return "broken"
    if "foreign" in s:
        return "foreign"
    if "bird" in s or "nest" in s:
        return "bird"
    if "normal" in s:
        return "normal"
    if "review" in s or "reject" in s:
        return "review"
    return s


def winner(sb: float, sf: float, sn: float) -> str:
    eligible: list[tuple[str, float]] = []
    if sb >= TAU_B:
        eligible.append(("broken", sb))
    if sf >= TAU_F:
        eligible.append(("foreign", sf))
    if sn >= TAU_N:
        eligible.append(("bird", sn))
    return max(eligible, key=lambda z: z[1])[0] if eligible else "review"


def image_key_from_series(frame: pd.DataFrame) -> pd.Series:
    if "image" in frame.columns:
        key = frame["image"].astype(str).map(lambda x: Path(x).name)
    elif "image_path" in frame.columns:
        key = frame["image_path"].astype(str).map(lambda x: Path(x).name)
    else:
        raise RuntimeError("No image/image_path column found.")
    return key


def canonicalize_prediction_frame(
    frame: pd.DataFrame,
    method: str,
    seed: int,
) -> pd.DataFrame:
    out = frame.copy()

    if "seed" not in out.columns:
        out["seed"] = seed

    out["seed"] = pd.to_numeric(out["seed"], errors="coerce").astype("Int64")
    out = out[out["seed"] == seed].copy()

    if "gt_name" not in out.columns:
        raise RuntimeError(f"{method} seed={seed}: gt_name missing")

    out["gt_name"] = out["gt_name"].map(norm_name)

    if "prediction_name" in out.columns:
        out["prediction_name"] = out["prediction_name"].map(norm_name)
    elif "prediction" in out.columns:
        out["prediction_name"] = out["prediction"].map(norm_name)
    else:
        score_aliases = {
            "score_broken": ["score_broken", "broken_score"],
            "score_foreign": ["score_foreign", "foreign_score"],
            "score_bird": ["score_bird", "bird_score"],
        }
        resolved = {}
        for dest, aliases in score_aliases.items():
            src = next((c for c in aliases if c in out.columns), None)
            if src is None:
                raise RuntimeError(
                    f"{method} seed={seed}: no prediction column and score column missing for {dest}"
                )
            resolved[dest] = src

        out["prediction_name"] = [
            winner(float(sb), float(sf), float(sn))
            for sb, sf, sn in zip(
                pd.to_numeric(out[resolved["score_broken"]], errors="coerce").fillna(0.0),
                pd.to_numeric(out[resolved["score_foreign"]], errors="coerce").fillna(0.0),
                pd.to_numeric(out[resolved["score_bird"]], errors="coerce").fillna(0.0),
            )
        ]

    out["image_key"] = image_key_from_series(out)

    keep = ["seed", "image_key", "gt_name", "prediction_name"]
    if "image_path" in out.columns:
        keep.append("image_path")

    out = out[keep].copy()
    out["method"] = method

    if len(out) != 201:
        raise RuntimeError(f"{method} seed={seed}: expected 201 rows, got {len(out)}")

    if out["image_key"].nunique() != 201:
        dup = out["image_key"][out["image_key"].duplicated(keep=False)].tolist()[:10]
        raise RuntimeError(
            f"{method} seed={seed}: image basename not unique; examples={dup}"
        )

    counts = out["gt_name"].value_counts().to_dict()
    expected = {"normal": 115, "broken": 59, "foreign": 15, "bird": 12}
    for k, v in expected.items():
        if int(counts.get(k, 0)) != v:
            raise RuntimeError(
                f"{method} seed={seed}: GT count mismatch for {k}: "
                f"{counts.get(k, 0)} != {v}; counts={counts}"
            )

    return out


def find_a4_source() -> Path:
    require(A4_ROOT)

    candidates: list[tuple[int, int, Path]] = []
    for p in A4_ROOT.rglob("*.csv"):
        try:
            probe = pd.read_csv(p, nrows=5)
        except Exception:
            continue

        cols = set(probe.columns)
        if not {"seed", "gt_name"}.issubset(cols):
            continue
        if not ({"prediction_name", "prediction"} & cols):
            continue
        if not ({"variant_id", "variant_name"} & cols):
            continue

        try:
            nrows = sum(1 for _ in open(p, "rb")) - 1
        except Exception:
            nrows = 0

        score = 0
        lname = p.name.lower()
        if "all" in lname:
            score += 3
        if "prediction" in lname:
            score += 3
        if "case" in lname:
            score -= 4
        if "false" in lname:
            score -= 4
        score += min(nrows // 500, 10)
        candidates.append((score, nrows, p))

    if not candidates:
        raise FileNotFoundError(
            f"Could not auto-discover A4 per-image prediction CSV under {A4_ROOT}"
        )

    candidates.sort(reverse=True, key=lambda x: (x[0], x[1]))
    return candidates[0][2]


def select_a4_rows(frame: pd.DataFrame) -> pd.DataFrame:
    masks = []

    if "variant_id" in frame.columns:
        sid = frame["variant_id"].astype(str).str.strip().str.upper()
        masks.extend([sid.eq("A4"), sid.eq("4")])

    if "variant_name" in frame.columns:
        sname = frame["variant_name"].astype(str).str.upper()
        masks.append(sname.str.contains(r"(^|[^A-Z0-9])A4([^A-Z0-9]|$)", regex=True))

    for mask in masks:
        subset = frame[mask].copy()
        if len(subset) == 603 and subset["seed"].nunique() == 3:
            return subset

    for col in ["variant_id", "variant_name"]:
        if col not in frame.columns:
            continue
        for val, group in frame.groupby(col, dropna=False):
            if len(group) == 603 and group["seed"].nunique() == 3:
                sval = str(val).upper().strip()
                if sval == "A4" or sval == "4" or "A4" in sval:
                    return group.copy()

    raise RuntimeError(
        "A4 rows were not uniquely identified. "
        "Expected 603 rows = 201 images × 3 seeds."
    )


def load_a4() -> pd.DataFrame:
    src = find_a4_source()
    print("A4 source:", src)
    raw = pd.read_csv(src)
    raw = select_a4_rows(raw)
    frames = [
        canonicalize_prediction_frame(raw, "Proposed-A4", seed)
        for seed in SEEDS
    ]
    return pd.concat(frames, ignore_index=True)


def candidate_y8_cache(seed: int) -> Path:
    preferred = [
        Y8_ROOT / "fixed201_cache" / "FullyTrained-YOLOv8m" / f"seed_{seed}.csv",
        Y8_ROOT / "fixed201_cache" / "FullyTrained_YOLOv8m" / f"seed_{seed}.csv",
    ]
    for p in preferred:
        if p.is_file():
            return p

    candidates = []
    for p in Y8_ROOT.rglob("*.csv"):
        if f"seed_{seed}" not in p.name and f"seed{seed}" not in p.name:
            continue
        try:
            cols = set(pd.read_csv(p, nrows=2).columns)
        except Exception:
            continue
        if "gt_name" in cols and (
            "prediction_name" in cols
            or "score_broken" in cols
            or "broken_score" in cols
        ):
            candidates.append(p)

    if not candidates:
        raise FileNotFoundError(f"Fully-YOLOv8m fixed201 cache not found for seed {seed}")

    candidates.sort(key=lambda p: ("fixed201" not in str(p).lower(), len(str(p))))
    return candidates[0]


def load_y8() -> pd.DataFrame:
    frames = []
    for seed in SEEDS:
        p = candidate_y8_cache(seed)
        print(f"Fully-YOLOv8m seed={seed} source:", p)
        frames.append(
            canonicalize_prediction_frame(pd.read_csv(p), "Fully-YOLOv8m", seed)
        )
    return pd.concat(frames, ignore_index=True)


def score_cache(root: Path, seed: int) -> Path:
    preferred = root / "evaluation" / f"fixed201_scores_seed{seed}.csv"
    if preferred.is_file():
        return preferred

    candidates = []
    for p in root.rglob("*.csv"):
        compact_name = p.name.replace("_", "")
        if f"seed{seed}" not in compact_name:
            continue
        try:
            cols = set(pd.read_csv(p, nrows=2).columns)
        except Exception:
            continue
        if "gt_name" in cols and (
            {"score_broken", "score_foreign", "score_bird"}.issubset(cols)
            or {"broken_score", "foreign_score", "bird_score"}.issubset(cols)
        ):
            candidates.append(p)

    if not candidates:
        raise FileNotFoundError(f"fixed201 score cache not found: root={root}, seed={seed}")

    candidates.sort(key=lambda p: ("fixed201" not in p.name.lower(), len(str(p))))
    return candidates[0]


def load_score_method(root: Path, method: str) -> pd.DataFrame:
    frames = []
    for seed in SEEDS:
        p = score_cache(root, seed)
        print(f"{method} seed={seed} source:", p)
        frames.append(canonicalize_prediction_frame(pd.read_csv(p), method, seed))
    return pd.concat(frames, ignore_index=True)


def system_metrics(frame: pd.DataFrame) -> dict[str, float]:
    gt = frame["gt_name"].to_numpy(dtype=object)
    pred = frame["prediction_name"].to_numpy(dtype=object)

    normal = gt == "normal"
    anomaly = ~normal
    accepted = anomaly & (pred != "review")
    anomaly_correct = anomaly & (pred == gt)
    accepted_correct = accepted & (pred == gt)
    accepted_error = accepted & (pred != gt)

    out: dict[str, float] = {
        "anomaly_coverage": float(accepted[anomaly].mean()),
        "selective_accuracy": (
            float(accepted_correct.sum() / accepted.sum())
            if accepted.sum() else math.nan
        ),
        "accepted_errors": float(accepted_error.sum()),
        "normal_fpr": float((pred[normal] != "review").mean()),
        "combined_automatic_accuracy": float(
            np.mean(np.where(normal, pred == "review", pred == gt))
        ),
    }

    recalls = []
    for cls in ["broken", "foreign", "bird"]:
        m = gt == cls
        r = float((pred[m] == cls).mean())
        out[f"{cls}_recall"] = r
        recalls.append(r)

    out["macro_recall"] = float(np.mean(recalls))
    return out


def add_row_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame.copy()
    gt = x["gt_name"].to_numpy(dtype=object)
    pred = x["prediction_name"].to_numpy(dtype=object)

    normal = gt == "normal"
    anomaly = ~normal
    accepted = pred != "review"

    x["combined_correct"] = np.where(normal, pred == "review", pred == gt).astype(float)
    x["anomaly_accepted"] = (anomaly & accepted).astype(float)
    x["accepted_error"] = (anomaly & accepted & (pred != gt)).astype(float)
    x["normal_false_alarm"] = (normal & accepted).astype(float)

    for cls in ["broken", "foreign", "bird"]:
        x[f"{cls}_correct"] = ((gt == cls) & (pred == cls)).astype(float)

    return x


def mean_std_table(all_rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_seed = []
    for method in METHOD_ORDER:
        mdf = all_rows[all_rows["method"] == method]
        for seed in SEEDS:
            sdf = mdf[mdf["seed"] == seed]
            row = {"method": method, "seed": seed}
            row.update(system_metrics(sdf))
            per_seed.append(row)

    per_seed_df = pd.DataFrame(per_seed)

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

    summary_rows = []
    for method in METHOD_ORDER:
        g = per_seed_df[per_seed_df["method"] == method]
        row = {"method": method, "n": len(g)}
        for metric in metrics:
            row[f"{metric}_mean"] = float(g[metric].mean())
            row[f"{metric}_std"] = float(g[metric].std(ddof=1))
        summary_rows.append(row)

    return per_seed_df, pd.DataFrame(summary_rows)


def cluster_delta(
    a: pd.DataFrame,
    b: pd.DataFrame,
    subset_gt: Iterable[str],
    value_col: str,
) -> pd.Series:
    subset_gt = set(subset_gt)
    aa = a[a["gt_name"].isin(subset_gt)].copy()
    bb = b[b["gt_name"].isin(subset_gt)].copy()

    ga = aa.groupby("image_key", as_index=True)[value_col].mean()
    gb = bb.groupby("image_key", as_index=True)[value_col].mean()

    joined = pd.concat([ga.rename("a"), gb.rename("b")], axis=1, join="inner").dropna()
    return joined["a"] - joined["b"]


def bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    n = len(values)
    means = np.empty(BOOT_N, dtype=float)
    chunk = 2000
    start = 0
    while start < BOOT_N:
        k = min(chunk, BOOT_N - start)
        idx = rng.integers(0, n, size=(k, n))
        means[start:start + k] = values[idx].mean(axis=1)
        start += k
    return (
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    )


def signflip_p(values: np.ndarray, rng: np.random.Generator) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    obs = abs(float(values.mean()))

    if n <= 18:
        total = 1 << n
        ge = 0
        for mask in range(total):
            signs = np.ones(n, dtype=float)
            for j in range(n):
                if (mask >> j) & 1:
                    signs[j] = -1.0
            if abs(float(np.mean(values * signs))) >= obs - 1e-15:
                ge += 1
        return float(ge / total)

    ge = 0
    done = 0
    chunk = 2000
    while done < SIGNFLIP_MC_N:
        k = min(chunk, SIGNFLIP_MC_N - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(k, n))
        stats = np.abs((signs * values).mean(axis=1))
        ge += int(np.sum(stats >= obs - 1e-15))
        done += k
    return float((ge + 1) / (SIGNFLIP_MC_N + 1))


def exact_mcnemar_p(n10: int, n01: int) -> float:
    n = int(n10 + n01)
    if n == 0:
        return 1.0
    k = min(int(n10), int(n01))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * tail))


def paired_stats(all_ind: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    a4 = all_ind[all_ind["method"] == "Proposed-A4"].copy()

    specs = [
        ("combined_accuracy", {"normal", "broken", "foreign", "bird"}, "combined_correct"),
        ("anomaly_coverage", {"broken", "foreign", "bird"}, "anomaly_accepted"),
        ("broken_recall", {"broken"}, "broken_correct"),
        ("foreign_recall", {"foreign"}, "foreign_correct"),
        ("bird_recall", {"bird"}, "bird_correct"),
        ("normal_fpr", {"normal"}, "normal_false_alarm"),
        ("accepted_error_rate", {"broken", "foreign", "bird"}, "accepted_error"),
    ]

    rng = np.random.default_rng(RNG_SEED)
    rows = []
    mcnemar_rows = []

    for baseline in BASELINES:
        base = all_ind[all_ind["method"] == baseline].copy()

        for seed in SEEDS:
            akeys = set(a4.loc[a4["seed"] == seed, "image_key"])
            bkeys = set(base.loc[base["seed"] == seed, "image_key"])
            if akeys != bkeys:
                raise RuntimeError(
                    f"Pairing mismatch: Proposed-A4 vs {baseline}, seed={seed}; "
                    f"A4-only={len(akeys-bkeys)}, baseline-only={len(bkeys-akeys)}"
                )

        for metric, classes, value_col in specs:
            delta = cluster_delta(a4, base, classes, value_col)
            values = delta.to_numpy(dtype=float)
            ci_lo, ci_hi = bootstrap_mean_ci(values, rng)
            p = signflip_p(values, rng)

            a_mean = (
                a4[a4["gt_name"].isin(classes)]
                .groupby("image_key")[value_col].mean().mean()
            )
            b_mean = (
                base[base["gt_name"].isin(classes)]
                .groupby("image_key")[value_col].mean().mean()
            )

            rows.append(
                {
                    "comparison": f"Proposed-A4 - {baseline}",
                    "baseline": baseline,
                    "metric": metric,
                    "n_image_clusters": int(len(delta)),
                    "proposed_mean": float(a_mean),
                    "baseline_mean": float(b_mean),
                    "mean_delta": float(values.mean()),
                    "ci95_low": ci_lo,
                    "ci95_high": ci_hi,
                    "signflip_p": p,
                    "mean_delta_in_error_count": (
                        float(values.mean() * 86.0)
                        if metric == "accepted_error_rate"
                        else math.nan
                    ),
                }
            )

        for seed in SEEDS:
            aa = (
                a4[a4["seed"] == seed]
                .set_index("image_key")["combined_correct"].astype(int)
            )
            bb = (
                base[base["seed"] == seed]
                .set_index("image_key")["combined_correct"].astype(int)
            )
            joined = pd.concat([aa.rename("a"), bb.rename("b")], axis=1).dropna()

            a_only = int(((joined["a"] == 1) & (joined["b"] == 0)).sum())
            b_only = int(((joined["a"] == 0) & (joined["b"] == 1)).sum())

            mcnemar_rows.append(
                {
                    "comparison": f"Proposed-A4 vs {baseline}",
                    "seed": seed,
                    "n_images": int(len(joined)),
                    "proposed_only_correct": a_only,
                    "baseline_only_correct": b_only,
                    "exact_mcnemar_p": exact_mcnemar_p(a_only, b_only),
                }
            )

    return pd.DataFrame(rows), pd.DataFrame(mcnemar_rows)


def selective_accuracy_cluster_bootstrap(all_rows: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED + 17)
    a4 = all_rows[all_rows["method"] == "Proposed-A4"].copy()
    out_rows = []

    for baseline in BASELINES:
        base = all_rows[all_rows["method"] == baseline].copy()

        keys = sorted(
            set(a4.loc[a4["gt_name"] != "normal", "image_key"])
            & set(base.loc[base["gt_name"] != "normal", "image_key"])
        )
        if len(keys) != 86:
            raise RuntimeError(
                f"Selective-accuracy bootstrap expected 86 anomaly clusters, got {len(keys)}"
            )

        def selacc_for(frame: pd.DataFrame, sampled_keys: list[str]) -> float:
            z = pd.concat(
                [frame[frame["image_key"] == k] for k in sampled_keys],
                ignore_index=True,
            )
            gt = z["gt_name"].to_numpy(dtype=object)
            pred = z["prediction_name"].to_numpy(dtype=object)
            accepted = pred != "review"
            return float(np.mean(pred[accepted] == gt[accepted])) if accepted.any() else math.nan

        point_a = system_metrics(a4[a4["gt_name"] != "normal"])["selective_accuracy"]
        point_b = system_metrics(base[base["gt_name"] != "normal"])["selective_accuracy"]

        boot = np.empty(BOOT_N, dtype=float)
        for i in range(BOOT_N):
            idx = rng.integers(0, len(keys), size=len(keys))
            sampled = [keys[j] for j in idx]
            boot[i] = selacc_for(a4, sampled) - selacc_for(base, sampled)

        boot = boot[np.isfinite(boot)]

        out_rows.append(
            {
                "comparison": f"Proposed-A4 - {baseline}",
                "metric": "selective_accuracy",
                "n_image_clusters": 86,
                "proposed_mean": point_a,
                "baseline_mean": point_b,
                "mean_delta": point_a - point_b,
                "ci95_low": float(np.quantile(boot, 0.025)),
                "ci95_high": float(np.quantile(boot, 0.975)),
                "signflip_p": math.nan,
                "note": "cluster bootstrap CI; no sign-flip p for conditional ratio",
            }
        )

    return pd.DataFrame(out_rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 112)
    print("Stage11D6 | Final Paired System Comparison")
    print("No training. No threshold retuning.")
    print("Fixed thresholds: Broken=0.30, Foreign=0.25, Bird=0.25")
    print("Methods:", METHOD_ORDER)
    print("=" * 112)

    frames = [
        load_a4(),
        load_y8(),
        load_score_method(Y11_ROOT, "YOLO11m-180"),
        load_score_method(RTD_ROOT, "RTDETR-L-120"),
    ]

    all_rows = pd.concat(frames, ignore_index=True)
    all_rows = all_rows.sort_values(
        ["method", "seed", "image_key"]
    ).reset_index(drop=True)

    gt_ref = (
        all_rows[all_rows["method"] == "Proposed-A4"]
        .groupby("image_key")["gt_name"].first().sort_index()
    )
    for method in METHOD_ORDER[1:]:
        gt_m = (
            all_rows[all_rows["method"] == method]
            .groupby("image_key")["gt_name"].first().sort_index()
        )
        if not gt_ref.equals(gt_m):
            raise RuntimeError(f"GT alignment mismatch: Proposed-A4 vs {method}")

    all_rows.to_csv(
        OUT / "all_methods_fixed201_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    per_seed, summary = mean_std_table(all_rows)

    per_seed.to_csv(
        OUT / "system_metrics_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary.to_csv(
        OUT / "system_metrics_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    paired, mcnemar = paired_stats(add_row_indicators(all_rows))
    sel_boot = selective_accuracy_cluster_bootstrap(all_rows)

    paired.to_csv(
        OUT / "paired_image_cluster_statistics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    mcnemar.to_csv(
        OUT / "paired_mcnemar_combined_per_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )
    sel_boot.to_csv(
        OUT / "paired_selective_accuracy_bootstrap.csv",
        index=False,
        encoding="utf-8-sig",
    )

    compact = summary[
        [
            "method",
            "anomaly_coverage_mean",
            "anomaly_coverage_std",
            "selective_accuracy_mean",
            "selective_accuracy_std",
            "accepted_errors_mean",
            "accepted_errors_std",
            "broken_recall_mean",
            "broken_recall_std",
            "foreign_recall_mean",
            "foreign_recall_std",
            "bird_recall_mean",
            "bird_recall_std",
            "normal_fpr_mean",
            "normal_fpr_std",
            "combined_automatic_accuracy_mean",
            "combined_automatic_accuracy_std",
        ]
    ].copy()

    compact.to_csv(
        OUT / "paper_main_system_table.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 112)
    print("FINAL SYSTEM METRICS MEAN / STD")
    print("=" * 112)
    print(summary.to_string(index=False))

    print("\n" + "=" * 112)
    print("PAIRED IMAGE-CLUSTER STATISTICS")
    print("=" * 112)
    print(
        paired[
            [
                "comparison",
                "metric",
                "n_image_clusters",
                "proposed_mean",
                "baseline_mean",
                "mean_delta",
                "ci95_low",
                "ci95_high",
                "signflip_p",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 112)
    print("SELECTIVE ACCURACY CLUSTER BOOTSTRAP")
    print("=" * 112)
    print(sel_boot.to_string(index=False))

    print("\n" + "=" * 112)
    print("MCNEMAR ON COMBINED CORRECTNESS, PER SEED")
    print("=" * 112)
    print(mcnemar.to_string(index=False))

    print("\nResults:", OUT)


if __name__ == "__main__":
    main()
