from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO


VERSION = "stage11c2_v1_20260809"

ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

STAGE9B2B = RUNS / "stage9b2b_matched_seed_system_ablation_evaluation_v2"
STAGE11A2 = RUNS / "stage11a2_reinference_risk_coverage"
STAGE11B1 = RUNS / "stage11b1_unified_3class_detector_baseline"
STAGE11B2 = RUNS / "stage11b2_paired_statistics_and_efficiency"

PAIRED = STAGE11B2 / "paired_a4_vs_unified_per_image.csv"
A4_SCORES = STAGE11A2 / "base_policy_per_image_predictions.csv"
UNIFIED_SCORES = STAGE11B1 / "unified_fixed201_per_image_predictions.csv"
WEIGHTS = STAGE9B2B / "matched_seed_weight_manifest.csv"

OUT = RUNS / "stage11c2_representative_case_visualization"

SEED = int(os.getenv("CASE_SEED", "44"))
DEVICE = os.getenv("DEVICE", "0")

TAU_B = float(os.getenv("TAU_B", "0.30"))
TAU_F = float(os.getenv("TAU_F", "0.25"))
TAU_N = float(os.getenv("TAU_N", "0.25"))

SEG_IMGSZ = int(os.getenv("SEG_IMGSZ", "640"))
DET_IMGSZ = int(os.getenv("DET_IMGSZ", "960"))
UNIFIED_IMGSZ = int(os.getenv("UNIFIED_IMGSZ", "960"))

MAX_BROKEN_A4_WIN = int(os.getenv("MAX_BROKEN_A4_WIN", "4"))
MAX_NORMAL_A4_WIN = int(os.getenv("MAX_NORMAL_A4_WIN", "3"))
MAX_UNIFIED_WIN = int(os.getenv("MAX_UNIFIED_WIN", "2"))
MAX_BOTH_CORRECT = int(os.getenv("MAX_BOTH_CORRECT", "2"))

DISPLAY_CONF_SEG = TAU_B
DISPLAY_CONF_DET = min(TAU_F, TAU_N)
DISPLAY_CONF_UNIFIED = min(TAU_B, TAU_F, TAU_N)


def require(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)


def normalize_class(value: Any) -> str:
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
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
        "review": "review",
        "uncertain": "review",
    }
    return mapping.get(text, text)


def clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def read_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for path in [PAIRED, A4_SCORES, UNIFIED_SCORES, WEIGHTS]:
        require(path)

    paired = pd.read_csv(PAIRED)
    a4 = pd.read_csv(A4_SCORES)
    uni = pd.read_csv(UNIFIED_SCORES)

    paired = paired[paired["seed"].astype(int) == SEED].copy()
    a4 = a4[
        (a4["seed"].astype(int) == SEED)
        & (a4["variant_id"].astype(str).str.upper() == "A4")
    ].copy()
    uni = uni[uni["seed"].astype(int) == SEED].copy()

    if len(paired) != 201:
        raise RuntimeError(f"seed={SEED}配对表应为201行，当前{len(paired)}")
    if len(a4) != 201:
        raise RuntimeError(f"seed={SEED} A4分数应为201行，当前{len(a4)}")
    if len(uni) != 201:
        raise RuntimeError(f"seed={SEED} Unified分数应为201行，当前{len(uni)}")

    for col in ["gt_name", "a4_prediction", "unified_prediction"]:
        paired[col] = paired[col].map(normalize_class)

    a4 = a4.rename(
        columns={
            "broken_score": "a4_broken_score",
            "foreign_score": "a4_foreign_score",
            "bird_score": "a4_bird_score",
        }
    )
    uni = uni.rename(
        columns={
            "broken_score": "uni_broken_score",
            "foreign_score": "uni_foreign_score",
            "bird_score": "uni_bird_score",
        }
    )

    merged = paired.merge(
        a4[
            [
                "image_path",
                "a4_broken_score",
                "a4_foreign_score",
                "a4_bird_score",
            ]
        ],
        on="image_path",
        how="left",
        validate="one_to_one",
    ).merge(
        uni[
            [
                "image_path",
                "uni_broken_score",
                "uni_foreign_score",
                "uni_bird_score",
            ]
        ],
        on="image_path",
        how="left",
        validate="one_to_one",
    )

    if merged[
        [
            "a4_broken_score",
            "a4_foreign_score",
            "a4_bird_score",
            "uni_broken_score",
            "uni_foreign_score",
            "uni_bird_score",
        ]
    ].isna().any().any():
        raise RuntimeError("逐图分数合并后存在缺失值")

    return merged, a4, uni


def add_case_category(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame.copy()

    gt = x["gt_name"]
    a4 = x["a4_prediction"]
    uni = x["unified_prediction"]

    a4_correct = np.where(
        gt.eq("normal"),
        a4.eq("review"),
        a4.eq(gt),
    )
    uni_correct = np.where(
        gt.eq("normal"),
        uni.eq("review"),
        uni.eq(gt),
    )

    x["a4_correct"] = a4_correct.astype(int)
    x["unified_correct"] = uni_correct.astype(int)

    x["case_category"] = "other"

    x.loc[
        gt.eq("broken")
        & x["a4_correct"].eq(1)
        & x["unified_correct"].eq(0),
        "case_category",
    ] = "broken_a4_correct_unified_wrong"

    x.loc[
        gt.eq("normal")
        & a4.eq("review")
        & ~uni.eq("review"),
        "case_category",
    ] = "normal_a4_clean_unified_false_alarm"

    x.loc[
        x["a4_correct"].eq(0)
        & x["unified_correct"].eq(1),
        "case_category",
    ] = "unified_correct_a4_wrong"

    x.loc[
        x["a4_correct"].eq(1)
        & x["unified_correct"].eq(1)
        & ~gt.eq("normal"),
        "case_category",
    ] = "both_correct_anomaly"

    # Deterministic illustrative ranking.
    # For A4 wins, prioritize large A4-vs-Unified score separation on the GT class.
    score_a4 = []
    score_uni = []

    for _, row in x.iterrows():
        cls = row["gt_name"]
        if cls == "broken":
            score_a4.append(row["a4_broken_score"])
            score_uni.append(row["uni_broken_score"])
        elif cls == "foreign":
            score_a4.append(row["a4_foreign_score"])
            score_uni.append(row["uni_foreign_score"])
        elif cls == "bird":
            score_a4.append(row["a4_bird_score"])
            score_uni.append(row["uni_bird_score"])
        else:
            score_a4.append(
                max(
                    row["a4_broken_score"],
                    row["a4_foreign_score"],
                    row["a4_bird_score"],
                )
            )
            score_uni.append(
                max(
                    row["uni_broken_score"],
                    row["uni_foreign_score"],
                    row["uni_bird_score"],
                )
            )

    x["a4_gt_or_max_score"] = score_a4
    x["uni_gt_or_max_score"] = score_uni
    x["score_gap_a4_minus_unified"] = (
        x["a4_gt_or_max_score"] - x["uni_gt_or_max_score"]
    )

    return x


def select_cases(frame: pd.DataFrame) -> pd.DataFrame:
    selected = []

    specs = [
        (
            "broken_a4_correct_unified_wrong",
            MAX_BROKEN_A4_WIN,
            "score_gap_a4_minus_unified",
            False,
        ),
        (
            "normal_a4_clean_unified_false_alarm",
            MAX_NORMAL_A4_WIN,
            "uni_gt_or_max_score",
            False,
        ),
        (
            "unified_correct_a4_wrong",
            MAX_UNIFIED_WIN,
            "score_gap_a4_minus_unified",
            True,
        ),
        (
            "both_correct_anomaly",
            MAX_BOTH_CORRECT,
            "a4_gt_or_max_score",
            False,
        ),
    ]

    for category, limit, sort_col, ascending in specs:
        subset = frame[frame["case_category"].eq(category)].copy()

        if subset.empty or limit <= 0:
            continue

        subset = subset.sort_values(
            [sort_col, "image_path"],
            ascending=[ascending, True],
        ).head(limit)

        selected.append(subset)

    if not selected:
        raise RuntimeError("没有找到可视化案例")

    result = pd.concat(selected, ignore_index=True)

    result.insert(
        0,
        "case_id",
        [f"C{i:02d}" for i in range(1, len(result) + 1)],
    )

    return result


def get_weights() -> tuple[Path, Path, Path]:
    weights = pd.read_csv(WEIGHTS)
    rows = weights[weights["seed"].astype(int) == SEED]

    if len(rows) != 1:
        raise RuntimeError(f"seed={SEED}权重清单应为1行")

    row = rows.iloc[0]
    seg = Path(str(row["hn_seg"]))
    det = Path(str(row["baseline_det"]))
    uni = (
        STAGE11B1
        / "training"
        / f"seed_{SEED}"
        / "unified_yolov8m_3class"
        / "weights"
        / "best.pt"
    )

    for path in [seg, det, uni]:
        require(path)

    return seg.resolve(), det.resolve(), uni.resolve()


def predict_visual(
    model: YOLO,
    image_path: str,
    imgsz: int,
    conf: float,
) -> np.ndarray:
    result = model.predict(
        source=image_path,
        imgsz=imgsz,
        conf=conf,
        iou=0.70,
        device=DEVICE,
        half=True,
        save=False,
        verbose=False,
    )[0]

    # Ultralytics plot() returns BGR ndarray.
    plotted = result.plot(
        labels=True,
        conf=True,
        boxes=True,
        masks=True,
    )
    return cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)


def load_original(image_path: str) -> np.ndarray:
    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(image_path)

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def score_text(row: pd.Series, prefix: str) -> str:
    if prefix == "A4":
        return (
            f"B={row['a4_broken_score']:.3f}, "
            f"F={row['a4_foreign_score']:.3f}, "
            f"N={row['a4_bird_score']:.3f}"
        )

    return (
        f"B={row['uni_broken_score']:.3f}, "
        f"F={row['uni_foreign_score']:.3f}, "
        f"N={row['uni_bird_score']:.3f}"
    )


def make_case_figure(
    row: pd.Series,
    seg_model: YOLO,
    det_model: YOLO,
    uni_model: YOLO,
) -> None:
    image_path = row["image_path"]

    original = load_original(image_path)
    seg_vis = predict_visual(
        seg_model,
        image_path,
        SEG_IMGSZ,
        DISPLAY_CONF_SEG,
    )
    det_vis = predict_visual(
        det_model,
        image_path,
        DET_IMGSZ,
        DISPLAY_CONF_DET,
    )
    uni_vis = predict_visual(
        uni_model,
        image_path,
        UNIFIED_IMGSZ,
        DISPLAY_CONF_UNIFIED,
    )

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(16, 4.6),
    )

    panels = [
        (
            original,
            (
                f"Original\n"
                f"GT: {row['gt_name']}"
            ),
        ),
        (
            seg_vis,
            (
                "A4 broken expert (Seg)\n"
                f"system A4: {row['a4_prediction']}"
            ),
        ),
        (
            det_vis,
            (
                "A4 foreign/bird expert (Det)\n"
                + score_text(row, "A4")
            ),
        ),
        (
            uni_vis,
            (
                "Unified 3-class detector\n"
                f"system: {row['unified_prediction']}\n"
                + score_text(row, "Unified")
            ),
        ),
    ]

    for ax, (image, title) in zip(axes, panels):
        ax.imshow(image)
        ax.set_title(
            title,
            fontsize=10,
        )
        ax.axis("off")

    fig.suptitle(
        (
            f"{row['case_id']} | {row['case_category']} | "
            f"seed={SEED}"
        ),
        fontsize=12,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.94]
    )

    filename = (
        f"{row['case_id']}_"
        f"{row['case_category']}.png"
    )

    fig.savefig(
        OUT / "individual_cases" / filename,
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(fig)


def make_contact_sheet(selected: pd.DataFrame) -> None:
    image_files = []

    for _, row in selected.iterrows():
        filename = (
            OUT
            / "individual_cases"
            / (
                f"{row['case_id']}_"
                f"{row['case_category']}.png"
            )
        )
        if filename.is_file():
            image_files.append((row, filename))

    if not image_files:
        return

    thumbs = []

    for row, path in image_files:
        image = cv2.imread(str(path))
        if image is None:
            continue

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB,
        )

        max_width = 1600
        if image.shape[1] > max_width:
            scale = max_width / image.shape[1]
            image = cv2.resize(
                image,
                (
                    int(image.shape[1] * scale),
                    int(image.shape[0] * scale),
                ),
                interpolation=cv2.INTER_AREA,
            )

        thumbs.append((row, image))

    if not thumbs:
        return

    max_rows = min(len(thumbs), 8)
    selected_thumbs = thumbs[:max_rows]

    fig, axes = plt.subplots(
        max_rows,
        1,
        figsize=(16, 4.5 * max_rows),
    )

    if max_rows == 1:
        axes = [axes]

    for ax, (row, image) in zip(
        axes,
        selected_thumbs,
    ):
        ax.imshow(image)
        ax.set_title(
            (
                f"{row['case_id']} | "
                f"{row['case_category']}"
            ),
            fontsize=11,
        )
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(
        OUT / "fig_representative_case_contact_sheet.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )
    (OUT / "individual_cases").mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 118)
    print("Stage 11C-2 代表性错误/纠错案例可视化")
    print("=" * 118)
    print(f"脚本版本：{VERSION}")
    print(f"seed={SEED}")
    print(f"输出目录：{OUT}")
    print(
        "说明：不训练、不调参。案例由预先定义类别和确定性排序规则自动选择，"
        "并同时保存完整case inventory，避免只保留主观挑选结果。"
    )

    merged, _, _ = read_inputs()
    inventory = add_case_category(
        merged
    )

    inventory.to_csv(
        OUT / "case_inventory_seed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    counts = (
        inventory["case_category"]
        .value_counts()
        .rename_axis("case_category")
        .reset_index(name="count")
    )
    counts.to_csv(
        OUT / "case_category_counts.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n案例类别计数：")
    print(counts.to_string(index=False))

    selected = select_cases(
        inventory
    )

    selected.to_csv(
        OUT / "selected_representative_cases.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n自动选择案例：")
    print(
        selected[
            [
                "case_id",
                "case_category",
                "gt_name",
                "a4_prediction",
                "unified_prediction",
                "a4_broken_score",
                "uni_broken_score",
                "image_path",
            ]
        ].to_string(
            index=False
        )
    )

    seg_weight, det_weight, uni_weight = get_weights()

    print("\n加载模型：")
    print("A4 seg:", seg_weight)
    print("A4 det:", det_weight)
    print("Unified:", uni_weight)

    seg_model = YOLO(str(seg_weight))
    det_model = YOLO(str(det_weight))
    uni_model = YOLO(str(uni_weight))

    for _, row in selected.iterrows():
        print(
            f"绘制 {row['case_id']} | "
            f"{row['case_category']} | "
            f"{Path(row['image_path']).name}"
        )
        make_case_figure(
            row,
            seg_model,
            det_model,
            uni_model,
        )

    del seg_model
    del det_model
    del uni_model
    clear_memory()

    make_contact_sheet(
        selected
    )

    metadata = {
        "version": VERSION,
        "seed": SEED,
        "selection_rules": {
            "broken_a4_correct_unified_wrong": (
                "A4 combined-correct, Unified combined-wrong, GT=broken; "
                "rank by A4-minus-Unified GT-class score gap descending."
            ),
            "normal_a4_clean_unified_false_alarm": (
                "GT=normal, A4 review/no-alarm, Unified accepted anomaly; "
                "rank by Unified maximum anomaly score descending."
            ),
            "unified_correct_a4_wrong": (
                "Unified combined-correct and A4 combined-wrong; "
                "rank by A4-minus-Unified GT/max score ascending."
            ),
            "both_correct_anomaly": (
                "Both systems correct on anomaly; "
                "rank by A4 GT-class score descending."
            ),
        },
        "display_thresholds": {
            "a4_seg": DISPLAY_CONF_SEG,
            "a4_det": DISPLAY_CONF_DET,
            "unified_raw_visualization": DISPLAY_CONF_UNIFIED,
        },
        "important_note": (
            "The visualization panels show model outputs above the display confidence "
            "thresholds, while the panel titles report the saved final system decisions. "
            "These figures are illustrative and are not used for statistical testing."
        ),
    }

    (OUT / "stage11c2_metadata.json").write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n结果目录：", OUT)
    for name in [
        "case_inventory_seed.csv",
        "case_category_counts.csv",
        "selected_representative_cases.csv",
        "fig_representative_case_contact_sheet.png",
        "stage11c2_metadata.json",
        "individual_cases/",
    ]:
        print(OUT / name)


if __name__ == "__main__":
    main()
