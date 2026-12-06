#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
find_fig49_cases_from_existing_results.py

用途：
不重新跑模型，只从已有实验结果 CSV + 原始图片中找图4-9候选，
自动分成 8 类，供人工挑选。

分类：
01 正确断股
02 正确异物
03 正确鸟巢
04 正常样本
05 断股漏检（若有目标面积字段，优先小目标）
06 正常结构误报
07 候选冲突
08 复杂背景（用图像熵/边缘密度简单排序）

特点：
- 不调用 YOLO，不需要 GPU
- 自动搜索已有 CSV
- 自动识别常见列名
- 每类输出候选图片文件夹 + 联系表
"""

from __future__ import annotations

import os
import re
import math
import shutil
from pathlib import Path
from typing import Optional, List, Dict, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path("/root/autodl-tmp")
OUTDIR = Path(
    os.environ.get(
        "OUTDIR",
        str(ROOT / "runs/fig49_manual_pick_pool")
    )
)
TOPK = int(os.environ.get("TOPK", "20"))

# 优先搜索这些已有正式结果目录
SEARCH_ROOTS = [
    ROOT / "runs/stage11d6_v3_final_reinference_paired_comparison",
    ROOT / "runs/stage11d8_v3_final_8row_full_component_ablation",
    ROOT / "runs/stage9b2b_matched_seed_system_ablation_evaluation_v2",
    ROOT / "runs/stage11a2_reinference_risk_coverage",
    ROOT / "runs/stage11c2_representative_case_visualization",
]

PREFERRED_CSV = (
    ROOT
    / "runs/stage11d6_v3_final_reinference_paired_comparison"
    / "fixed201_reinference_cache"
    / "Proposed-A4"
    / "seed_44.csv"
)

CATEGORY_DIRS = {
    "correct_broken": "01_正确断股",
    "correct_foreign": "02_正确异物",
    "correct_bird": "03_正确鸟巢",
    "correct_normal": "04_正常样本",
    "broken_miss": "05_断股漏检",
    "normal_fp": "06_正常结构误报",
    "conflict": "07_候选冲突",
    "complex_bg": "08_复杂背景",
}


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def norm_colname(c: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")


def pick_col(cols: List[str], candidates: List[str]) -> Optional[str]:
    norm_map = {norm_colname(c): c for c in cols}
    for cand in candidates:
        if cand in norm_map:
            return norm_map[cand]
    # contains fallback
    for c in cols:
        nc = norm_colname(c)
        for cand in candidates:
            if cand in nc:
                return c
    return None


def normalize_label(x) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip().lower()

    mapping = {
        "0": "broken", "0.0": "broken",
        "1": "foreign", "1.0": "foreign",
        "2": "bird", "2.0": "bird",
        "3": "normal", "3.0": "normal",
        "broken_strand": "broken",
        "broken strand": "broken",
        "foreign_object": "foreign",
        "foreign object": "foreign",
        "bird_nest": "bird",
        "bird nest": "bird",
        "none": "reject",
        "no_alarm": "reject",
        "no alarm": "reject",
        "review": "reject",
        "rejected": "reject",
        "normal": "normal",
    }
    return mapping.get(s, s)


def discover_csvs() -> List[Path]:
    found = []
    for root in SEARCH_ROOTS:
        if root.exists():
            found.extend(root.rglob("*.csv"))
    return sorted(set(found))


def inspect_csv(path: Path) -> Optional[Dict]:
    try:
        sample = pd.read_csv(path, nrows=5)
    except Exception:
        return None

    cols = list(sample.columns)

    path_col = pick_col(cols, [
        "image_path", "img_path", "image", "path", "filepath", "file_path"
    ])
    gt_col = pick_col(cols, [
        "gt_name", "gt", "ground_truth", "true_label", "label", "class_name"
    ])
    pred_col = pick_col(cols, [
        "final_pred", "pred", "pred_name", "prediction", "pred_label",
        "final_label", "decision"
    ])

    b_col = pick_col(cols, [
        "score_broken", "broken_score", "broken_conf", "broken_confidence"
    ])
    f_col = pick_col(cols, [
        "score_foreign", "foreign_score", "foreign_conf", "foreign_confidence"
    ])
    n_col = pick_col(cols, [
        "score_bird", "bird_score", "bird_conf", "bird_confidence",
        "bird_nest_score", "bird_nest_conf"
    ])

    conflict_col = pick_col(cols, [
        "candidate_count", "num_candidates", "conflict_count",
        "is_conflict", "conflict"
    ])

    area_col = pick_col(cols, [
        "gt_area_ratio", "area_ratio", "bbox_area_ratio",
        "object_area_ratio", "target_area_ratio"
    ])

    # 至少需要图片路径 + GT
    if path_col is None or gt_col is None:
        return None

    richness = 0
    richness += 3 if pred_col else 0
    richness += sum(x is not None for x in [b_col, f_col, n_col])
    richness += 2 if conflict_col else 0
    richness += 1 if area_col else 0

    return {
        "path": path,
        "path_col": path_col,
        "gt_col": gt_col,
        "pred_col": pred_col,
        "b_col": b_col,
        "f_col": f_col,
        "n_col": n_col,
        "conflict_col": conflict_col,
        "area_col": area_col,
        "richness": richness,
        "columns": cols,
    }


def choose_best_csv() -> Dict:
    csvs = discover_csvs()
    print(f"Found CSV files: {len(csvs)}")

    usable = []
    for p in csvs:
        info = inspect_csv(p)
        if info is not None:
            usable.append(info)

    if not usable:
        raise RuntimeError(
            "没有自动找到包含 image_path + GT 的现有结果CSV。"
            "请把某个结果CSV路径发给我，或手动设置 INPUT_CSV。"
        )

    # 环境变量优先指定
    manual = os.environ.get("INPUT_CSV", "").strip()
    if manual:
        mp = Path(manual)
        info = inspect_csv(mp)
        if info is None:
            raise RuntimeError(f"指定CSV无法识别: {mp}")
        return info

    # 本任务是筛“本文方法”的图4-9案例，因此优先使用
    # Proposed-A4 seed44 的 fixed201 全量逐图缓存，而不是
    # normal_false_alarm_cases / accepted_error_cases 这类子集CSV。
    if PREFERRED_CSV.exists():
        info = inspect_csv(PREFERRED_CSV)
        if info is not None:
            print("\nPreferred full Proposed-A4 CSV found:")
            print(PREFERRED_CSV)
            return info

    usable.sort(key=lambda x: (x["richness"], str(x["path"])), reverse=True)

    print("\nTop candidate CSVs:")
    for i, u in enumerate(usable[:10], start=1):
        print(
            f"{i:02d}. richness={u['richness']} | {u['path']}\n"
            f"    path={u['path_col']} gt={u['gt_col']} pred={u['pred_col']} "
            f"conflict={u['conflict_col']} area={u['area_col']}"
        )

    return usable[0]


def resolve_image_path(x: str) -> Optional[Path]:
    p = Path(str(x))
    if p.is_file():
        return p

    # 只按文件名在最常见目录里找
    roots = [
        ROOT / "final_yolo_dataset_3class_rebalanced/images/test",
        ROOT / "final_yolo_dataset_3class_rebalanced/images/val",
        ROOT / "final_yolo_dataset_3class_rebalanced/images/train",
    ]
    for r in roots:
        q = r / p.name
        if q.is_file():
            return q
    return None


def image_complexity(path: Path) -> Tuple[float, float, float]:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0, 0.0, 0.0

    hist = cv2.calcHist([img], [0], None, [256], [0, 256]).ravel()
    prob = hist / max(hist.sum(), 1.0)
    prob = prob[prob > 0]
    entropy = float(-(prob * np.log2(prob)).sum() / 8.0)

    edges = cv2.Canny(img, 80, 160)
    edge_density = float((edges > 0).mean())

    score = entropy + 1.8 * edge_density
    return score, entropy, edge_density


def prepare_dataframe(info: Dict) -> pd.DataFrame:
    df = pd.read_csv(info["path"])

    out = pd.DataFrame()
    out["image_path_raw"] = df[info["path_col"]].astype(str)
    out["gt"] = df[info["gt_col"]].map(normalize_label)

    if info["pred_col"]:
        out["pred"] = df[info["pred_col"]].map(normalize_label)
    else:
        out["pred"] = ""

    for name, col in [
        ("score_broken", info["b_col"]),
        ("score_foreign", info["f_col"]),
        ("score_bird", info["n_col"]),
        ("area_ratio", info["area_col"]),
    ]:
        if col:
            out[name] = pd.to_numeric(df[col], errors="coerce")
        else:
            out[name] = np.nan

    if info["conflict_col"]:
        raw = df[info["conflict_col"]]
        if pd.api.types.is_numeric_dtype(raw):
            out["candidate_count"] = pd.to_numeric(raw, errors="coerce").fillna(0)
        else:
            s = raw.astype(str).str.lower().str.strip()
            out["candidate_count"] = s.isin(
                ["true", "1", "yes", "conflict"]
            ).astype(int) * 2
    else:
        out["candidate_count"] = 0

    resolved = []
    for x in out["image_path_raw"]:
        p = resolve_image_path(x)
        resolved.append(str(p) if p else "")
    out["image_path"] = resolved
    out = out[out["image_path"] != ""].copy()

    # 删除明显无关类别
    out = out[out["gt"].isin(["broken", "foreign", "bird", "normal"])].copy()

    return out.reset_index(drop=True)


def infer_pred_from_scores(row) -> str:
    """
    仅当CSV没有 final_pred 时，才用正式阈值从现有分数列推一个判决。
    不做模型推理。
    """
    scores = {
        "broken": row.get("score_broken", np.nan),
        "foreign": row.get("score_foreign", np.nan),
        "bird": row.get("score_bird", np.nan),
    }
    th = {"broken": 0.30, "foreign": 0.25, "bird": 0.25}

    passed = []
    for k, v in scores.items():
        if pd.notna(v) and float(v) >= th[k]:
            passed.append(k)

    if not passed:
        return "reject"

    return max(passed, key=lambda k: float(scores[k]))


def add_missing_pred(df: pd.DataFrame) -> pd.DataFrame:
    if (df["pred"].astype(str).str.len() == 0).all():
        has_scores = df[["score_broken", "score_foreign", "score_bird"]].notna().any().any()
        if has_scores:
            df["pred"] = df.apply(infer_pred_from_scores, axis=1)
    return df


def build_categories(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    cats = {}

    cats["correct_broken"] = df[
        (df["gt"] == "broken") & (df["pred"] == "broken")
    ].copy()

    cats["correct_foreign"] = df[
        (df["gt"] == "foreign") & (df["pred"] == "foreign")
    ].copy()

    cats["correct_bird"] = df[
        (df["gt"] == "bird") & (df["pred"] == "bird")
    ].copy()

    # 正常样本：优先正确拒识；若CSV把正确正常写成normal，也接受
    cats["correct_normal"] = df[
        (df["gt"] == "normal") & (df["pred"].isin(["reject", "normal", ""]))
    ].copy()

    # 断股漏检
    miss = df[
        (df["gt"] == "broken") & (df["pred"] != "broken")
    ].copy()
    if miss["area_ratio"].notna().any():
        miss = miss.sort_values(
            ["area_ratio", "score_broken"],
            ascending=[True, True]
        )
    else:
        miss = miss.sort_values(
            "score_broken",
            ascending=True,
            na_position="last"
        )
    cats["broken_miss"] = miss

    # 正常误报
    cats["normal_fp"] = df[
        (df["gt"] == "normal")
        & (~df["pred"].isin(["reject", "normal", ""]))
    ].copy()

    # 冲突：优先已有 candidate_count；若没有，则根据三个现有分数推
    conflict = df[df["candidate_count"] >= 2].copy()

    if conflict.empty and df[
        ["score_broken", "score_foreign", "score_bird"]
    ].notna().any().any():
        tmp = df.copy()
        tmp["_cand"] = (
            (tmp.score_broken >= 0.30).fillna(False).astype(int)
            + (tmp.score_foreign >= 0.25).fillna(False).astype(int)
            + (tmp.score_bird >= 0.25).fillna(False).astype(int)
        )
        conflict = tmp[tmp["_cand"] >= 2].copy()

    cats["conflict"] = conflict

    # 复杂背景：不需要任何模型结果，只对现有图片计算复杂度
    comp_rows = []
    for _, r in df.iterrows():
        p = Path(r["image_path"])
        score, ent, edge = image_complexity(p)
        rr = r.to_dict()
        rr["complexity"] = score
        rr["entropy"] = ent
        rr["edge_density"] = edge
        comp_rows.append(rr)

    comp = pd.DataFrame(comp_rows)
    if not comp.empty:
        comp = comp.sort_values("complexity", ascending=False)
    cats["complex_bg"] = comp

    return cats


def get_font(size=20):
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def make_contact_sheet(paths: List[Path], labels: List[str], out_path: Path, title: str):
    if not paths:
        return

    thumbs = []
    max_w = 0
    max_h = 0

    for p in paths:
        im = Image.open(p).convert("RGB")
        im.thumbnail((480, 360))
        thumbs.append(im)
        max_w = max(max_w, im.width)
        max_h = max(max_h, im.height)

    cols = 4
    rows = math.ceil(len(thumbs) / cols)
    pad = 18
    title_h = 55
    label_h = 45

    W = pad + cols * (max_w + pad)
    H = title_h + pad + rows * (max_h + label_h + pad)

    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = get_font(26)
    label_font = get_font(16)

    draw.text((pad, 12), title, fill="black", font=title_font)

    for i, (im, lab) in enumerate(zip(thumbs, labels)):
        rr = i // cols
        cc = i % cols
        x = pad + cc * (max_w + pad)
        y = title_h + pad + rr * (max_h + label_h + pad)

        px = x + (max_w - im.width) // 2
        py = y + (max_h - im.height) // 2
        canvas.paste(im, (px, py))
        draw.text((x, y + max_h + 4), lab[:58], fill="black", font=label_font)

    canvas.save(out_path)


def export_categories(cats: Dict[str, pd.DataFrame]):
    index_rows = []

    for key, df in cats.items():
        folder = OUTDIR / CATEGORY_DIRS[key]
        ensure_dir(folder)

        sub = df.head(TOPK).copy()

        img_paths = []
        labels = []

        for rank, (_, r) in enumerate(sub.iterrows(), start=1):
            src = Path(r["image_path"])
            if not src.exists():
                continue

            dst = folder / f"{rank:02d}_{src.name}"
            shutil.copy2(src, dst)

            gt = r.get("gt", "")
            pred = r.get("pred", "")
            label = f"#{rank} GT={gt} Pred={pred}"

            img_paths.append(dst)
            labels.append(label)

            rr = r.to_dict()
            rr.update({
                "category": key,
                "rank": rank,
                "copied_path": str(dst),
            })
            index_rows.append(rr)

        sheet = OUTDIR / f"{CATEGORY_DIRS[key]}_联系表.png"
        make_contact_sheet(
            img_paths,
            labels,
            sheet,
            CATEGORY_DIRS[key],
        )

    pd.DataFrame(index_rows).to_csv(
        OUTDIR / "候选索引.csv",
        index=False,
        encoding="utf-8-sig",
    )


def main():
    print("=" * 100)
    print("FIG4-9 CASE FINDER FROM EXISTING RESULTS | FIXED")
    print("=" * 100)
    print("No model inference. No GPU required.")
    print(f"TOPK   : {TOPK}")
    print(f"OUTDIR : {OUTDIR}")

    ensure_dir(OUTDIR)

    info = choose_best_csv()

    print("\nChosen existing result CSV:")
    print(info["path"])
    print("Detected columns:")
    print(f"  image : {info['path_col']}")
    print(f"  gt    : {info['gt_col']}")
    print(f"  pred  : {info['pred_col']}")
    print(f"  conflict: {info['conflict_col']}")
    print(f"  area  : {info['area_col']}")
    print(
        f"  scores: {info['b_col']} / "
        f"{info['f_col']} / {info['n_col']}"
    )

    df = prepare_dataframe(info)
    df = add_missing_pred(df)

    # 图4-9需要覆盖正常+三类异常。若自动选到某个只有单一类别的子集CSV，
    # 直接报错，避免再次出现“80张全是normal”的情况。
    gt_unique = set(df["gt"].dropna().astype(str).tolist())
    required = {"broken", "foreign", "bird", "normal"}
    if not required.issubset(gt_unique):
        raise RuntimeError(
            "当前CSV不是fixed201全量逐图结果，无法用于图4-9全类别筛选。\n"
            f"Chosen CSV: {info['path']}\n"
            f"GT classes found: {sorted(gt_unique)}\n"
            "请使用 Proposed-A4/seed_44.csv，或设置 INPUT_CSV 指向完整逐图结果。"
        )

    print(f"\nUsable rows: {len(df)}")
    print("GT counts:", df["gt"].value_counts().to_dict())
    print("Pred counts:", df["pred"].value_counts().to_dict())

    cats = build_categories(df)

    print("\nCategory counts:")
    for key in CATEGORY_DIRS:
        print(f"  {CATEGORY_DIRS[key]:<18}: {len(cats[key])}")

    export_categories(cats)

    print("\n" + "=" * 100)
    print("DONE")
    print("=" * 100)
    print(f"Output: {OUTDIR}")
    print("你直接打开各分类文件夹或 *_联系表.png 自己挑图即可。")


if __name__ == "__main__":
    main()
