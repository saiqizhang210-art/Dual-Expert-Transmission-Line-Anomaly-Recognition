#!/bin/bash
set -e
set -o pipefail

echo "=================================================="
echo "Foreign/Bird large 2-class dataset + 3-run training"
echo "=================================================="

# ===============================
# 路径设置
# ===============================

FOREIGN_ROOT="/root/autodl-tmp/selected_foreign_yolo"
NEST_ROOT="/root/autodl-tmp/1800_nest_dataset_class1_all"
NEG_ROOT="/root/autodl-tmp/broken_strand_seg_all_labeled"

DATA_DIR="/root/autodl-tmp/foreign_bird_large_2class_seed42"
PROJECT="/root/autodl-tmp/runs/foreign_bird_large_2class_3runs"

MODEL="/root/autodl-tmp/pretrained/yolov8m.pt"
if [ ! -f "$MODEL" ]; then
  MODEL="yolov8m.pt"
fi

IMG=960
EPOCHS=120
BATCH=8
WORKERS=8

SEEDS=(42 43 44)

# ===============================
# GPU 检查
# ===============================

python - <<'PY'
import torch
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("没有检测到 GPU，停止训练。")
print("GPU:", torch.cuda.get_device_name(0))
PY

# ===============================
# 如果数据集不存在，先构建
# ===============================

if [ ! -f "${DATA_DIR}/data.yaml" ]; then
  echo "未找到 ${DATA_DIR}/data.yaml，开始构建二分类大数据集..."

python - <<'PY'
from pathlib import Path
import shutil
import random
import csv
from collections import Counter

FOREIGN_ROOT = Path("/root/autodl-tmp/selected_foreign_yolo")
NEST_ROOT    = Path("/root/autodl-tmp/1800_nest_dataset_class1_all")
NEG_ROOT     = Path("/root/autodl-tmp/broken_strand_seg_all_labeled")
OUT_ROOT     = Path("/root/autodl-tmp/foreign_bird_large_2class_seed42")

SEED = 42
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1

IMG_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG", ".BMP", ".WEBP"]

def find_images(root: Path):
    img_dir = root / "images" / "all"
    if not img_dir.exists():
        img_dir = root / "images"
    images = []
    for ext in IMG_EXTS:
        images.extend(img_dir.rglob(f"*{ext}"))
    return sorted(set(images))

def find_label(root: Path, img: Path):
    lab_dir = root / "labels" / "all"
    if not lab_dir.exists():
        lab_dir = root / "labels"
    if not lab_dir.exists():
        return None
    candidates = list(lab_dir.rglob(f"{img.stem}.txt"))
    return candidates[0] if candidates else None

def read_label(label_path: Path, expected_cls: int):
    if label_path is None or not label_path.exists():
        return [], ["missing_label"]
    txt = label_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not txt:
        return [], ["empty_label"]

    lines = []
    problems = []
    for i, line in enumerate(txt.splitlines(), start=1):
        ps = line.strip().split()
        if len(ps) < 5:
            problems.append(f"line_{i}_bad_cols:{line}")
            continue
        try:
            cls = int(float(ps[0]))
            vals = [float(x) for x in ps[1:5]]
        except Exception:
            problems.append(f"line_{i}_parse_error:{line}")
            continue

        if cls != expected_cls:
            problems.append(f"line_{i}_wrong_class_{cls}_expected_{expected_cls}:{line}")
        if any(v < 0 or v > 1 for v in vals):
            problems.append(f"line_{i}_coord_out_of_range:{line}")

        lines.append(f"{expected_cls} " + " ".join(f"{v:.6f}" for v in vals))
    return lines, problems

def unique_name(prefix, img_path, used):
    name = f"{prefix}_{img_path.name}"
    if name not in used:
        used.add(name)
        return name
    p = Path(name)
    k = 1
    while True:
        new = f"{p.stem}_dup{k}{p.suffix}"
        if new not in used:
            used.add(new)
            return new
        k += 1

def split_source(items):
    random.seed(SEED)
    items = items[:]
    random.shuffle(items)
    n = len(items)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    return items[:n_train], items[n_train:n_train+n_val], items[n_train+n_val:]

for name, root in [("FOREIGN_ROOT", FOREIGN_ROOT), ("NEST_ROOT", NEST_ROOT), ("NEG_ROOT", NEG_ROOT)]:
    if not root.exists():
        raise FileNotFoundError(f"{name} 不存在: {root}")

if OUT_ROOT.exists():
    print("数据集目录已存在，先删除旧目录重新构建:", OUT_ROOT)
    shutil.rmtree(OUT_ROOT)

foreign_images = find_images(FOREIGN_ROOT)
nest_images = find_images(NEST_ROOT)
neg_images = find_images(NEG_ROOT)

print("foreign images:", len(foreign_images))
print("nest images:", len(nest_images))
print("negative images:", len(neg_images))

used = set()
items = []
problems = []
summary = []

cls_counter = Counter()
src_counter = Counter()

for img in foreign_images:
    lab = find_label(FOREIGN_ROOT, img)
    lines, ps = read_label(lab, expected_cls=0)
    out_name = unique_name("fo", img, used)
    items.append({"source": "foreign_object", "img": img, "out_name": out_name, "lines": lines})
    src_counter["foreign_object_images"] += 1
    cls_counter["foreign_object_boxes"] += len(lines)
    for p in ps:
        problems.append({"source":"foreign_object", "image":str(img), "label":str(lab), "problem":p})
    summary.append({"source":"foreign_object", "image":str(img), "label":str(lab), "out_name":out_name, "box_count":len(lines)})

for img in nest_images:
    lab = find_label(NEST_ROOT, img)
    lines, ps = read_label(lab, expected_cls=1)
    out_name = unique_name("bn", img, used)
    items.append({"source": "bird_nest", "img": img, "out_name": out_name, "lines": lines})
    src_counter["bird_nest_images"] += 1
    cls_counter["bird_nest_boxes"] += len(lines)
    for p in ps:
        problems.append({"source":"bird_nest", "image":str(img), "label":str(lab), "problem":p})
    summary.append({"source":"bird_nest", "image":str(img), "label":str(lab), "out_name":out_name, "box_count":len(lines)})

for img in neg_images:
    out_name = unique_name("neg", img, used)
    items.append({"source": "negative", "img": img, "out_name": out_name, "lines": []})
    src_counter["negative_images"] += 1
    summary.append({"source":"negative", "image":str(img), "label":"", "out_name":out_name, "box_count":0})

foreign_items = [x for x in items if x["source"] == "foreign_object"]
nest_items = [x for x in items if x["source"] == "bird_nest"]
neg_items = [x for x in items if x["source"] == "negative"]

splits = {"train": [], "valid": [], "test": []}
for subset in [foreign_items, nest_items, neg_items]:
    tr, va, te = split_source(subset)
    splits["train"].extend(tr)
    splits["valid"].extend(va)
    splits["test"].extend(te)

for split in splits:
    random.seed(SEED)
    random.shuffle(splits[split])

for split, split_items in splits.items():
    img_dir = OUT_ROOT / "images" / split
    lab_dir = OUT_ROOT / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)

    for item in split_items:
        shutil.copy2(item["img"], img_dir / item["out_name"])
        lab_path = lab_dir / f"{Path(item['out_name']).stem}.txt"
        lab_path.write_text("\n".join(item["lines"]) + ("\n" if item["lines"] else ""), encoding="utf-8")

data_yaml = f"""path: {OUT_ROOT}
train: images/train
val: images/valid
test: images/test

names:
  0: foreign_object
  1: bird_nest
"""
(OUT_ROOT / "data.yaml").write_text(data_yaml, encoding="utf-8")
(OUT_ROOT / "classes.txt").write_text("foreign_object\nbird_nest\n", encoding="utf-8")

split_rows = []
for split, split_items in splits.items():
    c = Counter([x["source"] for x in split_items])
    box0 = sum(len(x["lines"]) for x in split_items if x["source"] == "foreign_object")
    box1 = sum(len(x["lines"]) for x in split_items if x["source"] == "bird_nest")
    split_rows.append({
        "split": split,
        "images_total": len(split_items),
        "foreign_object_images": c.get("foreign_object", 0),
        "bird_nest_images": c.get("bird_nest", 0),
        "negative_images": c.get("negative", 0),
        "foreign_object_boxes": box0,
        "bird_nest_boxes": box1,
    })

with (OUT_ROOT / "split_statistics.csv").open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(split_rows[0].keys()))
    writer.writeheader()
    writer.writerows(split_rows)

with (OUT_ROOT / "merge_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=["source","image","label","out_name","box_count"])
    writer.writeheader()
    writer.writerows(summary)

with (OUT_ROOT / "merge_problems.csv").open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=["source","image","label","problem"])
    writer.writeheader()
    writer.writerows(problems)

print("==================================================")
print("数据集构建完成:", OUT_ROOT)
print("foreign_object images:", src_counter["foreign_object_images"])
print("bird_nest images:", src_counter["bird_nest_images"])
print("negative images:", src_counter["negative_images"])
print("foreign_object boxes:", cls_counter["foreign_object_boxes"])
print("bird_nest boxes:", cls_counter["bird_nest_boxes"])
for r in split_rows:
    print(r)
print("problems:", len(problems))
print("==================================================")
if problems:
    print("注意：merge_problems.csv 中有问题记录，但已强制修正类别号。建议训练前检查。")
PY

else
  echo "已找到 ${DATA_DIR}/data.yaml，跳过数据集构建。"
fi

echo "=================================================="
echo "数据集划分统计"
echo "=================================================="
cat "${DATA_DIR}/split_statistics.csv"

# ===============================
# 训练 3 个 seed
# ===============================

mkdir -p "$PROJECT"

for SEED in "${SEEDS[@]}"
do
  RUN_NAME="yolov8m_img960_large_seed${SEED}"
  RUN_DIR="${PROJECT}/${RUN_NAME}"

  if [ -d "$RUN_DIR" ]; then
    BACKUP="${RUN_DIR}_backup_$(date +%Y%m%d_%H%M%S)"
    echo "已有 run 目录，备份到: $BACKUP"
    mv "$RUN_DIR" "$BACKUP"
  fi

  echo "=================================================="
  echo "开始训练 seed=${SEED}"
  echo "=================================================="

  yolo detect train \
    model="$MODEL" \
    data="${DATA_DIR}/data.yaml" \
    imgsz=$IMG \
    epochs=$EPOCHS \
    batch=$BATCH \
    optimizer=AdamW \
    lr0=0.001 \
    mosaic=0.5 \
    copy_paste=0.0 \
    close_mosaic=10 \
    seed=$SEED \
    workers=$WORKERS \
    device=0 \
    project="$PROJECT" \
    name="$RUN_NAME"

  echo "seed=${SEED} 训练完成"
done

# ===============================
# 三轮 test 验证 + CSV 汇总
# ===============================

python - <<'PY'
from pathlib import Path
import pandas as pd
from ultralytics import YOLO

DATA = "/root/autodl-tmp/foreign_bird_large_2class_seed42/data.yaml"
PROJECT = Path("/root/autodl-tmp/runs/foreign_bird_large_2class_3runs")
SEEDS = [42, 43, 44]
IMG = 960
BATCH = 8

rows = []

def safe_class_result(metrics, idx):
    try:
        r = metrics.box.class_result(idx)
        return {
            "p": float(r[0]),
            "r": float(r[1]),
            "map50": float(r[2]),
            "map50_95": float(r[3]),
        }
    except Exception:
        return {
            "p": None,
            "r": None,
            "map50": None,
            "map50_95": None,
        }

for seed in SEEDS:
    run_name = f"yolov8m_img960_large_seed{seed}"
    run_dir = PROJECT / run_name
    best_pt = run_dir / "weights" / "best.pt"

    if not best_pt.exists():
        print("未找到 best.pt:", best_pt)
        continue

    print("==================================================")
    print("Test evaluating:", best_pt)
    print("==================================================")

    model = YOLO(str(best_pt))
    metrics = model.val(
        data=DATA,
        split="test",
        imgsz=IMG,
        batch=BATCH,
        device=0,
        project=str(PROJECT),
        name=f"test_eval_seed{seed}",
        exist_ok=True,
        verbose=False
    )

    fo = safe_class_result(metrics, 0)
    bn = safe_class_result(metrics, 1)

    row = {
        "seed": seed,
        "run_name": run_name,
        "best_pt": str(best_pt),

        "test_box_p": float(metrics.box.mp),
        "test_box_r": float(metrics.box.mr),
        "test_box_map50": float(metrics.box.map50),
        "test_box_map50_95": float(metrics.box.map),

        "foreign_object_p": fo["p"],
        "foreign_object_r": fo["r"],
        "foreign_object_map50": fo["map50"],
        "foreign_object_map50_95": fo["map50_95"],

        "bird_nest_p": bn["p"],
        "bird_nest_r": bn["r"],
        "bird_nest_map50": bn["map50"],
        "bird_nest_map50_95": bn["map50_95"],
    }

    # 读取训练 results.csv 中最佳 val 指标，方便对照
    results_csv = run_dir / "results.csv"
    if results_csv.exists():
        df = pd.read_csv(results_csv)
        df.columns = [c.strip() for c in df.columns]
        key = "metrics/mAP50(B)"
        if key in df.columns:
            best_idx = df[key].idxmax()
            row["best_val_epoch"] = int(df.loc[best_idx, "epoch"]) if "epoch" in df.columns else None
            row["best_val_map50"] = float(df.loc[best_idx, "metrics/mAP50(B)"])
            row["best_val_map50_95"] = float(df.loc[best_idx, "metrics/mAP50-95(B)"]) if "metrics/mAP50-95(B)" in df.columns else None

    rows.append(row)

df = pd.DataFrame(rows)
summary_csv = PROJECT / "foreign_bird_large_three_run_summary.csv"
mean_std_csv = PROJECT / "foreign_bird_large_three_run_mean_std.csv"
best_txt = PROJECT / "best_foreign_bird_large_model.txt"

df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

num_cols = df.select_dtypes(include="number").columns
mean_std = pd.DataFrame({
    "metric": num_cols,
    "mean": [df[c].mean() for c in num_cols],
    "std": [df[c].std(ddof=1) for c in num_cols],
    "min": [df[c].min() for c in num_cols],
    "max": [df[c].max() for c in num_cols],
})
mean_std.to_csv(mean_std_csv, index=False, encoding="utf-8-sig")

if len(df) > 0:
    best = df.sort_values("test_box_map50", ascending=False).iloc[0]
    best_txt.write_text(
        "\n".join([
            f"best_seed={int(best['seed'])}",
            f"best_run_name={best['run_name']}",
            f"best_pt={best['best_pt']}",
            f"test_box_map50={best['test_box_map50']}",
            f"test_box_map50_95={best['test_box_map50_95']}",
            f"foreign_object_map50={best['foreign_object_map50']}",
            f"bird_nest_map50={best['bird_nest_map50']}",
        ]) + "\n",
        encoding="utf-8"
    )

print("==================================================")
print("三轮汇总完成")
print("summary:", summary_csv)
print("mean/std:", mean_std_csv)
print("best:", best_txt)
print("==================================================")
print(df.to_string(index=False))
PY

echo "全部完成。"
