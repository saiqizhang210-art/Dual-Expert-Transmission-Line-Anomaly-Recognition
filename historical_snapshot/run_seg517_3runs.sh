#!/bin/bash
set -e
set -o pipefail

echo "=================================================="
echo "broken_strand 517张全标注数据 YOLOv8-seg 三轮随机验证"
echo "train/val/test = 80/10/10，seeds = 42/43/44"
echo "=================================================="

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

SRC="/root/autodl-tmp/broken_strand_seg_all_labeled"
BASE_DATASET_DIR="/root/autodl-tmp/seg517_3runs_datasets"
PROJECT_DIR="/root/autodl-tmp/runs/broken_strand_seg517_3runs"

PRETRAIN_DIR="/root/autodl-tmp/pretrained"
MODEL_PATH="$PRETRAIN_DIR/yolov8s-seg.pt"

IMGSZ=640
EPOCHS=100
BATCH=8
WORKERS=4
DEVICE=0

TRAIN_RATIO=0.80
VAL_RATIO=0.10

SEEDS=(42 43 44)

mkdir -p "$PRETRAIN_DIR"
mkdir -p "$BASE_DATASET_DIR"
mkdir -p "$PROJECT_DIR"

if [ ! -d "$SRC/images/all" ]; then
  echo "错误：找不到 $SRC/images/all"
  exit 1
fi

if [ ! -d "$SRC/labels/all" ]; then
  echo "错误：找不到 $SRC/labels/all"
  exit 1
fi

echo "=================================================="
echo "Step 1: 检查 ultralytics / torch / pandas"
echo "=================================================="

python - <<'PY'
import sys
import subprocess

def ensure(pkg, import_name=None):
    name = import_name or pkg
    try:
        __import__(name)
        print(f"{pkg}: OK")
    except Exception:
        print(f"安装 {pkg}")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", pkg,
            "-i", "https://pypi.tuna.tsinghua.edu.cn/simple"
        ])

ensure("pandas")
ensure("ultralytics")

import ultralytics
import torch

print("ultralytics:", ultralytics.__version__)
print("torch:", torch.__version__)
print("cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
PY

echo "=================================================="
echo "Step 2: 准备 yolov8s-seg.pt"
echo "=================================================="

if [ ! -f "$MODEL_PATH" ]; then
  echo "尝试下载 yolov8s-seg.pt"
  wget -c --tries=10 --timeout=60 \
    https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-seg.pt \
    -O "$MODEL_PATH" || true
fi

if [ ! -f "$MODEL_PATH" ]; then
  echo "错误：没有 yolov8s-seg.pt"
  echo "请手动上传到：$MODEL_PATH"
  exit 1
fi

echo "模型文件：$MODEL_PATH"

echo "=================================================="
echo "Step 3: 源数据池检查"
echo "=================================================="

python - <<'PY'
from pathlib import Path
import pandas as pd

src = Path("/root/autodl-tmp/broken_strand_seg_all_labeled")
img_dir = src / "images" / "all"
lab_dir = src / "labels" / "all"

img_exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"]

images = []
for ext in img_exts:
    images.extend(img_dir.glob(f"*{ext}"))
images = sorted(set(images))

valid_pairs = []
bad = 0
missing = 0
polygon_total = 0

for img in images:
    lab = lab_dir / f"{img.stem}.txt"
    if not lab.exists():
        missing += 1
        continue

    content = lab.read_text(encoding="utf-8", errors="ignore").strip()
    if not content:
        continue

    local_poly = 0
    ok = True

    for line in content.splitlines():
        ps = line.strip().split()

        if len(ps) == 5:
            print("疑似 bbox 格式，不是 seg:", lab, line[:120])
            bad += 1
            ok = False
            break

        if len(ps) < 7 or (len(ps) - 1) % 2 != 0:
            print("格式异常:", lab, line[:120])
            bad += 1
            ok = False
            break

        try:
            cls = int(float(ps[0]))
            coords = [float(x) for x in ps[1:]]
        except Exception:
            print("解析失败:", lab, line[:120])
            bad += 1
            ok = False
            break

        if cls != 0 or any(x < 0 or x > 1 for x in coords):
            print("类别或坐标异常:", lab, line[:120])
            bad += 1
            ok = False
            break

        local_poly += 1

    if ok and local_poly > 0:
        valid_pairs.append((img, lab))
        polygon_total += local_poly

summary = pd.DataFrame([{
    "source_images": len(images),
    "valid_pairs": len(valid_pairs),
    "polygon_count": polygon_total,
    "missing_label": missing,
    "bad_format": bad,
}])

summary.to_csv(src / "source_all_check_summary.csv", index=False, encoding="utf-8-sig")

print(summary.to_string(index=False))
print("检查表:", src / "source_all_check_summary.csv")

if len(valid_pairs) < 100:
    raise SystemExit("有效样本过少，停止。")

if bad > 0:
    raise SystemExit("存在标签格式错误，停止。")
PY

run_one_seed () {
  SEED="$1"
  RUN_NAME="yolov8s_seg_img${IMGSZ}_seg517_seed${SEED}"
  DATASET_DIR="$BASE_DATASET_DIR/seed_${SEED}"
  OUT_DIR="$PROJECT_DIR/$RUN_NAME"

  echo "=================================================="
  echo "开始 seed=$SEED"
  echo "DATASET_DIR=$DATASET_DIR"
  echo "OUT_DIR=$OUT_DIR"
  echo "=================================================="

  mkdir -p "$OUT_DIR"

  echo "--------------------------------------------------"
  echo "随机划分 train/val/test"
  echo "--------------------------------------------------"

  python - <<PY
from pathlib import Path
import shutil
import random
import pandas as pd

src = Path("$SRC")
dst = Path("$DATASET_DIR")

seed = int("$SEED")
train_ratio = float("$TRAIN_RATIO")
val_ratio = float("$VAL_RATIO")

img_exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"]

if dst.exists():
    shutil.rmtree(dst)

for split in ["train", "valid", "test"]:
    (dst / "images" / split).mkdir(parents=True, exist_ok=True)
    (dst / "labels" / split).mkdir(parents=True, exist_ok=True)

img_dir = src / "images" / "all"
lab_dir = src / "labels" / "all"

images = []
for ext in img_exts:
    images.extend(img_dir.glob(f"*{ext}"))

pairs = []
for img in sorted(set(images)):
    lab = lab_dir / f"{img.stem}.txt"
    if lab.exists() and lab.read_text(encoding="utf-8", errors="ignore").strip():
        pairs.append((img, lab))

random.seed(seed)
random.shuffle(pairs)

n = len(pairs)
train_n = int(n * train_ratio)
val_n = int(n * val_ratio)
test_n = n - train_n - val_n

train_pairs = pairs[:train_n]
val_pairs = pairs[train_n:train_n + val_n]
test_pairs = pairs[train_n + val_n:]

split_map = {
    "train": train_pairs,
    "valid": val_pairs,
    "test": test_pairs,
}

rows = []

for split, items in split_map.items():
    for img, lab in items:
        shutil.copy2(img, dst / "images" / split / img.name)
        shutil.copy2(lab, dst / "labels" / split / lab.name)
        rows.append({
            "split": split,
            "image": img.name,
            "label": lab.name,
        })

data_yaml = f"""path: {dst}
train: images/train
val: images/valid
test: images/test

names:
  0: broken_strand
"""
(dst / "data.yaml").write_text(data_yaml, encoding="utf-8")
(dst / "classes.txt").write_text("broken_strand\\n", encoding="utf-8")

df = pd.DataFrame(rows)
df.to_csv(dst / "split_summary.csv", index=False, encoding="utf-8-sig")

print("总样本:", n)
print("train:", len(train_pairs))
print("valid:", len(val_pairs))
print("test:", len(test_pairs))
print("data.yaml:", dst / "data.yaml")
PY

  echo "--------------------------------------------------"
  echo "检查本轮划分后的标签格式"
  echo "--------------------------------------------------"

  python - <<PY
from pathlib import Path
import pandas as pd

root = Path("$DATASET_DIR")
splits = ["train", "valid", "test"]
img_exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"]

rows = []
fatal = False

for split in splits:
    img_dir = root / "images" / split
    lab_dir = root / "labels" / split

    images = []
    for ext in img_exts:
        images.extend(img_dir.glob(f"*{ext}"))

    images = sorted(set(images))
    labels = sorted(lab_dir.glob("*.txt"))

    missing = 0
    bad = 0
    polygons = 0

    for img in images:
        txt = lab_dir / f"{img.stem}.txt"
        if not txt.exists():
            missing += 1
            continue

        content = txt.read_text(encoding="utf-8", errors="ignore").strip()
        if not content:
            continue

        for line in content.splitlines():
            ps = line.strip().split()

            if len(ps) == 5 or len(ps) < 7 or (len(ps) - 1) % 2 != 0:
                bad += 1
                break

            try:
                cls = int(float(ps[0]))
                coords = [float(x) for x in ps[1:]]
            except Exception:
                bad += 1
                break

            if cls != 0 or any(x < 0 or x > 1 for x in coords):
                bad += 1
                break

            polygons += 1

    rows.append({
        "split": split,
        "images": len(images),
        "labels": len(labels),
        "polygons": polygons,
        "missing": missing,
        "bad": bad,
    })

    print(f"{split}: images={len(images)}, labels={len(labels)}, polygons={polygons}, missing={missing}, bad={bad}")

    if len(images) == 0 or polygons == 0 or missing > 0 or bad > 0:
        fatal = True

pd.DataFrame(rows).to_csv(root / "seg_check_summary.csv", index=False, encoding="utf-8-sig")

if fatal:
    raise SystemExit("本轮数据检查失败")
PY

  echo "--------------------------------------------------"
  echo "训练 YOLOv8s-seg seed=$SEED"
  echo "--------------------------------------------------"

  yolo segment train \
    model="$MODEL_PATH" \
    data="$DATASET_DIR/data.yaml" \
    imgsz="$IMGSZ" \
    epochs="$EPOCHS" \
    batch="$BATCH" \
    workers="$WORKERS" \
    device="$DEVICE" \
    seed="$SEED" \
    patience=35 \
    optimizer=AdamW \
    lr0=0.001 \
    lrf=0.01 \
    cos_lr=True \
    warmup_epochs=3 \
    close_mosaic=10 \
    mosaic=0.3 \
    mixup=0.0 \
    copy_paste=0.0 \
    cache=False \
    project="$PROJECT_DIR" \
    name="$RUN_NAME" \
    exist_ok=True \
    save=True \
    plots=True 2>&1 | tee "$OUT_DIR/terminal_train.log"

  echo "--------------------------------------------------"
  echo "验证 val seed=$SEED"
  echo "--------------------------------------------------"

  yolo segment val \
    model="$OUT_DIR/weights/best.pt" \
    data="$DATASET_DIR/data.yaml" \
    split=val \
    imgsz="$IMGSZ" \
    batch="$BATCH" \
    device="$DEVICE" \
    project="$PROJECT_DIR" \
    name="${RUN_NAME}_val_eval" \
    exist_ok=True \
    plots=True \
    save_json=True 2>&1 | tee "$OUT_DIR/terminal_val.log"

  echo "--------------------------------------------------"
  echo "验证 test seed=$SEED"
  echo "--------------------------------------------------"

  yolo segment val \
    model="$OUT_DIR/weights/best.pt" \
    data="$DATASET_DIR/data.yaml" \
    split=test \
    imgsz="$IMGSZ" \
    batch="$BATCH" \
    device="$DEVICE" \
    project="$PROJECT_DIR" \
    name="${RUN_NAME}_test_eval" \
    exist_ok=True \
    plots=True \
    save_json=True 2>&1 | tee "$OUT_DIR/terminal_test.log"

  echo "--------------------------------------------------"
  echo "保存 test 预测可视化 seed=$SEED"
  echo "--------------------------------------------------"

  yolo segment predict \
    model="$OUT_DIR/weights/best.pt" \
    source="$DATASET_DIR/images/test" \
    imgsz="$IMGSZ" \
    conf=0.20 \
    iou=0.60 \
    device="$DEVICE" \
    save=True \
    save_txt=True \
    save_conf=True \
    retina_masks=True \
    line_width=2 \
    project="$PROJECT_DIR" \
    name="${RUN_NAME}_test_predictions_conf020" \
    exist_ok=True 2>&1 | tee "$OUT_DIR/terminal_predict.log"

  find "$OUT_DIR/weights" -type f -name "epoch*.pt" -delete || true

  echo "seed=$SEED 完成"
}

for SEED in "${SEEDS[@]}"; do
  run_one_seed "$SEED"
done

echo "=================================================="
echo "Step 4: 汇总三轮 val/test 指标"
echo "=================================================="

python - <<'PY'
from pathlib import Path
import pandas as pd

project = Path("/root/autodl-tmp/runs/broken_strand_seg517_3runs")
seeds = [42, 43, 44]
imgsz = 640

def parse_log(log_path):
    if not log_path.exists():
        return {}

    text = log_path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()

    candidates = []
    for line in lines:
        s = line.strip()
        if s.startswith("all "):
            candidates.append(s)

    if not candidates:
        return {}

    last = candidates[-1]
    nums = []

    for p in last.split():
        try:
            nums.append(float(p))
        except Exception:
            pass

    result = {
        "raw_all_line": last
    }

    if len(nums) >= 10:
        result.update({
            "images": nums[0],
            "instances": nums[1],
            "box_p": nums[2],
            "box_r": nums[3],
            "box_map50": nums[4],
            "box_map50_95": nums[5],
            "mask_p": nums[6],
            "mask_r": nums[7],
            "mask_map50": nums[8],
            "mask_map50_95": nums[9],
        })

    return result

rows = []

for seed in seeds:
    run_name = f"yolov8s_seg_img{imgsz}_seg517_seed{seed}"
    out_dir = project / run_name

    row = {
        "seed": seed,
        "run_name": run_name,
        "out_dir": str(out_dir),
        "best_pt": str(out_dir / "weights" / "best.pt"),
        "prediction_dir": str(project / f"{run_name}_test_predictions_conf020"),
    }

    val_metrics = parse_log(out_dir / "terminal_val.log")
    test_metrics = parse_log(out_dir / "terminal_test.log")

    for k, v in val_metrics.items():
        row[f"val_{k}"] = v

    for k, v in test_metrics.items():
        row[f"test_{k}"] = v

    rows.append(row)

df = pd.DataFrame(rows)
summary_csv = project / "seg517_three_run_metrics_summary.csv"
df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

print("三轮详细结果：")
print(df.to_string(index=False))

metric_cols = [
    "val_box_map50", "val_box_map50_95", "val_mask_map50", "val_mask_map50_95",
    "test_box_map50", "test_box_map50_95", "test_mask_map50", "test_mask_map50_95",
    "val_box_p", "val_box_r", "val_mask_p", "val_mask_r",
    "test_box_p", "test_box_r", "test_mask_p", "test_mask_r",
]

stat_rows = []

for c in metric_cols:
    if c not in df.columns:
        continue

    vals = pd.to_numeric(df[c], errors="coerce").dropna()

    if len(vals) > 0:
        stat_rows.append({
            "metric": c,
            "mean": vals.mean(),
            "std": vals.std(ddof=1) if len(vals) > 1 else 0.0,
            "min": vals.min(),
            "max": vals.max(),
        })

stat = pd.DataFrame(stat_rows)
stat_csv = project / "seg517_three_run_metrics_mean_std.csv"
stat.to_csv(stat_csv, index=False, encoding="utf-8-sig")

print("\n三轮均值方差：")
print(stat.to_string(index=False))

print("\n汇总表:", summary_csv)
print("均值方差表:", stat_csv)

# 自动选择 test_mask_map50 最高的模型
if "test_mask_map50" in df.columns:
    tmp = df.copy()
    tmp["test_mask_map50_num"] = pd.to_numeric(tmp["test_mask_map50"], errors="coerce")
    best = tmp.sort_values("test_mask_map50_num", ascending=False).iloc[0]
    best_info = project / "best_model_by_test_mask_map50.txt"
    best_info.write_text(
        f"best_seed={int(best['seed'])}\n"
        f"best_run_name={best['run_name']}\n"
        f"best_pt={best['best_pt']}\n"
        f"test_mask_map50={best.get('test_mask_map50', '')}\n"
        f"test_mask_map50_95={best.get('test_mask_map50_95', '')}\n"
        f"prediction_dir={best['prediction_dir']}\n",
        encoding="utf-8"
    )

    print("\n最佳模型:")
    print(best_info.read_text(encoding="utf-8"))
PY

echo "=================================================="
echo "全部完成"
echo "项目目录：$PROJECT_DIR"
echo "三轮指标汇总：$PROJECT_DIR/seg517_three_run_metrics_summary.csv"
echo "均值方差表：$PROJECT_DIR/seg517_three_run_metrics_mean_std.csv"
echo "最佳模型记录：$PROJECT_DIR/best_model_by_test_mask_map50.txt"
echo ""
echo "预测图目录："
echo "$PROJECT_DIR/yolov8s_seg_img640_seg517_seed42_test_predictions_conf020"
echo "$PROJECT_DIR/yolov8s_seg_img640_seg517_seed43_test_predictions_conf020"
echo "$PROJECT_DIR/yolov8s_seg_img640_seg517_seed44_test_predictions_conf020"
echo "=================================================="
