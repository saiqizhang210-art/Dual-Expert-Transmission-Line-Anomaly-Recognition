#!/bin/bash
set -e
set -o pipefail

echo "=================================================="
echo "broken_strand 负样本增强实验：517正样本 + 非断股空标签负样本"
echo "三轮随机训练：seed 42 / 43 / 44"
echo "=================================================="

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# 正样本：517张断股mask数据
POS_SRC="/root/autodl-tmp/broken_strand_seg_all_labeled"

# 负样本来源1：之前负样本测试生成的非断股图片
NEG_EXISTING="/root/autodl-tmp/broken_strand_negative_test/images/all"

# 负样本来源2：原始三类检测数据集，不含class0的图片会被提取为负样本
ORIG_DATASET="/root/autodl-tmp/final_yolo_dataset_3class_rebalanced"

NEG_POOL="/root/autodl-tmp/broken_strand_negative_pool_for_training"

BASE_DATASET_DIR="/root/autodl-tmp/seg517_negative_aware_3runs_datasets"
PROJECT_DIR="/root/autodl-tmp/runs/seg517_negative_aware_3runs"

# 优先使用你当前517正样本训练出的最佳模型
INIT_MODEL="/root/autodl-tmp/runs/broken_strand_seg517_3runs/yolov8s_seg_img640_seg517_seed43/weights/best.pt"

# 如果上面不存在，则用本地yolov8s-seg.pt
FALLBACK_MODEL="/root/autodl-tmp/pretrained/yolov8s-seg.pt"

IMGSZ=640
EPOCHS=80
BATCH=8
WORKERS=4
DEVICE=0

POS_TRAIN_RATIO=0.80
POS_VAL_RATIO=0.10

NEG_TRAIN_N=160
NEG_VAL_N=50

SEEDS=(42 43 44)

mkdir -p "$NEG_POOL/images/all"
mkdir -p "$BASE_DATASET_DIR"
mkdir -p "$PROJECT_DIR"

if [ ! -d "$POS_SRC/images/all" ]; then
  echo "错误：找不到正样本目录：$POS_SRC/images/all"
  exit 1
fi

if [ ! -d "$POS_SRC/labels/all" ]; then
  echo "错误：找不到正样本标签目录：$POS_SRC/labels/all"
  exit 1
fi

echo "=================================================="
echo "Step 1: 检查环境"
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
echo "Step 2: 选择初始化模型"
echo "=================================================="

if [ -f "$INIT_MODEL" ]; then
  MODEL_ARG="$INIT_MODEL"
  PRETRAIN_FLAG=""
  echo "使用517正样本最佳模型继续训练：$MODEL_ARG"
elif [ -f "$FALLBACK_MODEL" ]; then
  MODEL_ARG="$FALLBACK_MODEL"
  PRETRAIN_FLAG=""
  echo "使用本地预训练模型：$MODEL_ARG"
else
  MODEL_ARG="yolov8s-seg.yaml"
  PRETRAIN_FLAG="pretrained=False"
  echo "未找到best.pt或yolov8s-seg.pt，使用yolov8s-seg.yaml从零训练"
fi

echo "MODEL_ARG=$MODEL_ARG"

echo "=================================================="
echo "Step 3: 准备负样本池"
echo "=================================================="

python - <<'PY'
from pathlib import Path
import shutil
import pandas as pd

neg_existing = Path("/root/autodl-tmp/broken_strand_negative_test/images/all")
orig = Path("/root/autodl-tmp/final_yolo_dataset_3class_rebalanced")
out = Path("/root/autodl-tmp/broken_strand_negative_pool_for_training")

img_out = out / "images" / "all"
img_out.mkdir(parents=True, exist_ok=True)

img_exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"]

# 清空旧负样本池
for p in img_out.glob("*"):
    if p.is_file():
        p.unlink()

rows = []
used = set()

def unique_name(name):
    p = Path(name)
    if name not in used:
        used.add(name)
        return name
    i = 1
    while True:
        nn = f"{p.stem}_dup{i}{p.suffix}"
        if nn not in used:
            used.add(nn)
            return nn
        i += 1

# 优先使用已有负样本池
if neg_existing.exists():
    images = []
    for ext in img_exts:
        images.extend(neg_existing.glob(f"*{ext}"))

    for img in sorted(set(images)):
        out_name = unique_name(img.name)
        dst = img_out / out_name
        shutil.copy2(img, dst)
        rows.append({
            "source": "existing_negative_test_pool",
            "source_image": str(img),
            "output_image": str(dst),
        })

# 如果已有池为空，则从原始三类数据集中提取不含class0的图片
if len(rows) == 0:
    if not orig.exists():
        raise SystemExit("没有已有负样本池，也找不到原始三类数据集。")

    splits = ["train", "valid", "val", "test"]

    for split in splits:
        img_dir = orig / "images" / split
        lab_dir = orig / "labels" / split

        if not img_dir.exists():
            continue

        images = []
        for ext in img_exts:
            images.extend(img_dir.glob(f"*{ext}"))

        for img in sorted(set(images)):
            lab = lab_dir / f"{img.stem}.txt"

            has_broken = False

            if lab.exists():
                content = lab.read_text(encoding="utf-8", errors="ignore").strip()
                if content:
                    for line in content.splitlines():
                        ps = line.strip().split()
                        if not ps:
                            continue
                        try:
                            cls = int(float(ps[0]))
                            if cls == 0:
                                has_broken = True
                                break
                        except Exception:
                            pass

            if not has_broken:
                out_name = unique_name(img.name)
                dst = img_out / out_name
                shutil.copy2(img, dst)
                rows.append({
                    "source": f"orig_no_class0_{split}",
                    "source_image": str(img),
                    "output_image": str(dst),
                })

df = pd.DataFrame(rows)
summary_csv = out / "negative_pool_summary.csv"
df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

print("负样本池图片数:", len(df))
if len(df):
    print(df["source"].value_counts().to_string())
print("负样本池目录:", img_out)
print("负样本池清单:", summary_csv)

if len(df) < 30:
    raise SystemExit("负样本太少，停止。")
PY

echo "=================================================="
echo "Step 4: 检查正样本标签格式"
echo "=================================================="

python - <<'PY'
from pathlib import Path
import pandas as pd

pos = Path("/root/autodl-tmp/broken_strand_seg_all_labeled")
img_dir = pos / "images" / "all"
lab_dir = pos / "labels" / "all"

img_exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"]

images = []
for ext in img_exts:
    images.extend(img_dir.glob(f"*{ext}"))

valid_pairs = []
bad = 0
missing = 0
poly_total = 0

for img in sorted(set(images)):
    lab = lab_dir / f"{img.stem}.txt"
    if not lab.exists():
        missing += 1
        continue

    content = lab.read_text(encoding="utf-8", errors="ignore").strip()
    if not content:
        continue

    ok = True
    local_poly = 0

    for line in content.splitlines():
        ps = line.strip().split()

        if len(ps) == 5 or len(ps) < 7 or (len(ps)-1) % 2 != 0:
            bad += 1
            ok = False
            break

        try:
            cls = int(float(ps[0]))
            coords = [float(x) for x in ps[1:]]
        except Exception:
            bad += 1
            ok = False
            break

        if cls != 0 or any(x < 0 or x > 1 for x in coords):
            bad += 1
            ok = False
            break

        local_poly += 1

    if ok and local_poly > 0:
        valid_pairs.append((img, lab))
        poly_total += local_poly

df = pd.DataFrame([{
    "positive_images": len(images),
    "valid_positive_pairs": len(valid_pairs),
    "polygon_count": poly_total,
    "missing_label": missing,
    "bad_format": bad,
}])

df.to_csv(pos / "positive_source_check_summary.csv", index=False, encoding="utf-8-sig")
print(df.to_string(index=False))

if bad > 0 or len(valid_pairs) < 100:
    raise SystemExit("正样本检查失败。")
PY

run_one_seed () {
  SEED="$1"
  RUN_NAME="yolov8s_seg_img${IMGSZ}_negaware_seed${SEED}"
  DATASET_DIR="$BASE_DATASET_DIR/seed_${SEED}"
  OUT_DIR="$PROJECT_DIR/$RUN_NAME"

  echo "=================================================="
  echo "开始负样本增强训练 seed=$SEED"
  echo "DATASET_DIR=$DATASET_DIR"
  echo "OUT_DIR=$OUT_DIR"
  echo "=================================================="

  mkdir -p "$OUT_DIR"

  echo "--------------------------------------------------"
  echo "构建本轮混合数据集"
  echo "--------------------------------------------------"

  python - <<PY
from pathlib import Path
import shutil
import random
import pandas as pd

seed = int("$SEED")

pos = Path("$POS_SRC")
neg = Path("$NEG_POOL")
dst = Path("$DATASET_DIR")

pos_train_ratio = float("$POS_TRAIN_RATIO")
pos_val_ratio = float("$POS_VAL_RATIO")

neg_train_n = int("$NEG_TRAIN_N")
neg_val_n = int("$NEG_VAL_N")

img_exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"]

if dst.exists():
    shutil.rmtree(dst)

# mixed train/valid/test
# pos-only eval
# neg-only eval
for split in ["train", "valid", "test", "valid_pos", "test_pos", "valid_neg", "test_neg"]:
    (dst / "images" / split).mkdir(parents=True, exist_ok=True)
    (dst / "labels" / split).mkdir(parents=True, exist_ok=True)

# 正样本对
pos_img_dir = pos / "images" / "all"
pos_lab_dir = pos / "labels" / "all"

pos_images = []
for ext in img_exts:
    pos_images.extend(pos_img_dir.glob(f"*{ext}"))

pos_pairs = []
for img in sorted(set(pos_images)):
    lab = pos_lab_dir / f"{img.stem}.txt"
    if lab.exists() and lab.read_text(encoding="utf-8", errors="ignore").strip():
        pos_pairs.append((img, lab))

# 负样本图片
neg_img_dir = neg / "images" / "all"

neg_images = []
for ext in img_exts:
    neg_images.extend(neg_img_dir.glob(f"*{ext}"))

neg_images = sorted(set(neg_images))

random.seed(seed)
random.shuffle(pos_pairs)
random.shuffle(neg_images)

# 正样本 80/10/10
n_pos = len(pos_pairs)
pos_train_n = int(n_pos * pos_train_ratio)
pos_val_n = int(n_pos * pos_val_ratio)

pos_train = pos_pairs[:pos_train_n]
pos_val = pos_pairs[pos_train_n:pos_train_n + pos_val_n]
pos_test = pos_pairs[pos_train_n + pos_val_n:]

# 负样本 160/50/rest，如果数量不足就按60/20/20
n_neg = len(neg_images)
if n_neg >= (neg_train_n + neg_val_n + 1):
    neg_train = neg_images[:neg_train_n]
    neg_val = neg_images[neg_train_n:neg_train_n + neg_val_n]
    neg_test = neg_images[neg_train_n + neg_val_n:]
else:
    nt = int(n_neg * 0.6)
    nv = int(n_neg * 0.2)
    neg_train = neg_images[:nt]
    neg_val = neg_images[nt:nt+nv]
    neg_test = neg_images[nt+nv:]

rows = []

def copy_pos(items, mixed_split, pure_split):
    for img, lab in items:
        out_name = "pos_" + img.name
        out_stem = Path(out_name).stem

        # mixed
        shutil.copy2(img, dst / "images" / mixed_split / out_name)
        shutil.copy2(lab, dst / "labels" / mixed_split / f"{out_stem}.txt")

        # pos-only
        shutil.copy2(img, dst / "images" / pure_split / out_name)
        shutil.copy2(lab, dst / "labels" / pure_split / f"{out_stem}.txt")

        rows.append({
            "type": "positive",
            "split": mixed_split,
            "pure_split": pure_split,
            "image": img.name,
            "output_name": out_name,
        })

def copy_neg(items, mixed_split, pure_split):
    for img in items:
        out_name = "neg_" + img.name
        out_stem = Path(out_name).stem

        # mixed empty label
        shutil.copy2(img, dst / "images" / mixed_split / out_name)
        (dst / "labels" / mixed_split / f"{out_stem}.txt").write_text("", encoding="utf-8")

        # neg-only empty label
        shutil.copy2(img, dst / "images" / pure_split / out_name)
        (dst / "labels" / pure_split / f"{out_stem}.txt").write_text("", encoding="utf-8")

        rows.append({
            "type": "negative",
            "split": mixed_split,
            "pure_split": pure_split,
            "image": img.name,
            "output_name": out_name,
        })

copy_pos(pos_train, "train", "train")
copy_pos(pos_val, "valid", "valid_pos")
copy_pos(pos_test, "test", "test_pos")

copy_neg(neg_train, "train", "train")
copy_neg(neg_val, "valid", "valid_neg")
copy_neg(neg_test, "test", "test_neg")

# data yaml: mixed
data_mixed = f"""path: {dst}
train: images/train
val: images/valid
test: images/test

names:
  0: broken_strand
"""
(dst / "data_mixed.yaml").write_text(data_mixed, encoding="utf-8")

# data yaml: positive-only eval
data_pos = f"""path: {dst}
train: images/train
val: images/valid_pos
test: images/test_pos

names:
  0: broken_strand
"""
(dst / "data_pos_eval.yaml").write_text(data_pos, encoding="utf-8")

(dst / "classes.txt").write_text("broken_strand\\n", encoding="utf-8")

df = pd.DataFrame(rows)
df.to_csv(dst / "split_summary.csv", index=False, encoding="utf-8-sig")

print("正样本总数:", n_pos)
print("负样本总数:", n_neg)
print("pos train/val/test:", len(pos_train), len(pos_val), len(pos_test))
print("neg train/val/test:", len(neg_train), len(neg_val), len(neg_test))
print("mixed train:", len(pos_train) + len(neg_train))
print("mixed valid:", len(pos_val) + len(neg_val))
print("mixed test:", len(pos_test) + len(neg_test))
print("data_mixed:", dst / "data_mixed.yaml")
print("data_pos_eval:", dst / "data_pos_eval.yaml")
PY

  echo "--------------------------------------------------"
  echo "检查本轮数据"
  echo "--------------------------------------------------"

  python - <<PY
from pathlib import Path
import pandas as pd

root = Path("$DATASET_DIR")
splits = ["train", "valid", "test", "valid_pos", "test_pos", "valid_neg", "test_neg"]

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
    empty = 0
    polygons = 0

    for img in images:
        txt = lab_dir / f"{img.stem}.txt"
        if not txt.exists():
            missing += 1
            continue

        content = txt.read_text(encoding="utf-8", errors="ignore").strip()

        if not content:
            empty += 1
            continue

        for line in content.splitlines():
            ps = line.strip().split()

            if len(ps) == 5 or len(ps) < 7 or (len(ps)-1) % 2 != 0:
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
        "empty_labels": empty,
        "polygons": polygons,
        "missing": missing,
        "bad": bad,
    })

    print(f"{split}: images={len(images)}, labels={len(labels)}, empty={empty}, polygons={polygons}, missing={missing}, bad={bad}")

    if len(images) == 0 or missing > 0 or bad > 0:
        fatal = True

pd.DataFrame(rows).to_csv(root / "seg_negaware_check_summary.csv", index=False, encoding="utf-8-sig")

if fatal:
    raise SystemExit("本轮数据检查失败")
PY

  echo "--------------------------------------------------"
  echo "训练负样本增强 YOLOv8s-seg seed=$SEED"
  echo "--------------------------------------------------"

  yolo segment train \
    model="$MODEL_ARG" \
    data="$DATASET_DIR/data_mixed.yaml" \
    imgsz="$IMGSZ" \
    epochs="$EPOCHS" \
    batch="$BATCH" \
    workers="$WORKERS" \
    device="$DEVICE" \
    seed="$SEED" \
    patience=30 \
    optimizer=AdamW \
    lr0=0.0005 \
    lrf=0.01 \
    cos_lr=True \
    warmup_epochs=3 \
    close_mosaic=8 \
    mosaic=0.2 \
    mixup=0.0 \
    copy_paste=0.0 \
    cache=False \
    project="$PROJECT_DIR" \
    name="$RUN_NAME" \
    exist_ok=True \
    save=True \
    plots=True \
    $PRETRAIN_FLAG 2>&1 | tee "$OUT_DIR/terminal_train.log"

  echo "--------------------------------------------------"
  echo "验证 mixed val/test seed=$SEED"
  echo "--------------------------------------------------"

  yolo segment val \
    model="$OUT_DIR/weights/best.pt" \
    data="$DATASET_DIR/data_mixed.yaml" \
    split=val \
    imgsz="$IMGSZ" \
    batch="$BATCH" \
    device="$DEVICE" \
    project="$PROJECT_DIR" \
    name="${RUN_NAME}_mixed_val_eval" \
    exist_ok=True \
    plots=True \
    save_json=True 2>&1 | tee "$OUT_DIR/terminal_mixed_val.log"

  yolo segment val \
    model="$OUT_DIR/weights/best.pt" \
    data="$DATASET_DIR/data_mixed.yaml" \
    split=test \
    imgsz="$IMGSZ" \
    batch="$BATCH" \
    device="$DEVICE" \
    project="$PROJECT_DIR" \
    name="${RUN_NAME}_mixed_test_eval" \
    exist_ok=True \
    plots=True \
    save_json=True 2>&1 | tee "$OUT_DIR/terminal_mixed_test.log"

  echo "--------------------------------------------------"
  echo "验证 positive-only test seed=$SEED"
  echo "--------------------------------------------------"

  yolo segment val \
    model="$OUT_DIR/weights/best.pt" \
    data="$DATASET_DIR/data_pos_eval.yaml" \
    split=test \
    imgsz="$IMGSZ" \
    batch="$BATCH" \
    device="$DEVICE" \
    project="$PROJECT_DIR" \
    name="${RUN_NAME}_pos_test_eval" \
    exist_ok=True \
    plots=True \
    save_json=True 2>&1 | tee "$OUT_DIR/terminal_pos_test.log"

  echo "--------------------------------------------------"
  echo "负样本 test 误检预测 conf=0.20 / 0.35 seed=$SEED"
  echo "--------------------------------------------------"

  for CONF in 0.20 0.35; do
    CONF_TAG=$(echo "$CONF" | sed 's/\.//g')
    yolo segment predict \
      model="$OUT_DIR/weights/best.pt" \
      source="$DATASET_DIR/images/test_neg" \
      imgsz="$IMGSZ" \
      conf="$CONF" \
      iou=0.60 \
      device="$DEVICE" \
      save=True \
      save_txt=True \
      save_conf=True \
      retina_masks=True \
      line_width=2 \
      project="$PROJECT_DIR" \
      name="${RUN_NAME}_neg_test_conf${CONF_TAG}" \
      exist_ok=True 2>&1 | tee "$OUT_DIR/terminal_neg_test_conf${CONF_TAG}.log"
  done

  find "$OUT_DIR/weights" -type f -name "epoch*.pt" -delete || true

  echo "seed=$SEED 完成"
}

for SEED in "${SEEDS[@]}"; do
  run_one_seed "$SEED"
done

echo "=================================================="
echo "Step 5: 汇总三轮结果"
echo "=================================================="

python - <<'PY'
from pathlib import Path
import pandas as pd

project = Path("/root/autodl-tmp/runs/seg517_negative_aware_3runs")
base_dataset = Path("/root/autodl-tmp/seg517_negative_aware_3runs_datasets")
seeds = [42, 43, 44]
imgsz = 640

img_exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"]

def parse_log(log_path):
    if not log_path.exists():
        return {}

    text = log_path.read_text(encoding="utf-8", errors="ignore")
    candidates = []

    for line in text.splitlines():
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

    res = {
        "raw_all_line": last
    }

    if len(nums) >= 10:
        res.update({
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

    return res

def count_negative_fp(seed, run_name, conf_tag):
    dataset_dir = base_dataset / f"seed_{seed}"
    neg_img_dir = dataset_dir / "images" / "test_neg"

    images = []
    for ext in img_exts:
        images.extend(neg_img_dir.glob(f"*{ext}"))
    images = sorted(set(images))

    total_images = len(images)

    pred_dir = project / f"{run_name}_neg_test_conf{conf_tag}"
    label_dir = pred_dir / "labels"

    images_with_fp = 0
    total_fp = 0
    confs = []

    for img in images:
        txt = label_dir / f"{img.stem}.txt"

        local = 0

        if txt.exists():
            content = txt.read_text(encoding="utf-8", errors="ignore").strip()

            if content:
                for line in content.splitlines():
                    ps = line.strip().split()
                    if len(ps) >= 8:
                        try:
                            c = float(ps[-1])
                            confs.append(c)
                            local += 1
                        except Exception:
                            pass

        if local > 0:
            images_with_fp += 1

        total_fp += local

    return {
        f"neg_conf{conf_tag}_total_images": total_images,
        f"neg_conf{conf_tag}_images_with_fp": images_with_fp,
        f"neg_conf{conf_tag}_fp_image_rate": images_with_fp / total_images if total_images else 0,
        f"neg_conf{conf_tag}_total_fp_instances": total_fp,
        f"neg_conf{conf_tag}_fp_per_image": total_fp / total_images if total_images else 0,
        f"neg_conf{conf_tag}_mean_fp_conf": sum(confs)/len(confs) if confs else 0,
        f"neg_conf{conf_tag}_max_fp_conf": max(confs) if confs else 0,
        f"neg_conf{conf_tag}_pred_dir": str(pred_dir),
    }

rows = []

for seed in seeds:
    run_name = f"yolov8s_seg_img{imgsz}_negaware_seed{seed}"
    out_dir = project / run_name

    row = {
        "seed": seed,
        "run_name": run_name,
        "out_dir": str(out_dir),
        "best_pt": str(out_dir / "weights" / "best.pt"),
    }

    mixed_val = parse_log(out_dir / "terminal_mixed_val.log")
    mixed_test = parse_log(out_dir / "terminal_mixed_test.log")
    pos_test = parse_log(out_dir / "terminal_pos_test.log")

    for k, v in mixed_val.items():
        row[f"mixed_val_{k}"] = v

    for k, v in mixed_test.items():
        row[f"mixed_test_{k}"] = v

    for k, v in pos_test.items():
        row[f"pos_test_{k}"] = v

    row.update(count_negative_fp(seed, run_name, "020"))
    row.update(count_negative_fp(seed, run_name, "035"))

    # 综合分数：保留正样本mask能力，同时惩罚负样本误检
    pos_m50 = row.get("pos_test_mask_map50", 0)
    fp_rate = row.get("neg_conf020_fp_image_rate", 1)
    row["selection_score"] = pos_m50 - 0.5 * fp_rate

    rows.append(row)

df = pd.DataFrame(rows)

summary_csv = project / "negaware_three_run_metrics_summary.csv"
df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

print("三轮详细结果：")
print(df.to_string(index=False))

metric_cols = [
    "mixed_test_box_map50", "mixed_test_box_map50_95",
    "mixed_test_mask_map50", "mixed_test_mask_map50_95",
    "pos_test_box_map50", "pos_test_box_map50_95",
    "pos_test_mask_map50", "pos_test_mask_map50_95",
    "pos_test_mask_p", "pos_test_mask_r",
    "neg_conf020_fp_image_rate", "neg_conf020_fp_per_image",
    "neg_conf035_fp_image_rate", "neg_conf035_fp_per_image",
    "selection_score",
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

stat_csv = project / "negaware_three_run_metrics_mean_std.csv"
stat.to_csv(stat_csv, index=False, encoding="utf-8-sig")

print("\n均值方差：")
print(stat.to_string(index=False))

# 选择最佳：综合考虑正样本mask和负样本误检
tmp = df.copy()
tmp["selection_score_num"] = pd.to_numeric(tmp["selection_score"], errors="coerce")
best = tmp.sort_values("selection_score_num", ascending=False).iloc[0]

best_info = project / "best_negaware_model.txt"
best_info.write_text(
    f"best_seed={int(best['seed'])}\n"
    f"best_run_name={best['run_name']}\n"
    f"best_pt={best['best_pt']}\n"
    f"pos_test_mask_map50={best.get('pos_test_mask_map50', '')}\n"
    f"pos_test_mask_map50_95={best.get('pos_test_mask_map50_95', '')}\n"
    f"neg_conf020_fp_image_rate={best.get('neg_conf020_fp_image_rate', '')}\n"
    f"neg_conf035_fp_image_rate={best.get('neg_conf035_fp_image_rate', '')}\n"
    f"selection_score={best.get('selection_score', '')}\n",
    encoding="utf-8"
)

print("\n最佳负样本增强模型：")
print(best_info.read_text(encoding="utf-8"))

print("汇总表:", summary_csv)
print("均值方差表:", stat_csv)
print("最佳模型记录:", best_info)
PY

echo "=================================================="
echo "全部完成"
echo "项目目录：$PROJECT_DIR"
echo "三轮结果：$PROJECT_DIR/negaware_three_run_metrics_summary.csv"
echo "均值方差：$PROJECT_DIR/negaware_three_run_metrics_mean_std.csv"
echo "最佳模型：$PROJECT_DIR/best_negaware_model.txt"
echo "=================================================="
