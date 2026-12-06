from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import yaml


ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

BASE_YAML = Path(
    os.getenv(
        "BASE_YAML",
        str(
            ROOT
            / "stage9b2_leakage_free_baseline_datasets"
            / "segment"
            / "data.yaml"
        ),
    )
)

HN_ADDED_CSV = (
    RUNS
    / "stage10a0_prototype_data_and_hard_negative_audit"
    / "identified_hn_added_training_images.csv"
)

HN_EXACT_DUP_CSV = (
    RUNS
    / "stage10a025_hn_duplicate_overlap_and_control_feasibility_audit"
    / "hn_exact_duplicate_groups.csv"
)

FIXED_TEST_CSV = (
    RUNS
    / "stage9b2b_matched_seed_system_ablation_evaluation_v2"
    / "fixed_system_test_manifest.csv"
)

OUT = RUNS / "stage10a05_controlled_hn_datasets"

RANDOM_SEED = int(os.getenv("RANDOM_SEED", "20260802"))
CONTROL_EXTRA_COUNT = 83
UNIQUE_HN_COUNT = 63
ORDINARY_FILL_COUNT = 20

VERSION = "stage10a05_v1_20260802"

IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

VARIANTS = {
    "C0_random_negative_exposure_control": {
        "description": (
            "Base 429 unique images plus 83 repeated exposures "
            "of ordinary baseline negatives."
        ),
    },
    "C1_unique_hn_exposure_matched": {
        "description": (
            "Base 429 unique images plus 63 unique hard negatives "
            "and 20 repeated ordinary-negative exposures."
        ),
    },
    "C2_original_weighted_hn_reproduction": {
        "description": (
            "Base 429 unique images plus 63 unique hard negatives "
            "and the original 20 targeted HN re-exposures "
            "(10 HN images repeated twice)."
        ),
    },
}


def read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)

    value = yaml.safe_load(
        path.read_text(encoding="utf-8")
    )

    if not isinstance(value, dict):
        raise ValueError(f"YAML不是字典：{path}")

    return value


def write_yaml(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            value,
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.unlink(missing_ok=True)
        return

    fields: list[str] = []

    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def dataset_root(
    yaml_path: Path,
    data: dict[str, Any],
) -> Path:
    value = data.get("path")

    if value is None:
        return yaml_path.parent.resolve()

    path = Path(str(value)).expanduser()

    if not path.is_absolute():
        path = yaml_path.parent / path

    return path.resolve()


def resolve_existing(
    value: str | Path,
    anchors: Iterable[Path],
) -> Path:
    raw = Path(str(value)).expanduser()
    candidates: list[Path] = []

    if raw.is_absolute():
        candidates.append(raw)
    else:
        for anchor in anchors:
            candidates.append(anchor / raw)

    for candidate in candidates:
        if candidate.exists():
            return candidate.absolute()

    raise FileNotFoundError(
        f"无法解析路径：{value}\n"
        + "\n".join(str(path) for path in candidates)
    )


def list_images(
    entry: Any,
    yaml_path: Path,
    data: dict[str, Any],
) -> list[Path]:
    if entry is None:
        return []

    if isinstance(entry, (list, tuple)):
        output: list[Path] = []

        for item in entry:
            output.extend(
                list_images(
                    item,
                    yaml_path,
                    data,
                )
            )

        return sorted(
            {
                path.resolve()
                for path in output
            }
        )

    root = dataset_root(
        yaml_path,
        data,
    )
    path = resolve_existing(
        str(entry),
        [root, yaml_path.parent],
    )

    if path.is_dir():
        return sorted(
            {
                candidate.resolve()
                for candidate in path.rglob("*")
                if candidate.is_file()
                and candidate.suffix.lower() in IMAGE_SUFFIXES
            }
        )

    if path.is_file() and path.suffix.lower() == ".txt":
        output: list[Path] = []

        for line in path.read_text(
            encoding="utf-8",
            errors="ignore",
        ).splitlines():
            line = line.strip()

            if not line:
                continue

            output.append(
                resolve_existing(
                    line,
                    [
                        path.parent,
                        root,
                        yaml_path.parent,
                    ],
                ).resolve()
            )

        return sorted(set(output))

    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
        return [path.resolve()]

    raise ValueError(f"不支持的数据集入口：{path}")


def label_path(image_path: Path) -> Path | None:
    parts = list(image_path.parts)
    candidates: list[Path] = []

    for index, part in enumerate(parts):
        if part.lower() != "images":
            continue

        label_parts = parts.copy()
        label_parts[index] = "labels"
        candidates.append(
            Path(*label_parts).with_suffix(".txt")
        )

    candidates.extend(
        [
            image_path.parent.parent
            / "labels"
            / image_path.parent.name
            / f"{image_path.stem}.txt",
            image_path.parent
            / f"{image_path.stem}.txt",
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    return None


def label_info(image_path: Path) -> dict[str, Any]:
    path = label_path(image_path)

    if path is None:
        return {
            "label_path": "",
            "label_status": "missing_negative",
            "instance_count": 0,
            "is_positive": 0,
        }

    lines = [
        line.strip()
        for line in path.read_text(
            encoding="utf-8",
            errors="ignore",
        ).splitlines()
        if line.strip()
    ]

    valid = [
        line
        for line in lines
        if len(line.split()) >= 5
    ]

    return {
        "label_path": str(path),
        "label_status": (
            "positive"
            if valid
            else "empty_negative"
        ),
        "instance_count": len(valid),
        "is_positive": int(bool(valid)),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            block = file.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def canonical_key(filename: str) -> str:
    stem = Path(filename).stem.lower()

    stem = re.sub(
        r"(?:_(?:jpg|jpeg|png|bmp|webp))?\.rf\.[0-9a-f]+$",
        "",
        stem,
    )
    stem = re.sub(
        r"_(?:jpg|jpeg|png|bmp|webp)$",
        "",
        stem,
    )

    return stem


def scene_key(filename: str) -> str:
    stem = Path(filename).stem

    for pattern in [
        r"^hardneg_patch_\d+_(.+?)_x\d+_y\d+$",
        r"^(.+?)_x\d+_y\d+$",
    ]:
        match = re.match(pattern, stem)

        if match:
            return match.group(1).lower()

    match = re.search(
        r"(\d{10,}-ganta)",
        stem,
        flags=re.IGNORECASE,
    )

    if match:
        return match.group(1).lower()

    return canonical_key(filename)


def safe_name(
    source: Path,
    prefix: str,
    index: int,
) -> str:
    return (
        f"{prefix}_{index:04d}_"
        f"{source.stem}{source.suffix.lower()}"
    )


def symlink_file(
    source: Path,
    destination: Path,
) -> None:
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if destination.exists() or destination.is_symlink():
        destination.unlink()

    destination.symlink_to(
        source.resolve()
    )


def create_label(
    source_image: Path,
    destination_label: Path,
) -> str:
    destination_label.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    source_label = label_path(source_image)

    if source_label is None:
        destination_label.write_text(
            "",
            encoding="utf-8",
        )
        return "explicit_empty_from_missing"

    content = source_label.read_text(
        encoding="utf-8",
        errors="ignore",
    )

    if content.strip():
        symlink_file(
            source_label,
            destination_label,
        )
        return "positive_label_symlink"

    destination_label.write_text(
        "",
        encoding="utf-8",
    )
    return "explicit_empty_from_empty"


def load_base_dataset() -> dict[str, Any]:
    data = read_yaml(BASE_YAML)

    return {
        "data": data,
        "root": dataset_root(BASE_YAML, data),
        "splits": {
            split: list_images(
                data.get(split),
                BASE_YAML,
                data,
            )
            for split in ["train", "val", "test"]
        },
    }


def load_unique_hn() -> list[dict[str, Any]]:
    rows = read_csv(HN_ADDED_CSV)
    unique: dict[str, dict[str, Any]] = {}

    for row in rows:
        path = Path(row["image_path"]).resolve()

        if not path.is_file():
            raise FileNotFoundError(path)

        file_hash = sha256(path)

        if file_hash not in unique:
            unique[file_hash] = {
                "image": path.name,
                "image_path": str(path),
                "sha256": file_hash,
                "scene_key": scene_key(path.name),
            }

    output = sorted(
        unique.values(),
        key=lambda row: (
            row["scene_key"],
            row["image"],
        ),
    )

    if len(output) != UNIQUE_HN_COUNT:
        raise RuntimeError(
            f"唯一HN应为{UNIQUE_HN_COUNT}张，当前为{len(output)}张"
        )

    for row in output:
        info = label_info(
            Path(row["image_path"])
        )

        if info["is_positive"]:
            raise RuntimeError(
                f"HN不应含正标签：{row['image_path']}"
            )

    return output


def load_original_weighted_hn_targets(
    unique_hn: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = read_csv(HN_EXACT_DUP_CSV)

    grouped: dict[str, dict[str, Any]] = {}

    for row in rows:
        path = Path(row["image_path"]).resolve()
        file_hash = sha256(path)

        grouped[file_hash] = {
            "image": path.name,
            "image_path": str(path),
            "sha256": file_hash,
            "scene_key": scene_key(path.name),
        }

    targets = sorted(
        grouped.values(),
        key=lambda row: row["image"],
    )

    if len(targets) != 10:
        raise RuntimeError(
            f"原始三倍HN目标应为10张，当前为{len(targets)}张"
        )

    unique_hashes = {
        row["sha256"]
        for row in unique_hn
    }

    missing = [
        row["image_path"]
        for row in targets
        if row["sha256"] not in unique_hashes
    ]

    if missing:
        raise RuntimeError(
            "原始加权HN不在唯一HN集合中：\n"
            + "\n".join(missing)
        )

    return targets


def load_fixed_test() -> list[dict[str, Any]]:
    rows = read_csv(FIXED_TEST_CSV)
    output: list[dict[str, Any]] = []

    for row in rows:
        path = Path(row["image_path"]).resolve()

        if not path.is_file():
            raise FileNotFoundError(path)

        output.append(
            {
                "image": path.name,
                "image_path": str(path),
                "sha256": sha256(path),
                "scene_key": scene_key(path.name),
                "gt": int(row["gt"]),
            }
        )

    if len(output) != 201:
        raise RuntimeError(
            f"固定测试集应为201张，当前为{len(output)}张"
        )

    return output


def select_ordinary_negative_controls(
    base_train: list[Path],
) -> tuple[
    list[Path],
    list[Path],
]:
    negatives = [
        path
        for path in base_train
        if label_info(path)["is_positive"] == 0
    ]

    if len(negatives) < CONTROL_EXTRA_COUNT:
        raise RuntimeError(
            f"普通负样本不足：{len(negatives)} < {CONTROL_EXTRA_COUNT}"
        )

    rng = random.Random(RANDOM_SEED)

    negatives = sorted(
        negatives,
        key=lambda path: (
            scene_key(path.name),
            path.name,
        ),
    )

    selected_83 = rng.sample(
        negatives,
        CONTROL_EXTRA_COUNT,
    )

    selected_20 = rng.sample(
        selected_83,
        ORDINARY_FILL_COUNT,
    )

    return (
        sorted(selected_83),
        sorted(selected_20),
    )


def make_entry(
    source: Path,
    role: str,
    exposure_index: int,
    source_group: str,
) -> dict[str, Any]:
    info = label_info(source)

    return {
        "source_image_path": str(source.resolve()),
        "source_image": source.name,
        "source_sha256": sha256(source),
        "source_scene_key": scene_key(source.name),
        "role": role,
        "source_group": source_group,
        "exposure_index": exposure_index,
        "is_positive": info["is_positive"],
        "instance_count": info["instance_count"],
        "source_label_status": info["label_status"],
    }


def build_train_plan(
    variant: str,
    base_train: list[Path],
    unique_hn: list[dict[str, Any]],
    ordinary_83: list[Path],
    ordinary_20: list[Path],
    original_weight_targets: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []

    for index, path in enumerate(
        sorted(base_train),
        start=1,
    ):
        plan.append(
            make_entry(
                path,
                role="base_unique",
                exposure_index=index,
                source_group="base",
            )
        )

    if variant == "C0_random_negative_exposure_control":
        for index, path in enumerate(
            ordinary_83,
            start=1,
        ):
            plan.append(
                make_entry(
                    path,
                    role="ordinary_negative_reexposure",
                    exposure_index=index,
                    source_group="ordinary_control",
                )
            )

    elif variant == "C1_unique_hn_exposure_matched":
        for index, row in enumerate(
            unique_hn,
            start=1,
        ):
            plan.append(
                make_entry(
                    Path(row["image_path"]),
                    role="unique_hn",
                    exposure_index=index,
                    source_group="hard_negative",
                )
            )

        for index, path in enumerate(
            ordinary_20,
            start=1,
        ):
            plan.append(
                make_entry(
                    path,
                    role="ordinary_negative_fill_reexposure",
                    exposure_index=index,
                    source_group="ordinary_control",
                )
            )

    elif variant == "C2_original_weighted_hn_reproduction":
        for index, row in enumerate(
            unique_hn,
            start=1,
        ):
            plan.append(
                make_entry(
                    Path(row["image_path"]),
                    role="unique_hn",
                    exposure_index=index,
                    source_group="hard_negative",
                )
            )

        exposure = 0

        for row in original_weight_targets:
            source = Path(row["image_path"])

            for repetition in [2, 3]:
                exposure += 1
                entry = make_entry(
                    source,
                    role="targeted_hn_reexposure",
                    exposure_index=exposure,
                    source_group="hard_negative_weighted",
                )
                entry["target_repetition_number"] = repetition
                plan.append(entry)

    else:
        raise KeyError(variant)

    if len(plan) != 512:
        raise RuntimeError(
            f"{variant}训练记录应为512，当前为{len(plan)}"
        )

    return plan


def materialize_split(
    destination_root: Path,
    split: str,
    source_images: list[Path],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for index, source in enumerate(
        sorted(source_images),
        start=1,
    ):
        filename = safe_name(
            source,
            prefix=f"{split}_base",
            index=index,
        )
        destination_image = (
            destination_root
            / "images"
            / split
            / filename
        )
        destination_label = (
            destination_root
            / "labels"
            / split
            / f"{Path(filename).stem}.txt"
        )

        symlink_file(
            source,
            destination_image,
        )
        label_action = create_label(
            source,
            destination_label,
        )
        info = label_info(source)

        rows.append(
            {
                "split": split,
                "destination_image_path": str(destination_image),
                "destination_label_path": str(destination_label),
                "source_image_path": str(source.resolve()),
                "source_image": source.name,
                "source_sha256": sha256(source),
                "source_scene_key": scene_key(source.name),
                "role": f"{split}_shared",
                "source_group": "base",
                "is_positive": info["is_positive"],
                "instance_count": info["instance_count"],
                "label_action": label_action,
            }
        )

    return rows


def materialize_train_plan(
    destination_root: Path,
    plan: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for index, entry in enumerate(
        plan,
        start=1,
    ):
        source = Path(
            entry["source_image_path"]
        )
        filename = safe_name(
            source,
            prefix=f"train_{entry['role']}",
            index=index,
        )
        destination_image = (
            destination_root
            / "images"
            / "train"
            / filename
        )
        destination_label = (
            destination_root
            / "labels"
            / "train"
            / f"{Path(filename).stem}.txt"
        )

        symlink_file(
            source,
            destination_image,
        )
        label_action = create_label(
            source,
            destination_label,
        )

        rows.append(
            {
                **entry,
                "split": "train",
                "destination_image_path": str(destination_image),
                "destination_label_path": str(destination_label),
                "destination_image": filename,
                "label_action": label_action,
            }
        )

    return rows


def verify_variant(
    variant: str,
    rows: list[dict[str, Any]],
    fixed_test: list[dict[str, Any]],
) -> dict[str, Any]:
    train = [
        row
        for row in rows
        if row["split"] == "train"
    ]
    val = [
        row
        for row in rows
        if row["split"] == "val"
    ]
    test = [
        row
        for row in rows
        if row["split"] == "test"
    ]

    fixed_hashes = {
        row["sha256"]
        for row in fixed_test
    }
    fixed_names = {
        row["image"].lower()
        for row in fixed_test
    }
    fixed_normal_scenes = {
        row["scene_key"]
        for row in fixed_test
        if row["gt"] == 3
    }

    leakage_rows = []

    for row in train + val:
        reasons = []

        if row["source_sha256"] in fixed_hashes:
            reasons.append("identical_sha256")

        if row["source_image"].lower() in fixed_names:
            reasons.append("same_basename")

        if (
            row["source_scene_key"]
            in fixed_normal_scenes
        ):
            reasons.append("same_normal_test_scene")

        if reasons:
            leakage_rows.append(
                {
                    "variant": variant,
                    "split": row["split"],
                    "source_image_path": row["source_image_path"],
                    "reasons": "|".join(reasons),
                }
            )

    if leakage_rows:
        write_csv(
            OUT
            / variant
            / "leakage_failure.csv",
            leakage_rows,
        )
        raise RuntimeError(
            f"{variant}与固定测试集存在泄漏"
        )

    destination_paths = [
        row["destination_image_path"]
        for row in rows
    ]

    if len(destination_paths) != len(set(destination_paths)):
        raise RuntimeError(
            f"{variant}输出文件名不唯一"
        )

    missing_labels = [
        row["destination_label_path"]
        for row in rows
        if not Path(
            row["destination_label_path"]
        ).is_file()
    ]

    if missing_labels:
        raise RuntimeError(
            f"{variant}仍有缺失标签：{len(missing_labels)}"
        )

    return {
        "variant": variant,
        "train_records": len(train),
        "train_unique_source_sha256": len(
            {
                row["source_sha256"]
                for row in train
            }
        ),
        "train_positive_records": sum(
            int(row["is_positive"])
            for row in train
        ),
        "train_negative_records": sum(
            int(row["is_positive"]) == 0
            for row in train
        ),
        "train_unique_positive_sources": len(
            {
                row["source_sha256"]
                for row in train
                if int(row["is_positive"]) == 1
            }
        ),
        "train_unique_negative_sources": len(
            {
                row["source_sha256"]
                for row in train
                if int(row["is_positive"]) == 0
            }
        ),
        "train_hn_records": sum(
            row["source_group"].startswith(
                "hard_negative"
            )
            for row in train
        ),
        "train_unique_hn_sources": len(
            {
                row["source_sha256"]
                for row in train
                if row["source_group"].startswith(
                    "hard_negative"
                )
            }
        ),
        "ordinary_control_records": sum(
            row["source_group"]
            == "ordinary_control"
            for row in train
        ),
        "targeted_hn_reexposure_records": sum(
            row["role"]
            == "targeted_hn_reexposure"
            for row in train
        ),
        "val_records": len(val),
        "test_records": len(test),
        "all_labels_explicit": True,
        "fixed_test_leakage": 0,
    }


def main() -> None:
    print("=" * 118)
    print("Stage 10A-0.5 统一受控HN数据集重建")
    print("=" * 118)
    print(f"脚本版本：{VERSION}")
    print(f"随机种子：{RANDOM_SEED}")
    print(f"基线YAML：{BASE_YAML}")
    print(f"输出目录：{OUT}")

    for required in [
        BASE_YAML,
        HN_ADDED_CSV,
        HN_EXACT_DUP_CSV,
        FIXED_TEST_CSV,
    ]:
        if not required.is_file():
            raise FileNotFoundError(required)

    if OUT.exists():
        shutil.rmtree(OUT)

    OUT.mkdir(parents=True, exist_ok=True)

    base = load_base_dataset()
    base_train = base["splits"]["train"]
    base_val = base["splits"]["val"]
    base_test = base["splits"]["test"]

    if (
        len(base_train) != 429
        or len(base_val) != 51
        or len(base_test) != 62
    ):
        raise RuntimeError(
            "基线数据量与正式记录不一致："
            f"train={len(base_train)}, "
            f"val={len(base_val)}, "
            f"test={len(base_test)}"
        )

    base_positive = sum(
        label_info(path)["is_positive"]
        for path in base_train
    )
    base_negative = len(base_train) - base_positive

    if base_positive != 280 or base_negative != 149:
        raise RuntimeError(
            "基线正负组成不一致："
            f"positive={base_positive}, negative={base_negative}"
        )

    unique_hn = load_unique_hn()
    original_weight_targets = (
        load_original_weighted_hn_targets(
            unique_hn
        )
    )
    fixed_test = load_fixed_test()

    ordinary_83, ordinary_20 = (
        select_ordinary_negative_controls(
            base_train
        )
    )

    write_csv(
        OUT / "selected_ordinary_negative_controls_83.csv",
        [
            {
                "selection_group": "ordinary_83",
                "image_path": str(path),
                "image": path.name,
                "sha256": sha256(path),
                "scene_key": scene_key(path.name),
            }
            for path in ordinary_83
        ],
    )
    write_csv(
        OUT / "selected_ordinary_negative_fill_20.csv",
        [
            {
                "selection_group": "ordinary_20",
                "image_path": str(path),
                "image": path.name,
                "sha256": sha256(path),
                "scene_key": scene_key(path.name),
            }
            for path in ordinary_20
        ],
    )
    write_csv(
        OUT / "unique_hard_negatives_63.csv",
        unique_hn,
    )
    write_csv(
        OUT / "original_weighted_hn_targets_10.csv",
        original_weight_targets,
    )

    summary_rows: list[dict[str, Any]] = []
    variant_reports: dict[str, Any] = {}

    source_names = base["data"].get(
        "names",
        {0: "broken_strand"},
    )

    for variant, definition in VARIANTS.items():
        print("\n" + "-" * 118)
        print(f"构建：{variant}")
        print("-" * 118)

        variant_root = OUT / variant
        variant_root.mkdir(
            parents=True,
            exist_ok=True,
        )

        plan = build_train_plan(
            variant,
            base_train,
            unique_hn,
            ordinary_83,
            ordinary_20,
            original_weight_targets,
        )

        train_rows = materialize_train_plan(
            variant_root,
            plan,
        )
        val_rows = materialize_split(
            variant_root,
            "val",
            base_val,
        )
        test_rows = materialize_split(
            variant_root,
            "test",
            base_test,
        )
        all_rows = (
            train_rows
            + val_rows
            + test_rows
        )

        data_yaml = {
            "path": str(variant_root),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": source_names,
        }

        if "nc" in base["data"]:
            data_yaml["nc"] = base["data"]["nc"]

        write_yaml(
            variant_root / "data.yaml",
            data_yaml,
        )
        write_csv(
            variant_root / "dataset_manifest.csv",
            all_rows,
        )
        write_csv(
            variant_root / "train_exposure_plan.csv",
            train_rows,
        )

        summary = verify_variant(
            variant,
            all_rows,
            fixed_test,
        )
        summary["description"] = definition["description"]
        summary["data_yaml"] = str(
            variant_root / "data.yaml"
        )

        summary_rows.append(summary)
        variant_reports[variant] = summary

        print(
            f"train={summary['train_records']} | "
            f"unique_sources="
            f"{summary['train_unique_source_sha256']} | "
            f"positive_records="
            f"{summary['train_positive_records']} | "
            f"negative_records="
            f"{summary['train_negative_records']} | "
            f"unique_HN="
            f"{summary['train_unique_hn_sources']} | "
            f"HN_records="
            f"{summary['train_hn_records']} | "
            f"ordinary_control="
            f"{summary['ordinary_control_records']} | "
            f"targeted_HN_reexposure="
            f"{summary['targeted_hn_reexposure_records']}"
        )
        print(f"YAML：{variant_root / 'data.yaml'}")

    write_csv(
        OUT / "controlled_dataset_summary.csv",
        summary_rows,
    )

    consistency = {
        "all_variants_train_records_equal": (
            len(
                {
                    row["train_records"]
                    for row in summary_rows
                }
            )
            == 1
        ),
        "all_variants_positive_records_equal": (
            len(
                {
                    row["train_positive_records"]
                    for row in summary_rows
                }
            )
            == 1
        ),
        "all_variants_val_records_equal": (
            len(
                {
                    row["val_records"]
                    for row in summary_rows
                }
            )
            == 1
        ),
        "all_variants_test_records_equal": (
            len(
                {
                    row["test_records"]
                    for row in summary_rows
                }
            )
            == 1
        ),
        "all_labels_explicit": all(
            row["all_labels_explicit"]
            for row in summary_rows
        ),
        "all_fixed_test_leakage_zero": all(
            row["fixed_test_leakage"] == 0
            for row in summary_rows
        ),
    }

    report = {
        "experiment": (
            "Stage 10A-0.5 controlled hard-negative "
            "dataset reconstruction"
        ),
        "script_version": VERSION,
        "random_seed": RANDOM_SEED,
        "design": {
            "shared_base_unique_images": 429,
            "shared_positive_unique_images": 280,
            "shared_ordinary_negative_unique_images": 149,
            "train_records_each_variant": 512,
            "control_extra_exposures": 83,
            "unique_hard_negatives": 63,
            "ordinary_fill_exposures_in_C1": 20,
            "targeted_hn_reexposures_in_C2": 20,
            "validation_records": 51,
            "test_records": 62,
        },
        "variants": VARIANTS,
        "variant_summaries": variant_reports,
        "consistency_checks": consistency,
        "interpretation": {
            "C0_vs_C1": (
                "Effect of replacing 63 ordinary-negative repeat "
                "exposures with 63 unique hard-negative images, "
                "while total training records remain fixed."
            ),
            "C1_vs_C2": (
                "Effect of directing the remaining 20 repeat "
                "exposures to the original 10 hard negatives "
                "instead of ordinary negatives."
            ),
        },
    }

    write_json(
        OUT / "stage10a05_controlled_dataset_report.json",
        report,
    )

    print("\n" + "=" * 118)
    print("Stage 10A-0.5 一致性审计")
    print("=" * 118)

    for key, value in consistency.items():
        print(f"{key}={value}")

    if not all(consistency.values()):
        raise RuntimeError(
            "受控数据集一致性检查未全部通过"
        )

    print("\n" + "=" * 118)
    print("Stage 10A-0.5 重建完成")
    print("=" * 118)

    for row in summary_rows:
        print(
            f"{row['variant']} | "
            f"train={row['train_records']} | "
            f"positive={row['train_positive_records']} | "
            f"negative={row['train_negative_records']} | "
            f"unique_HN={row['train_unique_hn_sources']} | "
            f"HN_records={row['train_hn_records']} | "
            f"ordinary_control={row['ordinary_control_records']} | "
            f"targeted_HN_reexposure="
            f"{row['targeted_hn_reexposure_records']}"
        )

    print("\n结果目录：", OUT)
    print(OUT / "controlled_dataset_summary.csv")
    print(OUT / "stage10a05_controlled_dataset_report.json")


if __name__ == "__main__":
    main()
