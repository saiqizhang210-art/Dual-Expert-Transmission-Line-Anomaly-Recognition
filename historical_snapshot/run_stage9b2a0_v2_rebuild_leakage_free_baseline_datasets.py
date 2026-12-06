from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Iterable

import yaml


ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

STAGE4 = RUNS / "stage4_parallel_branch_conflict_fusion_20260719_133424"
STAGE7C = RUNS / "stage7c_3seed_leakage_free_v3"

SEG_SOURCE_YAML = Path(
    os.getenv(
        "SEG_SOURCE_YAML",
        str(
            ROOT
            / "stage7b_rebuilt_base_seed44_20260719_162130"
            / "data.yaml"
        ),
    )
)
DET_SOURCE_YAML = Path(
    os.getenv(
        "DET_SOURCE_YAML",
        str(ROOT / "foreign_bird_large_2class_seed42" / "data.yaml"),
    )
)

OUT_ROOT = ROOT / "stage9b2_leakage_free_baseline_datasets"
REPORT_DIR = RUNS / "stage9b2a0_leakage_free_baseline_dataset_rebuild"

VERSION = "stage9b2a0_v2_20260802"

IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


def read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8") as file:
        value = yaml.safe_load(file)

    if not isinstance(value, dict):
        raise ValueError(f"YAML内容不是字典：{path}")

    return value


def write_yaml(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(
            value,
            file,
            allow_unicode=True,
            sort_keys=False,
        )


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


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

    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def class_names(data: dict[str, Any]) -> list[str]:
    names = data.get("names")

    if isinstance(names, list):
        return [str(value) for value in names]

    if isinstance(names, dict):
        return [
            str(names[key])
            for key in sorted(
                names,
                key=lambda value: int(value),
            )
        ]

    raise ValueError("数据集YAML缺少可识别的names字段")


def dataset_root(
    data_yaml: Path,
    data: dict[str, Any],
) -> Path:
    path_value = data.get("path")

    if path_value is None:
        return data_yaml.parent.resolve()

    root = Path(str(path_value)).expanduser()

    if not root.is_absolute():
        root = data_yaml.parent / root

    return root.resolve()


def resolve_path(
    value: str | Path,
    anchors: Iterable[Path],
) -> Path | None:
    raw = Path(str(value)).expanduser()

    candidates: list[Path] = []

    if raw.is_absolute():
        candidates.append(raw)
    else:
        for anchor in anchors:
            candidates.append(anchor / raw)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    return None


def list_images_from_entry(
    entry: Any,
    data_yaml: Path,
    data: dict[str, Any],
) -> list[Path]:
    if entry is None:
        return []

    if isinstance(entry, (list, tuple)):
        output: list[Path] = []

        for item in entry:
            output.extend(
                list_images_from_entry(
                    item,
                    data_yaml,
                    data,
                )
            )

        return sorted(set(output))

    root = dataset_root(data_yaml, data)

    path = resolve_path(
        str(entry),
        [
            root,
            data_yaml.parent,
        ],
    )

    if path is None:
        raise FileNotFoundError(
            f"无法解析数据集划分：{entry}\n"
            f"YAML：{data_yaml}\n"
            f"root：{root}"
        )

    if path.is_dir():
        return sorted(
            candidate.resolve()
            for candidate in path.rglob("*")
            if candidate.is_file()
            and candidate.suffix.lower() in IMAGE_SUFFIXES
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

            image_path = resolve_path(
                line,
                [
                    path.parent,
                    root,
                    data_yaml.parent,
                ],
            )

            if image_path is None:
                raise FileNotFoundError(
                    f"图像列表中的路径不存在：{line}\n"
                    f"列表：{path}"
                )

            output.append(image_path.resolve())

        return sorted(set(output))

    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
        return [path.resolve()]

    raise ValueError(
        f"不支持的数据集划分格式：{path}"
    )


def load_dataset(
    data_yaml: Path,
) -> dict[str, Any]:
    data = read_yaml(data_yaml)

    for split in ["train", "val", "test"]:
        if split not in data:
            raise ValueError(
                f"YAML缺少{split}字段：{data_yaml}"
            )

    splits = {
        split: list_images_from_entry(
            data[split],
            data_yaml,
            data,
        )
        for split in ["train", "val", "test"]
    }

    return {
        "yaml": data_yaml.resolve(),
        "data": data,
        "names": class_names(data),
        "root": dataset_root(data_yaml, data),
        "splits": splits,
    }


def scene_key(filename: str) -> str:
    stem = Path(filename).stem

    patterns = [
        r"^hardneg_patch_\d+_(.+?)_x\d+_y\d+$",
        r"^(.+?)_x\d+_y\d+$",
    ]

    for pattern in patterns:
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


def canonical_key(filename: str) -> str:
    stem = Path(filename).stem.lower()

    # Roboflow export:
    # broken994_jpg.rf.<hash>.jpg -> broken994
    stem = re.sub(
        r"(?:_(?:jpg|jpeg|png|bmp|webp))?\.rf\.[0-9a-f]+$",
        "",
        stem,
        flags=re.IGNORECASE,
    )

    # A few exports use a trailing encoded extension without ".rf".
    stem = re.sub(
        r"_(?:jpg|jpeg|png|bmp|webp)$",
        "",
        stem,
        flags=re.IGNORECASE,
    )

    return stem


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            block = file.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def load_fixed_system_test() -> dict[str, Any]:
    """
    Reconstruct the exact 201-image fixed system test set used by Stage 7C/9B:

      - 86 single-label anomaly images from Stage 4 test_branch_predictions.json
      - 115 independent normal images from Stage 6B, filtered by the
        Stage 7C scene-level test split

    Do not use all keys from seg_scores.json, because that cache contains
    additional development/evaluation images and is larger than 201.
    """
    anomaly_json = STAGE4 / "test_branch_predictions.json"

    if not anomaly_json.is_file():
        raise FileNotFoundError(anomaly_json)

    anomaly_rows = json.loads(
        anomaly_json.read_text(encoding="utf-8")
    )

    anomaly_paths: list[Path] = []

    for row in anomaly_rows:
        gt_classes = row.get("gt_classes", [])

        if len(gt_classes) != 1:
            continue

        image_path = Path(row["image_path"]).resolve()

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        anomaly_paths.append(image_path)

    anomaly_paths = sorted(set(anomaly_paths))

    if len(anomaly_paths) != 86:
        raise RuntimeError(
            f"固定异常测试集应为86张，当前解析到{len(anomaly_paths)}张"
        )

    split_path = STAGE7C / "normal_scene_split.json"

    if not split_path.is_file():
        raise FileNotFoundError(split_path)

    normal_split = json.loads(
        split_path.read_text(encoding="utf-8")
    )

    normal_test_scenes = {
        str(value).lower()
        for value in normal_split["test_scene_keys"]
    }

    stage6b_candidates = sorted(
        (
            path
            for path in STAGE4.glob("stage6b_true_normal_eval_*")
            if path.is_dir()
            and (path / "validation_normal_predictions.json").is_file()
            and (path / "test_normal_predictions.json").is_file()
        ),
        key=lambda path: path.stat().st_mtime,
    )

    if not stage6b_candidates:
        raise FileNotFoundError(
            f"没有找到Stage 6B正常样本预测目录：{STAGE4}"
        )

    stage6b = stage6b_candidates[-1]
    normal_paths: list[Path] = []

    for filename in [
        "validation_normal_predictions.json",
        "test_normal_predictions.json",
    ]:
        records = json.loads(
            (stage6b / filename).read_text(encoding="utf-8")
        )

        for row in records:
            if scene_key(str(row["image"])) not in normal_test_scenes:
                continue

            image_path = Path(row["image_path"]).resolve()

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            normal_paths.append(image_path)

    normal_paths = sorted(set(normal_paths))

    if len(normal_paths) != 115:
        raise RuntimeError(
            f"固定正常测试集应为115张，当前解析到{len(normal_paths)}张"
        )

    paths = sorted(set(anomaly_paths + normal_paths))

    if len(paths) != 201:
        raise RuntimeError(
            f"固定系统测试集应为201张，当前重建得到{len(paths)}张"
        )

    hashes: dict[str, list[str]] = {}

    for path in paths:
        value = sha256(path)
        hashes.setdefault(value, []).append(str(path))

    return {
        "paths": paths,
        "resolved_paths": {
            str(path)
            for path in paths
        },
        "basenames": {
            path.name.lower()
            for path in paths
        },
        "canonical_keys": {
            canonical_key(path.name)
            for path in paths
        },
        "hashes": set(hashes),
        "hash_to_paths": hashes,
        "normal_test_scenes": normal_test_scenes,
        "anomaly_count": len(anomaly_paths),
        "normal_count": len(normal_paths),
        "stage6b_dir": str(stage6b),
    }


def label_path_for_image(image_path: Path) -> Path | None:
    parts = list(image_path.parts)

    image_indices = [
        index
        for index, value in enumerate(parts)
        if value.lower() == "images"
    ]

    candidates: list[Path] = []

    for index in image_indices:
        label_parts = parts.copy()
        label_parts[index] = "labels"
        candidates.append(
            Path(*label_parts).with_suffix(".txt")
        )

    candidates.append(
        image_path.parent.parent
        / "labels"
        / image_path.parent.name
        / f"{image_path.stem}.txt"
    )

    candidates.append(
        image_path.parent
        / f"{image_path.stem}.txt"
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    return None


def removal_reasons(
    image_path: Path,
    fixed: dict[str, Any],
    file_hash: str,
) -> list[str]:
    reasons: list[str] = []

    if str(image_path.resolve()) in fixed["resolved_paths"]:
        reasons.append("exact_path")

    if image_path.name.lower() in fixed["basenames"]:
        reasons.append("same_basename")

    if canonical_key(image_path.name) in fixed["canonical_keys"]:
        reasons.append("same_canonical_source")

    if file_hash in fixed["hashes"]:
        reasons.append("identical_sha256")

    if scene_key(image_path.name) in fixed["normal_test_scenes"]:
        reasons.append("same_normal_test_scene")

    return reasons


def safe_symlink(
    source: Path,
    destination: Path,
) -> None:
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if destination.exists() or destination.is_symlink():
        destination.unlink()

    destination.symlink_to(source.resolve())


def rebuild_task_dataset(
    task: str,
    source: dict[str, Any],
    fixed: dict[str, Any],
) -> dict[str, Any]:
    destination_root = OUT_ROOT / task

    if destination_root.exists():
        shutil.rmtree(destination_root)

    destination_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    removed_rows: list[dict[str, Any]] = []
    kept_rows: list[dict[str, Any]] = []

    summary: dict[str, Any] = {
        "task": task,
        "source_yaml": str(source["yaml"]),
        "destination_root": str(destination_root),
        "names": source["names"],
    }

    split_counts: dict[str, dict[str, int]] = {}

    for split in ["train", "val", "test"]:
        images = source["splits"][split]
        kept_count = 0
        removed_count = 0

        for image_path in images:
            file_hash = sha256(image_path)

            # The model is fitted and selected using train and val.
            # Test is retained unchanged because it is only used after training.
            reasons = (
                removal_reasons(
                    image_path,
                    fixed,
                    file_hash,
                )
                if split in {"train", "val"}
                else []
            )

            row_base = {
                "task": task,
                "split": split,
                "image": image_path.name,
                "source_image_path": str(image_path),
                "canonical_key": canonical_key(
                    image_path.name
                ),
                "scene_key": scene_key(
                    image_path.name
                ),
                "sha256": file_hash,
            }

            if reasons:
                removed_count += 1

                removed_rows.append(
                    {
                        **row_base,
                        "reasons": "|".join(reasons),
                    }
                )

                continue

            destination_image = (
                destination_root
                / "images"
                / split
                / image_path.name
            )
            destination_label = (
                destination_root
                / "labels"
                / split
                / f"{image_path.stem}.txt"
            )

            safe_symlink(
                image_path,
                destination_image,
            )

            source_label = label_path_for_image(
                image_path
            )

            destination_label.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            if source_label is not None:
                safe_symlink(
                    source_label,
                    destination_label,
                )
                label_status = "symlinked"
            else:
                destination_label.write_text(
                    "",
                    encoding="utf-8",
                )
                label_status = "empty_negative_label"

            kept_count += 1

            kept_rows.append(
                {
                    **row_base,
                    "destination_image_path": str(
                        destination_image
                    ),
                    "destination_label_path": str(
                        destination_label
                    ),
                    "label_status": label_status,
                }
            )

        split_counts[split] = {
            "source_count": len(images),
            "kept_count": kept_count,
            "removed_count": removed_count,
        }

    if split_counts["train"]["kept_count"] == 0:
        raise RuntimeError(
            f"{task}过滤后训练集为空"
        )

    if split_counts["val"]["kept_count"] == 0:
        raise RuntimeError(
            f"{task}过滤后验证集为空"
        )

    source_data = source["data"]

    output_yaml = {
        "path": str(destination_root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": source_data["names"],
    }

    if "nc" in source_data:
        output_yaml["nc"] = source_data["nc"]

    output_yaml_path = destination_root / "data.yaml"

    write_yaml(
        output_yaml_path,
        output_yaml,
    )

    write_csv(
        REPORT_DIR / f"{task}_removed_leakage_items.csv",
        removed_rows,
    )
    write_csv(
        REPORT_DIR / f"{task}_kept_items.csv",
        kept_rows,
    )

    summary.update(
        {
            "output_yaml": str(output_yaml_path),
            "split_counts": split_counts,
            "removed_reason_counts": {},
        }
    )

    reason_counts: dict[str, int] = {}

    for row in removed_rows:
        for reason in row["reasons"].split("|"):
            reason_counts[reason] = (
                reason_counts.get(reason, 0) + 1
            )

    summary["removed_reason_counts"] = reason_counts

    return summary


def verify_rebuilt_dataset(
    summary: dict[str, Any],
    fixed: dict[str, Any],
) -> dict[str, Any]:
    dataset = load_dataset(
        Path(summary["output_yaml"])
    )

    verification: dict[str, Any] = {
        "task": summary["task"],
        "output_yaml": summary["output_yaml"],
    }

    for split in ["train", "val"]:
        overlap_counts = {
            "exact_path": 0,
            "same_basename": 0,
            "same_canonical_source": 0,
            "identical_sha256": 0,
            "same_normal_test_scene": 0,
        }

        for linked_path in dataset["splits"][split]:
            source_path = linked_path.resolve()
            file_hash = sha256(source_path)
            reasons = removal_reasons(
                source_path,
                fixed,
                file_hash,
            )

            for reason in reasons:
                overlap_counts[reason] += 1

        verification[f"{split}_count"] = len(
            dataset["splits"][split]
        )

        for key, value in overlap_counts.items():
            verification[
                f"{split}_{key}_overlap"
            ] = value

        if any(overlap_counts.values()):
            raise RuntimeError(
                f"{summary['task']}重建后的{split}"
                f"仍存在泄漏：{overlap_counts}"
            )

    verification["test_count"] = len(
        dataset["splits"]["test"]
    )

    return verification


def main() -> None:
    print("=" * 118)
    print("Stage 9B-2A0 V2 无泄漏基线数据集重建")
    print("=" * 118)
    print(f"脚本版本：{VERSION}")
    print(f"分割源YAML：{SEG_SOURCE_YAML}")
    print(f"检测源YAML：{DET_SOURCE_YAML}")
    print(f"输出数据集：{OUT_ROOT}")
    print(f"报告目录：{REPORT_DIR}")

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    fixed = load_fixed_system_test()

    print(
        f"\n固定系统测试集：{len(fixed['paths'])}张"
    )
    print(
        f"正常测试场景："
        f"{len(fixed['normal_test_scenes'])}个"
    )

    sources = {
        "segment": load_dataset(
            SEG_SOURCE_YAML
        ),
        "detect": load_dataset(
            DET_SOURCE_YAML
        ),
    }

    summaries: list[dict[str, Any]] = []
    verifications: list[dict[str, Any]] = []

    for task in ["segment", "detect"]:
        source = sources[task]

        print("\n" + "-" * 118)
        print(f"开始重建：{task}")
        print("-" * 118)
        print(
            f"源数据量：train={len(source['splits']['train'])}, "
            f"val={len(source['splits']['val'])}, "
            f"test={len(source['splits']['test'])}"
        )

        summary = rebuild_task_dataset(
            task,
            source,
            fixed,
        )
        verification = verify_rebuilt_dataset(
            summary,
            fixed,
        )

        summaries.append(summary)
        verifications.append(verification)

        counts = summary["split_counts"]

        print(
            f"重建后：train={counts['train']['kept_count']}"
            f"（移除{counts['train']['removed_count']}），"
            f"val={counts['val']['kept_count']}"
            f"（移除{counts['val']['removed_count']}），"
            f"test={counts['test']['kept_count']}"
        )
        print(
            f"泄漏复核：train=0，val=0"
        )
        print(
            f"新YAML：{summary['output_yaml']}"
        )

    audit_rows: list[dict[str, Any]] = []

    for summary, verification in zip(
        summaries,
        verifications,
    ):
        counts = summary["split_counts"]

        audit_rows.append(
            {
                "task": summary["task"],
                "source_yaml": summary["source_yaml"],
                "output_yaml": summary["output_yaml"],
                "source_train": counts["train"]["source_count"],
                "kept_train": counts["train"]["kept_count"],
                "removed_train": counts["train"]["removed_count"],
                "source_val": counts["val"]["source_count"],
                "kept_val": counts["val"]["kept_count"],
                "removed_val": counts["val"]["removed_count"],
                "source_test": counts["test"]["source_count"],
                "kept_test": counts["test"]["kept_count"],
                "train_leakage_after_rebuild": sum(
                    value
                    for key, value in verification.items()
                    if key.startswith("train_")
                    and key.endswith("_overlap")
                ),
                "val_leakage_after_rebuild": sum(
                    value
                    for key, value in verification.items()
                    if key.startswith("val_")
                    and key.endswith("_overlap")
                ),
                "removed_reason_counts": json.dumps(
                    summary["removed_reason_counts"],
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            }
        )

    write_csv(
        REPORT_DIR / "rebuild_summary.csv",
        audit_rows,
    )

    report = {
        "experiment": (
            "Stage 9B-2A0 leakage-free baseline "
            "dataset rebuild"
        ),
        "script_version": VERSION,
        "fixed_system_test_count": len(
            fixed["paths"]
        ),
        "normal_test_scene_count": len(
            fixed["normal_test_scenes"]
        ),
        "source_datasets": {
            task: {
                "yaml": str(source["yaml"]),
                "names": source["names"],
                "train_count": len(
                    source["splits"]["train"]
                ),
                "val_count": len(
                    source["splits"]["val"]
                ),
                "test_count": len(
                    source["splits"]["test"]
                ),
            }
            for task, source in sources.items()
        },
        "rebuilt_datasets": summaries,
        "verification": verifications,
        "next_step": {
            "training_script": (
                "/root/autodl-tmp/"
                "run_stage9b2a_matched_seed_pre_hn_"
                "baseline_training.py"
            ),
            "environment": {
                "SEG_BASELINE_YAML": str(
                    OUT_ROOT / "segment" / "data.yaml"
                ),
                "DET_BASELINE_YAML": str(
                    OUT_ROOT / "detect" / "data.yaml"
                ),
            },
        },
    }

    write_json(
        REPORT_DIR
        / "stage9b2a0_leakage_free_dataset_rebuild_report.json",
        report,
    )

    print("\n" + "=" * 118)
    print("Stage 9B-2A0 V2 重建完成")
    print("=" * 118)

    for row in audit_rows:
        print(
            f"{row['task']} | "
            f"train {row['source_train']}→{row['kept_train']} "
            f"(移除{row['removed_train']}) | "
            f"val {row['source_val']}→{row['kept_val']} "
            f"(移除{row['removed_val']}) | "
            f"test={row['kept_test']} | "
            f"重建后train/val泄漏=0"
        )
        print(f"  YAML：{row['output_yaml']}")

    print("\n结果目录：", REPORT_DIR)
    print(REPORT_DIR / "rebuild_summary.csv")
    print(
        REPORT_DIR
        / "stage9b2a0_leakage_free_dataset_rebuild_report.json"
    )


if __name__ == "__main__":
    main()
