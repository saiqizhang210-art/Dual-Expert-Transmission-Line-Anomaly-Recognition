from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path("/root/autodl-tmp")
RUNS = ROOT / "runs"

AUDIT_ROOT = RUNS / "stage10a0_prototype_data_and_hard_negative_audit"
OUT = RUNS / "stage10a025_hn_duplicate_overlap_and_control_feasibility_audit"

VERSION = "stage10a025_v1_20260802"

DHASH_DISTANCE = 4
MONTAGE_LIMIT = 24


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8-sig", newline="") as file:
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

    with path.open("w", encoding="utf-8-sig", newline="") as file:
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
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            block = file.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def dhash(path: Path, hash_size: int = 8) -> int:
    image = Image.open(path).convert("L")
    image = image.resize(
        (hash_size + 1, hash_size),
        Image.Resampling.LANCZOS,
    )
    array = np.asarray(image, dtype=np.int16)
    differences = array[:, 1:] > array[:, :-1]

    value = 0

    for bit in differences.flatten():
        value = (value << 1) | int(bit)

    return value


def hamming_distance(left: int, right: int) -> int:
    return int((left ^ right).bit_count())


def connected_components(
    nodes: list[int],
    edges: list[tuple[int, int]],
) -> list[list[int]]:
    adjacency: dict[int, set[int]] = {
        node: set()
        for node in nodes
    }

    for left, right in edges:
        adjacency[left].add(right)
        adjacency[right].add(left)

    visited: set[int] = set()
    groups: list[list[int]] = []

    for node in nodes:
        if node in visited:
            continue

        stack = [node]
        component: list[int] = []
        visited.add(node)

        while stack:
            current = stack.pop()
            component.append(current)

            for neighbor in adjacency[current]:
                if neighbor in visited:
                    continue

                visited.add(neighbor)
                stack.append(neighbor)

        groups.append(sorted(component))

    return groups


def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def enrich_hn_rows(
    rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []

    for index, row in enumerate(rows):
        path = Path(row["image_path"]).resolve()

        if not path.is_file():
            raise FileNotFoundError(path)

        width, height = image_size(path)

        output.append(
            {
                **row,
                "row_index": index,
                "resolved_path": str(path),
                "sha256": sha256(path),
                "dhash64": f"{dhash(path):016x}",
                "width": width,
                "height": height,
                "area": width * height,
            }
        )

    return output


def exact_duplicate_rows(
    hn_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in hn_rows:
        by_hash[row["sha256"]].append(row)

    output: list[dict[str, Any]] = []
    group_id = 0

    for file_hash, items in sorted(by_hash.items()):
        if len(items) < 2:
            continue

        group_id += 1

        for row in items:
            output.append(
                {
                    "exact_group_id": group_id,
                    "group_size": len(items),
                    "sha256": file_hash,
                    "image": row["image"],
                    "image_path": row["image_path"],
                    "scene_key": row["scene_key"],
                    "width": row["width"],
                    "height": row["height"],
                }
            )

    return output


def near_duplicate_rows(
    hn_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    hashes = [
        int(row["dhash64"], 16)
        for row in hn_rows
    ]
    edges: list[tuple[int, int]] = []

    for left in range(len(hn_rows)):
        for right in range(left + 1, len(hn_rows)):
            if (
                hn_rows[left]["sha256"]
                == hn_rows[right]["sha256"]
            ):
                continue

            distance = hamming_distance(
                hashes[left],
                hashes[right],
            )

            if distance <= DHASH_DISTANCE:
                edges.append((left, right))

    involved = sorted(
        {
            node
            for edge in edges
            for node in edge
        }
    )

    components = [
        component
        for component in connected_components(
            involved,
            edges,
        )
        if len(component) >= 2
    ]

    output: list[dict[str, Any]] = []

    for group_id, component in enumerate(
        components,
        start=1,
    ):
        for node in component:
            row = hn_rows[node]
            peer_distances = [
                hamming_distance(
                    hashes[node],
                    hashes[peer],
                )
                for peer in component
                if peer != node
            ]

            output.append(
                {
                    "near_group_id": group_id,
                    "group_size": len(component),
                    "minimum_peer_hamming": min(
                        peer_distances
                    ),
                    "maximum_peer_hamming": max(
                        peer_distances
                    ),
                    "image": row["image"],
                    "image_path": row["image_path"],
                    "scene_key": row["scene_key"],
                    "sha256": row["sha256"],
                    "dhash64": row["dhash64"],
                    "width": row["width"],
                    "height": row["height"],
                }
            )

    return output


def overlap_flags(
    dev_row: dict[str, str],
    hn_rows: list[dict[str, Any]],
    hn_hashes: set[str],
) -> dict[str, int]:
    path = Path(dev_row["image_path"]).resolve()

    exact_path = any(
        Path(row["image_path"]).resolve() == path
        for row in hn_rows
    )
    same_basename = any(
        row["image"].lower()
        == dev_row["image"].lower()
        for row in hn_rows
    )
    same_scene = any(
        row["scene_key"]
        == dev_row["scene_key"]
        for row in hn_rows
    )
    file_hash = sha256(path)

    return {
        "exact_path_overlap": int(exact_path),
        "same_basename_overlap": int(same_basename),
        "same_scene_overlap": int(same_scene),
        "identical_sha256_overlap": int(
            file_hash in hn_hashes
        ),
        "sha256": file_hash,
    }


def clean_development_rows(
    dev_rows: list[dict[str, str]],
    hn_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    hn_hashes = {
        row["sha256"]
        for row in hn_rows
    }
    output: list[dict[str, Any]] = []

    for row in dev_rows:
        flags = overlap_flags(
            row,
            hn_rows,
            hn_hashes,
        )

        contaminated = any(
            flags[key]
            for key in [
                "exact_path_overlap",
                "same_basename_overlap",
                "same_scene_overlap",
                "identical_sha256_overlap",
            ]
        )

        output.append(
            {
                **row,
                **flags,
                "clean_for_future_validation": int(
                    not contaminated
                ),
            }
        )

    return output


def scene_summary_rows(
    hn_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_scene_hn: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_scene_dev: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in hn_rows:
        by_scene_hn[row["scene_key"]].append(row)

    for row in dev_rows:
        by_scene_dev[row["scene_key"]].append(row)

    output: list[dict[str, Any]] = []

    for scene in sorted(
        set(by_scene_hn) | set(by_scene_dev)
    ):
        hn_items = by_scene_hn.get(scene, [])
        dev_items = by_scene_dev.get(scene, [])
        band_counts = Counter(
            item.get("difficulty_band", "")
            for item in dev_items
        )

        alternative_easy_low = [
            item
            for item in dev_items
            if item.get("difficulty_band")
            in {
                "easy_or_no_proposal",
                "low_confusion",
            }
            and not int(
                item.get(
                    "exact_path_overlap",
                    0,
                )
            )
            and not int(
                item.get(
                    "identical_sha256_overlap",
                    0,
                )
            )
        ]

        output.append(
            {
                "scene_key": scene,
                "hn_added_patches": len(hn_items),
                "hn_unique_sha256": len(
                    {
                        item["sha256"]
                        for item in hn_items
                    }
                ),
                "dev_pool_images": len(dev_items),
                "dev_hard": band_counts[
                    "hard_false_alarm"
                ],
                "dev_semi_hard": band_counts[
                    "semi_hard"
                ],
                "dev_low": band_counts[
                    "low_confusion"
                ],
                "dev_easy": band_counts[
                    "easy_or_no_proposal"
                ],
                "same_scene_easy_low_alternatives": len(
                    alternative_easy_low
                ),
                "supports_scene_matched_random_control": int(
                    len(alternative_easy_low) > 0
                ),
            }
        )

    return output


def create_group_montage(
    rows: list[dict[str, Any]],
    output_path: Path,
    group_key: str,
) -> None:
    if not rows:
        return

    selected = rows[:MONTAGE_LIMIT]
    columns = 4
    thumb_w = 340
    thumb_h = 250
    caption_h = 70
    total_rows = math.ceil(
        len(selected) / columns
    )

    canvas = Image.new(
        "RGB",
        (
            columns * thumb_w,
            total_rows * (thumb_h + caption_h),
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for index, row in enumerate(selected):
        x = (
            index % columns
        ) * thumb_w
        y = (
            index // columns
        ) * (thumb_h + caption_h)

        image = Image.open(
            row["image_path"]
        ).convert("RGB")
        image.thumbnail(
            (thumb_w, thumb_h),
            Image.Resampling.LANCZOS,
        )

        tile = Image.new(
            "RGB",
            (thumb_w, thumb_h),
            "white",
        )
        tile.paste(
            image,
            (
                (thumb_w - image.width) // 2,
                (thumb_h - image.height) // 2,
            ),
        )
        canvas.paste(tile, (x, y))

        captions = [
            f"{group_key}={row[group_key]} scene={row['scene_key']}",
            row["image"][:52],
            f"{row.get('width', '')}x{row.get('height', '')}",
        ]

        for line_index, line in enumerate(captions):
            draw.text(
                (
                    x + 4,
                    y + thumb_h + 4 + 18 * line_index,
                ),
                line,
                fill="black",
                font=font,
            )

        draw.rectangle(
            [
                x,
                y,
                x + thumb_w - 1,
                y + thumb_h + caption_h - 1,
            ],
            outline="black",
            width=1,
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    canvas.save(
        output_path,
        quality=92,
    )


def main() -> None:
    print("=" * 118)
    print("Stage 10A-0.25 HN重复、开发集重叠与受控实验可行性审计")
    print("=" * 118)
    print(f"脚本版本：{VERSION}")
    print(f"dHash近重复阈值：{DHASH_DISTANCE}")
    print(f"输出目录：{OUT}")

    OUT.mkdir(parents=True, exist_ok=True)

    hn_rows_raw = read_csv(
        AUDIT_ROOT
        / "identified_hn_added_training_images.csv"
    )
    dev_manifest = read_csv(
        AUDIT_ROOT
        / "development_normal_pool_manifest.csv"
    )
    dev_scores = read_csv(
        AUDIT_ROOT
        / "baseline_seed44_dev_normal_candidate_scores.csv"
    )

    score_by_path = {
        str(Path(row["image_path"]).resolve()): row
        for row in dev_scores
    }

    enriched_dev_raw: list[dict[str, str]] = []

    for row in dev_manifest:
        path = str(
            Path(row["image_path"]).resolve()
        )
        score = score_by_path.get(path)

        if score is None:
            raise KeyError(
                f"开发正常池缺少分数：{path}"
            )

        enriched_dev_raw.append(
            {
                **row,
                "max_confidence": score["max_confidence"],
                "difficulty_band": score["difficulty_band"],
                "top_x1": score["top_x1"],
                "top_y1": score["top_y1"],
                "top_x2": score["top_x2"],
                "top_y2": score["top_y2"],
            }
        )

    hn_rows = enrich_hn_rows(
        hn_rows_raw
    )
    exact_rows = exact_duplicate_rows(
        hn_rows
    )
    near_rows = near_duplicate_rows(
        hn_rows
    )
    dev_rows = clean_development_rows(
        enriched_dev_raw,
        hn_rows,
    )
    scene_rows = scene_summary_rows(
        hn_rows,
        dev_rows,
    )

    write_csv(
        OUT / "hn_added_images_enriched.csv",
        hn_rows,
    )
    write_csv(
        OUT / "hn_exact_duplicate_groups.csv",
        exact_rows,
    )
    write_csv(
        OUT / "hn_near_duplicate_groups_dhash.csv",
        near_rows,
    )
    write_csv(
        OUT / "development_pool_overlap_and_clean_status.csv",
        dev_rows,
    )
    write_csv(
        OUT / "clean_development_pool.csv",
        [
            row
            for row in dev_rows
            if int(
                row["clean_for_future_validation"]
            )
            == 1
        ],
    )
    write_csv(
        OUT / "hn_scene_and_random_control_feasibility.csv",
        scene_rows,
    )

    create_group_montage(
        exact_rows,
        OUT / "previews" / "exact_duplicate_groups.jpg",
        "exact_group_id",
    )
    create_group_montage(
        near_rows,
        OUT / "previews" / "near_duplicate_groups.jpg",
        "near_group_id",
    )

    exact_duplicate_hashes = {
        row["sha256"]
        for row in exact_rows
    }
    near_duplicate_paths = {
        row["image_path"]
        for row in near_rows
    }

    clean_dev = [
        row
        for row in dev_rows
        if int(
            row["clean_for_future_validation"]
        )
        == 1
    ]
    contaminated_dev = [
        row
        for row in dev_rows
        if int(
            row["clean_for_future_validation"]
        )
        == 0
    ]

    clean_band_counts = Counter(
        row["difficulty_band"]
        for row in clean_dev
    )
    contaminated_band_counts = Counter(
        row["difficulty_band"]
        for row in contaminated_dev
    )

    patches_per_scene = Counter(
        row["scene_key"]
        for row in hn_rows
    )

    scene_matched_supported = [
        row
        for row in scene_rows
        if int(
            row["hn_added_patches"]
        )
        > 0
        and int(
            row[
                "supports_scene_matched_random_control"
            ]
        )
        == 1
    ]

    total_scene_matched_capacity = sum(
        min(
            int(row["hn_added_patches"]),
            int(
                row[
                    "same_scene_easy_low_alternatives"
                ]
            ),
        )
        for row in scene_matched_supported
    )

    report = {
        "experiment": (
            "Stage 10A-0.25 duplicate, overlap, "
            "and controlled-experiment feasibility audit"
        ),
        "script_version": VERSION,
        "hard_negative_added": {
            "raw_images": len(hn_rows),
            "unique_sha256": len(
                {
                    row["sha256"]
                    for row in hn_rows
                }
            ),
            "unique_scenes": len(
                patches_per_scene
            ),
            "scenes_with_multiple_patches": sum(
                count > 1
                for count in patches_per_scene.values()
            ),
            "maximum_patches_per_scene": max(
                patches_per_scene.values()
            ),
            "median_patches_per_scene": statistics.median(
                patches_per_scene.values()
            ),
            "exact_duplicate_groups": len(
                {
                    row["exact_group_id"]
                    for row in exact_rows
                }
            ),
            "images_in_exact_duplicate_groups": len(
                {
                    row["image_path"]
                    for row in exact_rows
                }
            ),
            "exact_duplicate_unique_hashes": len(
                exact_duplicate_hashes
            ),
            "near_duplicate_groups": len(
                {
                    row["near_group_id"]
                    for row in near_rows
                }
            ),
            "images_in_near_duplicate_groups": len(
                near_duplicate_paths
            ),
        },
        "development_pool": {
            "raw_images": len(dev_rows),
            "raw_scenes": len(
                {
                    row["scene_key"]
                    for row in dev_rows
                }
            ),
            "contaminated_by_hn_training_images": len(
                contaminated_dev
            ),
            "contaminated_scenes": len(
                {
                    row["scene_key"]
                    for row in contaminated_dev
                }
            ),
            "clean_images": len(
                clean_dev
            ),
            "clean_scenes": len(
                {
                    row["scene_key"]
                    for row in clean_dev
                }
            ),
            "clean_difficulty_counts": dict(
                clean_band_counts
            ),
            "contaminated_difficulty_counts": dict(
                contaminated_band_counts
            ),
            "exact_path_overlap_images": sum(
                int(
                    row["exact_path_overlap"]
                )
                for row in dev_rows
            ),
            "same_basename_overlap_images": sum(
                int(
                    row["same_basename_overlap"]
                )
                for row in dev_rows
            ),
            "same_scene_overlap_images": sum(
                int(
                    row["same_scene_overlap"]
                )
                for row in dev_rows
            ),
            "identical_sha256_overlap_images": sum(
                int(
                    row["identical_sha256_overlap"]
                )
                for row in dev_rows
            ),
        },
        "scene_matched_random_control": {
            "hn_scenes": len(
                patches_per_scene
            ),
            "hn_scenes_with_easy_or_low_alternative": len(
                scene_matched_supported
            ),
            "one_to_one_patch_capacity": total_scene_matched_capacity,
            "full_83_patch_scene_matched_control_feasible": (
                total_scene_matched_capacity
                >= len(hn_rows)
            ),
        },
        "recommendation_flags": {
            "deduplicate_hn_before_prototype_learning": (
                len(exact_rows) > 0
                or len(near_rows) > 0
            ),
            "remove_hn_training_scenes_from_future_validation": (
                len(contaminated_dev) > 0
            ),
            "clean_development_has_hard_or_semihard": (
                clean_band_counts["hard_false_alarm"]
                + clean_band_counts["semi_hard"]
                > 0
            ),
            "scene_matched_random_control_fully_feasible": (
                total_scene_matched_capacity
                >= len(hn_rows)
            ),
        },
    }

    write_json(
        OUT
        / "stage10a025_duplicate_overlap_control_report.json",
        report,
    )

    print("\n" + "=" * 118)
    print("Stage 10A-0.25 HN独立性")
    print("=" * 118)
    print(
        f"raw={len(hn_rows)} | "
        f"unique_sha256="
        f"{report['hard_negative_added']['unique_sha256']} | "
        f"scenes={len(patches_per_scene)}"
    )
    print(
        f"exact_duplicate_groups="
        f"{report['hard_negative_added']['exact_duplicate_groups']} | "
        f"images_in_exact_groups="
        f"{report['hard_negative_added']['images_in_exact_duplicate_groups']}"
    )
    print(
        f"near_duplicate_groups="
        f"{report['hard_negative_added']['near_duplicate_groups']} | "
        f"images_in_near_groups="
        f"{report['hard_negative_added']['images_in_near_duplicate_groups']}"
    )
    print(
        f"max_patches_per_scene="
        f"{report['hard_negative_added']['maximum_patches_per_scene']} | "
        f"median="
        f"{report['hard_negative_added']['median_patches_per_scene']}"
    )

    print("\n" + "=" * 118)
    print("Stage 10A-0.25 开发池独立性")
    print("=" * 118)
    print(
        f"raw_images={len(dev_rows)} | "
        f"contaminated_images={len(contaminated_dev)} | "
        f"clean_images={len(clean_dev)}"
    )
    print(
        f"raw_scenes="
        f"{report['development_pool']['raw_scenes']} | "
        f"contaminated_scenes="
        f"{report['development_pool']['contaminated_scenes']} | "
        f"clean_scenes="
        f"{report['development_pool']['clean_scenes']}"
    )
    print(
        "clean_difficulty_counts=",
        dict(clean_band_counts),
    )
    print(
        "overlap_counts=",
        {
            "exact_path": report[
                "development_pool"
            ][
                "exact_path_overlap_images"
            ],
            "same_basename": report[
                "development_pool"
            ][
                "same_basename_overlap_images"
            ],
            "same_scene": report[
                "development_pool"
            ][
                "same_scene_overlap_images"
            ],
            "identical_sha256": report[
                "development_pool"
            ][
                "identical_sha256_overlap_images"
            ],
        },
    )

    print("\n" + "=" * 118)
    print("Stage 10A-0.25 同场景随机负样本对照可行性")
    print("=" * 118)
    print(
        f"hn_scenes={len(patches_per_scene)} | "
        f"scenes_with_easy_low_alternative="
        f"{len(scene_matched_supported)} | "
        f"one_to_one_capacity="
        f"{total_scene_matched_capacity}/"
        f"{len(hn_rows)}"
    )
    print(
        "full_scene_matched_control_feasible=",
        total_scene_matched_capacity
        >= len(hn_rows),
    )

    print("\n" + "=" * 118)
    print("Stage 10A-0.25 后续决策标志")
    print("=" * 118)

    for key, value in report[
        "recommendation_flags"
    ].items():
        print(f"{key}={value}")

    print("\n结果目录：", OUT)

    for filename in [
        "hn_added_images_enriched.csv",
        "hn_exact_duplicate_groups.csv",
        "hn_near_duplicate_groups_dhash.csv",
        "development_pool_overlap_and_clean_status.csv",
        "clean_development_pool.csv",
        "hn_scene_and_random_control_feasibility.csv",
        "stage10a025_duplicate_overlap_control_report.json",
    ]:
        print(OUT / filename)

    print(OUT / "previews")


if __name__ == "__main__":
    main()
