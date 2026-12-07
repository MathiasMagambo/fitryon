from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

TARGET_CLASSES: tuple[str, ...] = (
    "dress",
    "top",
    "outerwear",
    "skirt",
    "trousers",
    "shorts",
)

TARGET_NAME_TO_ID: dict[str, int] = {
    name: index for index, name in enumerate(TARGET_CLASSES)
}

# Canonical mapping covering DeepFashion2 (13 classes), Fashionpedia (27 apparel classes),
# ModaNet (13 classes), and common Roboflow community clothing labels.
DEFAULT_LABEL_MAP: dict[str, str] = {
    # 0: dress
    "dress": "dress",
    "long sleeve dress": "dress",
    "short sleeve dress": "dress",
    "sling dress": "dress",
    "vest dress": "dress",
    "mini dress": "dress",
    "midi dress": "dress",
    "maxi dress": "dress",
    "jumpsuit": "dress",
    "romper": "dress",
    "one-piece": "dress",
    # 1: top
    "top": "top",
    "tops": "top",
    "long sleeve top": "top",
    "short sleeve top": "top",
    "shirt": "top",
    "shirt, blouse": "top",
    "blouse": "top",
    "t-shirt": "top",
    "tshirt": "top",
    "tee": "top",
    "top, t-shirt, sweatshirt": "top",
    "sweatshirt": "top",
    "hoodie": "top",
    "sweater": "top",
    "knitwear": "top",
    "tank top": "top",
    "vest": "top",
    "sling": "top",
    "bodysuit": "top",
    "upper-clothes": "top",
    # 2: outerwear
    "outerwear": "outerwear",
    "outwear": "outerwear",
    "outer": "outerwear",
    "long sleeve outwear": "outerwear",
    "short sleeve outwear": "outerwear",
    "long sleeve outerwear": "outerwear",
    "short sleeve outerwear": "outerwear",
    "jacket": "outerwear",
    "coat": "outerwear",
    "blazer": "outerwear",
    "cardigan": "outerwear",
    "cape": "outerwear",
    "trench coat": "outerwear",
    # 3: skirt
    "skirt": "skirt",
    "skirts": "skirt",
    "mini skirt": "skirt",
    "midi skirt": "skirt",
    "maxi skirt": "skirt",
    # 4: trousers
    "trousers": "trousers",
    "trouser": "trousers",
    "pants": "trousers",
    "pant": "trousers",
    "jeans": "trousers",
    "leggings": "trousers",
    "joggers": "trousers",
    "sweatpants": "trousers",
    # 5: shorts
    "shorts": "shorts",
    "short": "shorts",
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SPLIT_ALIASES: dict[str, tuple[str, ...]] = {
    "train": ("train",),
    "valid": ("valid", "val"),
    "test": ("test",),
}

# Target class sampling priority when subsampling large datasets (rarer / dress classes first).
STRATIFY_PRIORITY: tuple[int, ...] = (
    TARGET_NAME_TO_ID["dress"],
    TARGET_NAME_TO_ID["shorts"],
    TARGET_NAME_TO_ID["skirt"],
    TARGET_NAME_TO_ID["outerwear"],
    TARGET_NAME_TO_ID["trousers"],
    TARGET_NAME_TO_ID["top"],
)


def normalize_label(raw: str) -> str:
    return " ".join(raw.strip().lower().replace("_", " ").replace("-", " ").split())


def build_label_map(extra_map_path: Path | None) -> dict[str, int]:
    merged: dict[str, int] = {
        normalize_label(key): TARGET_NAME_TO_ID[target]
        for key, target in DEFAULT_LABEL_MAP.items()
    }
    if extra_map_path is not None:
        custom = json.loads(extra_map_path.read_text(encoding="utf-8"))
        for raw_key, target_name in custom.items():
            if target_name is None:
                merged.pop(normalize_label(raw_key), None)
                continue
            if target_name not in TARGET_NAME_TO_ID:
                raise ValueError(
                    f"Unknown target class {target_name!r} for {raw_key!r}; expected one of {TARGET_CLASSES}"
                )
            merged[normalize_label(raw_key)] = TARGET_NAME_TO_ID[target_name]
    return merged


def parse_names_from_yaml(data_yaml: Path) -> dict[int, str]:
    parsed = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    raw_names = parsed.get("names")
    if isinstance(raw_names, list):
        return {idx: str(name) for idx, name in enumerate(raw_names)}
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    raise ValueError(f"Unsupported 'names' field in {data_yaml}")


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def polygon_area(points: list[tuple[float, float]]) -> float:
    area = 0.0
    n = len(points)
    for idx in range(n):
        x1, y1 = points[idx]
        x2, y2 = points[(idx + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def merge_multi_segment(polygons: list[list[tuple[float, float]]]) -> list[tuple[float, float]]:
    """
    Bridge disjoint polygon rings of the same garment instance (e.g. a dress split by a bag strap,
    arm, or open jacket) into a single YOLO-seg polygon via shortest-edge bridges.
    """
    if len(polygons) == 1:
        return polygons[0]

    # Sort descending by area so the main garment body anchors the merged contour.
    ordered = sorted(polygons, key=polygon_area, reverse=True)
    main_area = polygon_area(ordered[0])
    # Drop tiny stray slivers (< 1% of main ring) to keep polygon clean.
    kept = [ordered[0]] + [p for p in ordered[1:] if polygon_area(p) >= main_area * 0.01]
    if len(kept) == 1:
        return kept[0]

    merged = list(kept[0])
    for ring in kept[1:]:
        best_dist = math.inf
        best_i = 0
        best_j = 0
        # Subsample vertices if very dense for O(1) fast bridging.
        step_m = max(1, len(merged) // 64)
        step_r = max(1, len(ring) // 64)
        for i in range(0, len(merged), step_m):
            mx, my = merged[i]
            for j in range(0, len(ring), step_r):
                rx, ry = ring[j]
                d = (mx - rx) ** 2 + (my - ry) ** 2
                if d < best_dist:
                    best_dist = d
                    best_i = i
                    best_j = j
        # Splice ring into merged contour at (best_i, best_j) with return bridge.
        rotated_ring = ring[best_j:] + ring[:best_j]
        merged = (
            merged[: best_i + 1]
            + rotated_ring
            + [rotated_ring[0], merged[best_i]]
            + merged[best_i + 1 :]
        )
    return merged


def segmentation_to_yolo_line(
    segmentation: Any,
    target_id: int,
    width: float,
    height: float,
) -> str | None:
    if not isinstance(segmentation, list):
        return None
    valid_rings: list[list[tuple[float, float]]] = []
    for poly in segmentation:
        if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2 != 0:
            continue
        pts = [(float(poly[i]), float(poly[i + 1])) for i in range(0, len(poly), 2)]
        if polygon_area(pts) < 4.0:
            continue
        valid_rings.append(pts)
    if not valid_rings:
        return None

    merged_pts = merge_multi_segment(valid_rings)
    norm_coords: list[str] = []
    for px, py in merged_pts:
        norm_coords.append(f"{clamp01(px / width):.6f}")
        norm_coords.append(f"{clamp01(py / height):.6f}")
    return f"{target_id} " + " ".join(norm_coords)


def stratified_sample(
    candidates: list[tuple[Path, list[str], set[int]]],
    max_images: int | None,
    seed: int,
    dress_fraction: float = 0.35,
) -> list[tuple[Path, list[str], set[int]]]:
    """
    Subsample candidates to max_images while guaranteeing rich representation of dresses
    and balanced coverage across all 6 garment classes.
    """
    if max_images is None or max_images <= 0 or len(candidates) <= max_images:
        return candidates

    rng = random.Random(seed)
    indices = list(range(len(candidates)))
    rng.shuffle(indices)

    selected: list[int] = []
    selected_set: set[int] = set()

    def pick_from(pool: list[int], quota: int) -> None:
        taken = 0
        for idx in pool:
            if taken >= quota or len(selected) >= max_images:
                break
            if idx in selected_set:
                continue
            selected_set.add(idx)
            selected.append(idx)
            taken += 1

    # 1. Guarantee dress quota first (target ~35% of sampled images contain a dress).
    dress_id = TARGET_NAME_TO_ID["dress"]
    dress_pool = [idx for idx in indices if dress_id in candidates[idx][2]]
    pick_from(dress_pool, int(max_images * dress_fraction))

    # 2. Ensure balanced floor for the remaining 5 classes (shorts, skirt, outerwear, trousers, top).
    remaining_budget = max_images - len(selected)
    other_classes = [cid for cid in STRATIFY_PRIORITY if cid != dress_id]
    per_class_quota = max(1, remaining_budget // len(other_classes))
    for cid in other_classes:
        class_pool = [idx for idx in indices if cid in candidates[idx][2]]
        pick_from(class_pool, per_class_quota)

    # 3. Fill any leftover slots randomly from remaining candidates.
    if len(selected) < max_images:
        pick_from(indices, max_images - len(selected))

    return [candidates[idx] for idx in selected]


def remap_yolo_label_file(
    label_path: Path,
    source_names: dict[int, str],
    label_map: dict[str, int],
    dropped_counts: Counter[str],
) -> tuple[list[str], set[int]]:
    remapped_lines: list[str] = []
    present_classes: set[int] = set()
    if not label_path.exists():
        return remapped_lines, present_classes

    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        # YOLO segmentation line: class_id x1 y1 x2 y2 x3 y3 ... (at least 3 vertices = 7 tokens)
        if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
            continue
        try:
            source_id = int(float(parts[0]))
            coords = [clamp01(float(token)) for token in parts[1:]]
        except ValueError:
            continue

        source_name = source_names.get(source_id)
        if source_name is None:
            dropped_counts[f"unknown_id_{source_id}"] += 1
            continue

        target_id = label_map.get(normalize_label(source_name))
        if target_id is None:
            dropped_counts[source_name] += 1
            continue

        coord_str = " ".join(f"{coord:.6f}" for coord in coords)
        remapped_lines.append(f"{target_id} {coord_str}")
        present_classes.add(target_id)

    return remapped_lines, present_classes


def find_split_dirs(dataset_dir: Path, split: str) -> tuple[Path, Path] | None:
    for alias in SPLIT_ALIASES[split]:
        img_dir = dataset_dir / alias / "images"
        lbl_dir = dataset_dir / alias / "labels"
        if img_dir.is_dir():
            return img_dir, lbl_dir
        alt_img_dir = dataset_dir / "images" / alias
        alt_lbl_dir = dataset_dir / "labels" / alias
        if alt_img_dir.is_dir():
            return alt_img_dir, alt_lbl_dir
    return None


def copy_or_link(src: Path, dst: Path, use_symlinks: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if use_symlinks:
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def write_samples(
    samples: list[tuple[Path, list[str], set[int]]],
    split: str,
    prefix: str,
    output_dir: Path,
    use_symlinks: bool,
    stats: dict[str, Any],
) -> None:
    dst_images = output_dir / split / "images"
    dst_labels = output_dir / split / "labels"
    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    for src_img, lines, _ in samples:
        stem = f"{prefix}__{src_img.stem}"
        copy_or_link(src_img, dst_images / f"{stem}{src_img.suffix.lower()}", use_symlinks)
        (dst_labels / f"{stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8",
        )
        stats["splits"][split]["images"] += 1
        for line in lines:
            cls_id = int(line.split(" ", 1)[0])
            stats["splits"][split]["classes"][TARGET_CLASSES[cls_id]] += 1


def ingest_yolo_dataset(
    dataset_dir: Path,
    prefix: str,
    output_dir: Path,
    label_map: dict[str, int],
    use_symlinks: bool,
    keep_empty: bool,
    max_train: int | None,
    seed: int,
    stats: dict[str, Any],
) -> None:
    data_yaml = dataset_dir / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Expected data.yaml inside YOLO dataset: {dataset_dir}")

    source_names = parse_names_from_yaml(data_yaml)
    for split in ("train", "valid", "test"):
        split_dirs = find_split_dirs(dataset_dir, split)
        if split_dirs is None:
            continue
        src_images, src_labels = split_dirs
        candidates: list[tuple[Path, list[str], set[int]]] = []
        for img_path in sorted(src_images.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            label_path = src_labels / f"{img_path.stem}.txt"
            lines, present = remap_yolo_label_file(
                label_path,
                source_names,
                label_map,
                stats["dropped"],
            )
            if not lines and not keep_empty:
                stats["skipped_empty_images"] += 1
                continue
            candidates.append((img_path, lines, present))

        limit = max_train if split == "train" else None
        chosen = stratified_sample(candidates, limit, seed=seed)
        write_samples(chosen, split, prefix, output_dir, use_symlinks, stats)


def ingest_coco_dataset(
    coco_json: Path,
    images_dir: Path,
    split: str,
    prefix: str,
    output_dir: Path,
    label_map: dict[str, int],
    use_symlinks: bool,
    keep_empty: bool,
    max_images: int | None,
    seed: int,
    stats: dict[str, Any],
) -> None:
    """Convert Fashionpedia / ModaNet / COCO-JSON polygon annotations to 6-class YOLO-seg."""
    payload = json.loads(coco_json.read_text(encoding="utf-8"))
    categories = {int(c["id"]): str(c["name"]) for c in payload.get("categories", [])}
    images_by_id = {int(img["id"]): img for img in payload.get("images", [])}

    anns_by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in payload.get("annotations", []):
        if ann.get("iscrowd"):
            continue
        anns_by_image.setdefault(int(ann["image_id"]), []).append(ann)

    candidates: list[tuple[Path, list[str], set[int]]] = []
    for image_id, img_meta in images_by_id.items():
        file_name = str(img_meta["file_name"])
        src_img = images_dir / file_name
        if not src_img.is_file():
            src_img = images_dir / Path(file_name).name
        if not src_img.is_file():
            continue

        width = float(img_meta["width"])
        height = float(img_meta["height"])
        if width <= 0 or height <= 0:
            continue

        lines: list[str] = []
        present: set[int] = set()
        for ann in anns_by_image.get(image_id, []):
            cat_name = categories.get(int(ann["category_id"]))
            if cat_name is None:
                continue
            target_id = label_map.get(normalize_label(cat_name))
            if target_id is None:
                stats["dropped"][cat_name] += 1
                continue
            line = segmentation_to_yolo_line(ann.get("segmentation"), target_id, width, height)
            if line is None:
                continue
            lines.append(line)
            present.add(target_id)

        if not lines and not keep_empty:
            stats["skipped_empty_images"] += 1
            continue
        candidates.append((src_img, lines, present))

    chosen = stratified_sample(candidates, max_images, seed=seed)
    write_samples(chosen, split, prefix, output_dir, use_symlinks, stats)


def ingest_deepfashion2_dataset(
    df2_dir: Path,
    train_limit: int,
    valid_limit: int,
    prefix: str,
    output_dir: Path,
    label_map: dict[str, int],
    use_symlinks: bool,
    seed: int,
    stats: dict[str, Any],
    shop_ratio: float = 0.65,
) -> None:
    """
    Convert raw DeepFashion2 directory (containing `image/` and `annos/` per-image JSONs)
    into pair_id-isolated train and valid splits in 6-class YOLO-seg format.
    """
    img_dir = df2_dir / "image"
    anno_dir = df2_dir / "annos"
    if not img_dir.is_dir() or not anno_dir.is_dir():
        raise FileNotFoundError(
            f"Expected DeepFashion2 'image/' and 'annos/' subdirectories inside {df2_dir}"
        )

    shop_candidates: list[tuple[int, Path, list[str], set[int]]] = []
    user_candidates: list[tuple[int, Path, list[str], set[int]]] = []

    anno_files = sorted(anno_dir.glob("*.json"))
    for anno_path in anno_files:
        img_path = img_dir / f"{anno_path.stem}.jpg"
        if not img_path.is_file():
            img_path = img_dir / f"{anno_path.stem}.png"
        if not img_path.is_file():
            continue

        try:
            meta = json.loads(anno_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        # Pre-check items before opening image header.
        raw_items = [
            value
            for key, value in meta.items()
            if key.startswith("item") and isinstance(value, dict)
        ]
        if not raw_items:
            continue

        try:
            with Image.open(img_path) as im:
                width, height = im.size
        except Exception:
            continue
        if width <= 0 or height <= 0:
            continue

        lines: list[str] = []
        present: set[int] = set()
        for item in raw_items:
            cat_name = str(item.get("category_name", ""))
            target_id = label_map.get(normalize_label(cat_name))
            if target_id is None:
                stats["dropped"][cat_name] += 1
                continue
            line = segmentation_to_yolo_line(
                item.get("segmentation"), target_id, float(width), float(height)
            )
            if line is None:
                continue
            lines.append(line)
            present.add(target_id)

        if not lines:
            stats["skipped_empty_images"] += 1
            continue

        pair_id = int(meta.get("pair_id", 0))
        entry = (pair_id, img_path, lines, present)
        if meta.get("source") == "shop":
            shop_candidates.append(entry)
        else:
            user_candidates.append(entry)

    # Split pair_ids cleanly so identical garments never leak between train and valid.
    all_pair_ids = sorted({e[0] for e in shop_candidates} | {e[0] for e in user_candidates})
    rng = random.Random(seed)
    rng.shuffle(all_pair_ids)
    val_pair_count = max(1, int(len(all_pair_ids) * 0.12)) if valid_limit > 0 else 0
    val_pairs = set(all_pair_ids[:val_pair_count])

    def pick_blend(
        shop_pool: list[tuple[Path, list[str], set[int]]],
        user_pool: list[tuple[Path, list[str], set[int]]],
        total_limit: int,
        sub_seed: int,
    ) -> list[tuple[Path, list[str], set[int]]]:
        if total_limit <= 0:
            return []
        target_shop = min(len(shop_pool), int(total_limit * shop_ratio))
        target_user = min(len(user_pool), total_limit - target_shop)
        # Top up from whichever pool has extra if one fell short.
        if target_shop + target_user < total_limit:
            extra = total_limit - (target_shop + target_user)
            if len(shop_pool) > target_shop:
                target_shop = min(len(shop_pool), target_shop + extra)
            else:
                target_user = min(len(user_pool), target_user + extra)
        chosen_shop = stratified_sample(shop_pool, target_shop, seed=sub_seed)
        chosen_user = stratified_sample(user_pool, target_user, seed=sub_seed + 1)
        return chosen_shop + chosen_user

    train_shop = [(p, l, c) for pid, p, l, c in shop_candidates if pid not in val_pairs]
    train_user = [(p, l, c) for pid, p, l, c in user_candidates if pid not in val_pairs]
    val_shop = [(p, l, c) for pid, p, l, c in shop_candidates if pid in val_pairs]
    val_user = [(p, l, c) for pid, p, l, c in user_candidates if pid in val_pairs]

    if train_limit > 0:
        chosen_train = pick_blend(train_shop, train_user, train_limit, seed)
        write_samples(chosen_train, "train", f"{prefix}_train", output_dir, use_symlinks, stats)
    if valid_limit > 0:
        chosen_val = pick_blend(val_shop, val_user, valid_limit, seed + 10)
        write_samples(chosen_val, "valid", f"{prefix}_val", output_dir, use_symlinks, stats)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Remap and merge one or more YOLO-seg, COCO-JSON (Fashionpedia), or raw DeepFashion2 "
            "fashion datasets into a clean, class-balanced 6-class garment dataset."
        )
    )
    parser.add_argument(
        "--yolo-dataset",
        action="append",
        type=Path,
        default=[],
        help="Path to a YOLO-seg dataset directory containing data.yaml (repeatable).",
    )
    parser.add_argument(
        "--coco",
        action="append",
        nargs="+",
        metavar="ARG",
        default=[],
        help=(
            "COCO-JSON polygon dataset spec: <annotations.json> <images_dir> <train|valid|test> [max_images] "
            "(repeatable)."
        ),
    )
    parser.add_argument(
        "--deepfashion2",
        action="append",
        nargs=3,
        metavar=("DF2_DIR", "TRAIN_LIMIT", "VALID_LIMIT"),
        default=[],
        help="Raw DeepFashion2 directory (with image/ and annos/) plus train & valid image limits (repeatable).",
    )
    parser.add_argument(
        "--max-yolo-train",
        type=int,
        default=None,
        help="Optional stratified cap on training images per --yolo-dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for the merged 6-class YOLO-seg dataset.",
    )
    parser.add_argument(
        "--label-map",
        type=Path,
        default=None,
        help="Optional JSON file overriding or extending source->target class mappings.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible stratified sampling (default: 42).",
    )
    parser.add_argument(
        "--symlink",
        action="store_true",
        help="Symlink images instead of copying to save disk space.",
    )
    parser.add_argument(
        "--keep-empty",
        action="store_true",
        help="Keep background images that have zero mapped garment labels.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove output directory before writing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.yolo_dataset and not args.coco and not args.deepfashion2:
        raise SystemExit("Provide at least one --yolo-dataset, --coco, or --deepfashion2 input.")

    output_dir = args.output.resolve()
    if args.clean and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    label_map = build_label_map(args.label_map)
    stats: dict[str, Any] = {
        "splits": {
            split: {"images": 0, "classes": Counter()}
            for split in ("train", "valid", "test")
        },
        "dropped": Counter(),
        "skipped_empty_images": 0,
    }

    for idx, dataset_dir in enumerate(args.yolo_dataset):
        prefix = f"yolo{idx}_{dataset_dir.resolve().name}"
        print(f"[YOLO] Merging {dataset_dir} (prefix={prefix})...")
        ingest_yolo_dataset(
            dataset_dir=dataset_dir.resolve(),
            prefix=prefix,
            output_dir=output_dir,
            label_map=label_map,
            use_symlinks=args.symlink,
            keep_empty=args.keep_empty,
            max_train=args.max_yolo_train,
            seed=args.seed + idx,
            stats=stats,
        )

    for idx, coco_spec in enumerate(args.coco):
        if len(coco_spec) not in (3, 4):
            raise ValueError(
                f"--coco expects 3 or 4 args (<json> <images_dir> <split> [max_images]), got {coco_spec}"
            )
        json_str, images_str, split = coco_spec[0], coco_spec[1], coco_spec[2]
        max_images = int(coco_spec[3]) if len(coco_spec) == 4 else None
        if split not in ("train", "valid", "test"):
            raise ValueError(f"Invalid COCO split {split!r}; expected train, valid, or test.")
        coco_json = Path(json_str).resolve()
        images_dir = Path(images_str).resolve()
        prefix = f"coco{idx}_{coco_json.stem}"
        limit_desc = f", max_images={max_images}" if max_images else ""
        print(f"[COCO] Converting {coco_json.name} -> {split} (prefix={prefix}{limit_desc})...")
        ingest_coco_dataset(
            coco_json=coco_json,
            images_dir=images_dir,
            split=split,
            prefix=prefix,
            output_dir=output_dir,
            label_map=label_map,
            use_symlinks=args.symlink,
            keep_empty=args.keep_empty,
            max_images=max_images,
            seed=args.seed + 100 + idx,
            stats=stats,
        )

    for idx, (df2_str, train_lim_str, val_lim_str) in enumerate(args.deepfashion2):
        df2_dir = Path(df2_str).resolve()
        train_lim = int(train_lim_str)
        val_lim = int(val_lim_str)
        prefix = f"df2_{idx}_{df2_dir.name}"
        print(
            f"[DF2 ] Converting {df2_dir} (train_limit={train_lim}, valid_limit={val_lim}, prefix={prefix})..."
        )
        ingest_deepfashion2_dataset(
            df2_dir=df2_dir,
            train_limit=train_lim,
            valid_limit=val_lim,
            prefix=prefix,
            output_dir=output_dir,
            label_map=label_map,
            use_symlinks=args.symlink,
            seed=args.seed + 200 + idx,
            stats=stats,
        )

    data_yaml: dict[str, Any] = {
        "path": str(output_dir),
        "train": "train/images",
        "val": "valid/images",
        "names": {idx: name for idx, name in enumerate(TARGET_CLASSES)},
    }
    if stats["splits"]["test"]["images"] > 0:
        data_yaml["test"] = "test/images"

    yaml_path = output_dir / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    print("\n=== Merged 6-Class Dataset Summary ===")
    for split in ("train", "valid", "test"):
        split_info = stats["splits"][split]
        if split_info["images"] == 0:
            continue
        counts = ", ".join(f"{name}={split_info['classes'][name]}" for name in TARGET_CLASSES)
        print(f"  {split:5s}: {split_info['images']:6d} images | {counts}")
    print(f"  skipped empty images: {stats['skipped_empty_images']}")
    if stats["dropped"]:
        top_dropped = ", ".join(f"{k}={v}" for k, v in stats["dropped"].most_common(10))
        print(f"  dropped non-garment labels (top 10): {top_dropped}")
    print(f"\nWrote: {yaml_path}")


if __name__ == "__main__":
    main()
