from __future__ import annotations

import argparse
import ast
import csv
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageOps

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_CLASS_NAMES = [
    "dress",
    "top",
    "outerwear",
    "skirt",
    "trousers",
    "shorts",
]


def default_model_path() -> Path:
    manifest_path = Path(__file__).resolve().parent.parent / "ext" / "scripts" / "model-manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        source = manifest.get("source")
        if isinstance(source, str) and source.strip():
            return Path(source)
    except (OSError, ValueError):
        pass
    return Path("models/YOLO26s-seg.onnx")



@dataclass(frozen=True)
class LetterboxInfo:
    gain: float
    left: int
    top: int
    right: int
    bottom: int
    resized_width: int
    resized_height: int
    input_width: int
    input_height: int


@dataclass
class Detection:
    box_input: np.ndarray
    box_original: np.ndarray
    confidence: float
    class_id: int
    class_name: str
    coeffs: np.ndarray


@dataclass
class SegmentRecord:
    image: str
    segment_id: str
    class_id: int | None
    class_name: str
    confidence: float | None
    bbox: list[int]
    mask_pixels: int
    mask_coverage_pct: float
    cutout_ms: float
    mask_path: str
    cutout_path: str
    overlay_path: str
    detection_source: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run any compatible YOLO segmentation ONNX model directly with ONNX Runtime and write "
            "masks/cutouts/overlays for a directory of test images."
        )
    )
    parser.add_argument("--model", type=Path, default=default_model_path())
    parser.add_argument("--input-dir", type=Path, default=Path("testimages"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.40)
    parser.add_argument("--max-segments", type=int, default=5)
    parser.add_argument("--clean", action="store_true", help="Remove the output directory before writing.")
    return parser.parse_args()


def iter_images(input_dir: Path) -> Iterable[Path]:
    for path in sorted(input_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            yield path


def load_rgb_image(path: Path) -> np.ndarray:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def letterbox_rgb(image_rgb: np.ndarray, size: int) -> tuple[np.ndarray, LetterboxInfo]:
    orig_h, orig_w = image_rgb.shape[:2]
    gain = min(size / orig_h, size / orig_w)
    resized_w = int(round(orig_w * gain))
    resized_h = int(round(orig_h * gain))
    pad_w = size - resized_w
    pad_h = size - resized_h
    left = int(round(pad_w / 2 - 0.1))
    right = int(round(pad_w / 2 + 0.1))
    top = int(round(pad_h / 2 - 0.1))
    bottom = int(round(pad_h / 2 + 0.1))

    if resized_w != orig_w or resized_h != orig_h:
        resized = cv2.resize(image_rgb, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image_rgb.copy()

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    if padded.shape[0] != size or padded.shape[1] != size:
        raise RuntimeError(f"letterbox produced {padded.shape[:2]}, expected {(size, size)}")

    return padded, LetterboxInfo(
        gain=gain,
        left=left,
        top=top,
        right=right,
        bottom=bottom,
        resized_width=resized_w,
        resized_height=resized_h,
        input_width=size,
        input_height=size,
    )


def nchw_float32(image_rgb: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(image_rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)


def read_model_config(session: ort.InferenceSession, imgsz: int) -> dict:
    metadata = dict(session.get_modelmeta().custom_metadata_map or {})
    names = DEFAULT_CLASS_NAMES
    raw_names = metadata.get("names")
    if raw_names:
        parsed = ast.literal_eval(raw_names)
        if isinstance(parsed, dict):
            names = [str(parsed[index]) for index in sorted(parsed)]
        elif isinstance(parsed, (list, tuple)):
            names = [str(value) for value in parsed]
    args = metadata.get("args")
    parsed_args = ast.literal_eval(args) if isinstance(args, str) and args else {}
    end2end = bool(ast.literal_eval(metadata.get("end2end", "False"))) if isinstance(metadata.get("end2end"), str) else bool(metadata.get("end2end"))
    return {
        "metadata": metadata,
        "names": names,
        "mask_dim": 32,
        "input_name": session.get_inputs()[0].name,
        "output_names": [output.name for output in session.get_outputs()],
        "imgsz": imgsz,
        "end2end": end2end or bool(parsed_args.get("nms", False)),
    }


def scale_boxes_to_original(boxes: np.ndarray, info: LetterboxInfo, orig_shape: tuple[int, int]) -> np.ndarray:
    orig_h, orig_w = orig_shape
    scaled = boxes.astype(np.float32).copy()
    scaled[:, [0, 2]] = (scaled[:, [0, 2]] - info.left) / info.gain
    scaled[:, [1, 3]] = (scaled[:, [1, 3]] - info.top) / info.gain
    scaled[:, [0, 2]] = np.clip(scaled[:, [0, 2]], 0, orig_w)
    scaled[:, [1, 3]] = np.clip(scaled[:, [1, 3]], 0, orig_h)
    return scaled


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    out = np.empty_like(boxes, dtype=np.float32)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return out


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area1 = max(0.0, float((box[2] - box[0]) * (box[3] - box[1])))
    area2 = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    union = area1 + area2 - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def nms_class_aware(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou_thres: float, max_det: int) -> list[int]:
    keep: list[int] = []
    for class_id in np.unique(classes):
        class_indices = np.where(classes == class_id)[0]
        order = class_indices[np.argsort(-scores[class_indices])]
        while order.size:
            current = int(order[0])
            keep.append(current)
            if order.size == 1:
                break
            overlaps = box_iou(boxes[current], boxes[order[1:]])
            order = order[1:][overlaps <= iou_thres]
    keep.sort(key=lambda idx: float(scores[idx]), reverse=True)
    return keep[:max_det]


def parse_detections(
    output0: np.ndarray,
    info: LetterboxInfo,
    orig_shape: tuple[int, int],
    names: list[str],
    conf_thres: float,
    iou_thres: float,
    max_segments: int,
    mask_dim: int,
    end2end: bool,
) -> list[Detection]:
    pred = output0[0]
    detections: list[Detection] = []

    if pred.ndim != 2:
        raise RuntimeError(f"Unexpected detection tensor rank: {output0.shape}")

    if end2end or pred.shape[-1] == 6 + mask_dim:
        rows = pred[pred[:, 4] > conf_thres]
        rows = rows[np.argsort(-rows[:, 4])]
        if max_segments > 0:
            rows = rows[:max_segments]
        if rows.size == 0:
            return []
        boxes_original = scale_boxes_to_original(rows[:, :4], info, orig_shape)
        for row, box_original in zip(rows, boxes_original):
            class_id = int(round(float(row[5])))
            detections.append(
                Detection(
                    box_input=row[:4].astype(np.float32),
                    box_original=box_original.astype(np.float32),
                    confidence=float(row[4]),
                    class_id=class_id,
                    class_name=names[class_id] if 0 <= class_id < len(names) else f"unknown_class_{class_id}",
                    coeffs=row[6 : 6 + mask_dim].astype(np.float32),
                )
            )
        return detections

    # Classic YOLO segmentation export: [B, 4 + classes + mask_dim, anchors].
    channels, anchors = pred.shape
    num_classes = channels - 4 - mask_dim
    if num_classes <= 0:
        raise RuntimeError(f"Cannot infer classes from detection shape {output0.shape}")
    boxes_xywh = pred[:4, :].T
    class_scores = pred[4 : 4 + num_classes, :].T
    coeffs = pred[4 + num_classes : 4 + num_classes + mask_dim, :].T
    classes = class_scores.argmax(axis=1).astype(np.int32)
    scores = class_scores[np.arange(anchors), classes]
    candidate_mask = scores > conf_thres
    if not np.any(candidate_mask):
        return []
    boxes = xywh_to_xyxy(boxes_xywh[candidate_mask])
    scores = scores[candidate_mask]
    classes = classes[candidate_mask]
    coeffs = coeffs[candidate_mask]
    keep = nms_class_aware(boxes, scores, classes, iou_thres, max_segments if max_segments > 0 else 300)
    boxes = boxes[keep]
    boxes_original = scale_boxes_to_original(boxes, info, orig_shape)
    for idx, box_input, box_original in zip(keep, boxes, boxes_original):
        class_id = int(classes[idx])
        detections.append(
            Detection(
                box_input=box_input.astype(np.float32),
                box_original=box_original.astype(np.float32),
                confidence=float(scores[idx]),
                class_id=class_id,
                class_name=names[class_id] if 0 <= class_id < len(names) else f"unknown_class_{class_id}",
                coeffs=coeffs[idx].astype(np.float32),
            )
        )
    return detections


def crop_logits_to_box(logits: np.ndarray, box: np.ndarray) -> np.ndarray:
    h, w = logits.shape
    x1, y1, x2, y2 = np.rint(box).astype(np.int32)
    x1 = max(0, min(x1, w))
    x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h))
    y2 = max(0, min(y2, h))
    cropped = logits.copy()
    cropped[:y1, :] = 0
    cropped[y2:, :] = 0
    cropped[:, :x1] = 0
    cropped[:, x2:] = 0
    return cropped


def combine_mask_logits(proto: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    channels, mask_h, mask_w = proto.shape
    return (coeffs @ proto.reshape(channels, -1)).reshape(mask_h, mask_w).astype(np.float32)


def clean_mask(mask_255: np.ndarray) -> np.ndarray:
    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(mask_255, cv2.MORPH_OPEN, kernel, iterations=1)
    return cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)




def build_native_mode_mask(proto: np.ndarray, detection: Detection, orig_shape: tuple[int, int]) -> np.ndarray:
    orig_h, orig_w = orig_shape
    _, proto_h, proto_w = proto.shape
    logits = combine_mask_logits(proto, detection.coeffs)

    gain = min(proto_h / orig_h, proto_w / orig_w)
    pad_w = (proto_w - orig_w * gain) / 2
    pad_h = (proto_h - orig_h * gain) / 2
    top = int(round(pad_h - 0.1))
    left = int(round(pad_w - 0.1))
    bottom = proto_h - int(round(pad_h + 0.1))
    right = proto_w - int(round(pad_w + 0.1))
    top = max(0, min(top, proto_h - 1))
    left = max(0, min(left, proto_w - 1))
    bottom = max(top + 1, min(bottom, proto_h))
    right = max(left + 1, min(right, proto_w))

    unpadded = logits[top:bottom, left:right]
    original_logits = cv2.resize(unpadded, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    original_logits = crop_logits_to_box(original_logits, detection.box_original)
    return clean_mask((original_logits > 0.0).astype(np.uint8) * 255)


def clamp_bbox(box: np.ndarray, orig_shape: tuple[int, int]) -> list[int]:
    orig_h, orig_w = orig_shape
    x1, y1, x2, y2 = [int(round(float(value))) for value in box]
    return [
        max(0, min(x1, orig_w)),
        max(0, min(y1, orig_h)),
        max(0, min(x2, orig_w)),
        max(0, min(y2, orig_h)),
    ]


def save_mask(path: Path, mask_255: np.ndarray) -> None:
    Image.fromarray(mask_255, mode="L").save(path)


def save_cutout(path: Path, image_rgb: np.ndarray, mask_255: np.ndarray) -> None:
    rgba = np.dstack([image_rgb, mask_255]).astype(np.uint8)
    Image.fromarray(rgba, mode="RGBA").save(path)


def save_overlay(path: Path, image_rgb: np.ndarray, mask_255: np.ndarray, bbox: list[int], label: str) -> None:
    overlay = image_rgb.astype(np.float32).copy()
    orange = np.array([215, 129, 42], dtype=np.float32)
    mask = mask_255 > 0
    overlay[mask] = overlay[mask] * 0.55 + orange * 0.45
    out = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(out)
    x1, y1, x2, y2 = bbox
    draw.rectangle([x1, y1, x2, y2], outline=(215, 129, 42), width=3)
    draw.text((x1 + 4, max(0, y1 - 16)), label, fill=(255, 255, 255))
    out.save(path)


def build_fallback(image_rgb: np.ndarray, image_name: str, image_dir: Path, cutout_ms: float) -> SegmentRecord:
    orig_h, orig_w = image_rgb.shape[:2]
    mask = np.full((orig_h, orig_w), 255, dtype=np.uint8)
    mask_path = image_dir / "seg_1_mask.png"
    cutout_path = image_dir / "seg_1_cutout.png"
    overlay_path = image_dir / "seg_1_overlay.png"
    save_mask(mask_path, mask)
    save_cutout(cutout_path, image_rgb, mask)
    save_overlay(overlay_path, image_rgb, mask, [0, 0, orig_w, orig_h], "full_image_fallback")
    return SegmentRecord(
        image=image_name,
        segment_id="seg_1",
        class_id=None,
        class_name="full_image_fallback",
        confidence=None,
        bbox=[0, 0, orig_w, orig_h],
        mask_pixels=int(mask.size),
        mask_coverage_pct=100.0,
        cutout_ms=cutout_ms,
        mask_path=str(mask_path),
        cutout_path=str(cutout_path),
        overlay_path=str(overlay_path),
        detection_source="full_image_fallback",
    )


def write_manifest(image_dir: Path, image_path: Path, info: LetterboxInfo, detections: list[Detection], elapsed: dict) -> None:
    payload = {
        "image": str(image_path),
        "letterbox": asdict(info),
        "detections": [
            {
                "class_id": det.class_id,
                "class_name": det.class_name,
                "confidence": det.confidence,
                "box_input": [float(v) for v in det.box_input],
                "box_original": [float(v) for v in det.box_original],
            }
            for det in detections
        ],
        "timings_ms": elapsed,
    }
    (image_dir / "manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def process_image(
    image_path: Path,
    image_output_dir: Path,
    session: ort.InferenceSession,
    config: dict,
    args: argparse.Namespace,
) -> list[SegmentRecord]:
    image_output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    image_rgb = load_rgb_image(image_path)
    orig_h, orig_w = image_rgb.shape[:2]
    decode_ms = (time.perf_counter() - start) * 1000

    prep_start = time.perf_counter()
    letterboxed, info = letterbox_rgb(image_rgb, args.imgsz)
    input_tensor = nchw_float32(letterboxed)
    prep_ms = (time.perf_counter() - prep_start) * 1000

    infer_start = time.perf_counter()
    outputs = session.run(config["output_names"], {config["input_name"]: input_tensor})
    infer_ms = (time.perf_counter() - infer_start) * 1000
    output0 = outputs[0]
    output1 = outputs[1]
    proto = output1[0].astype(np.float32)

    post_start = time.perf_counter()
    detections = parse_detections(
        output0=output0,
        info=info,
        orig_shape=(orig_h, orig_w),
        names=config["names"],
        conf_thres=args.conf,
        iou_thres=args.iou,
        max_segments=args.max_segments,
        mask_dim=config["mask_dim"],
        end2end=config["end2end"],
    )
    post_ms = (time.perf_counter() - post_start) * 1000

    write_manifest(
        image_output_dir,
        image_path,
        info,
        detections,
        {"decode": round(decode_ms, 3), "preprocess": round(prep_ms, 3), "inference": round(infer_ms, 3), "postprocess_parse": round(post_ms, 3)},
    )

    records: list[SegmentRecord] = []
    if not detections:
        cutout_start = time.perf_counter()
        record = build_fallback(image_rgb, image_path.name, image_output_dir, 0.0)
        record.cutout_ms = round((time.perf_counter() - cutout_start) * 1000, 3)
        records.append(record)
        return records

    for detection in detections:
        cutout_start = time.perf_counter()
        mask = build_native_mode_mask(proto, detection, (orig_h, orig_w))
        mask_pixels = int(np.count_nonzero(mask))
        if mask_pixels == 0:
            continue
        bbox = clamp_bbox(detection.box_original, (orig_h, orig_w))
        segment_id = f"seg_{len(records) + 1}"
        mask_path = image_output_dir / f"{segment_id}_mask.png"
        cutout_path = image_output_dir / f"{segment_id}_cutout.png"
        overlay_path = image_output_dir / f"{segment_id}_overlay.png"
        save_mask(mask_path, mask)
        save_cutout(cutout_path, image_rgb, mask)
        label = f"{detection.class_name} {detection.confidence:.3f}"
        save_overlay(overlay_path, image_rgb, mask, bbox, label)
        cutout_ms = round((time.perf_counter() - cutout_start) * 1000, 3)
        records.append(
            SegmentRecord(
                image=image_path.name,
                segment_id=segment_id,
                class_id=detection.class_id,
                class_name=detection.class_name,
                confidence=round(detection.confidence, 6),
                bbox=bbox,
                mask_pixels=mask_pixels,
                mask_coverage_pct=round(mask_pixels / float(orig_h * orig_w) * 100, 4),
                cutout_ms=cutout_ms,
                mask_path=str(mask_path),
                cutout_path=str(cutout_path),
                overlay_path=str(overlay_path),
                detection_source="yolo_direct_onnx",
            )
        )
    return records


def write_summary(output_dir: Path, records: list[SegmentRecord], config: dict, args: argparse.Namespace) -> None:
    payload = {
        "model": str(args.model),
        "input_dir": str(args.input_dir),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "max_segments": args.max_segments,
        "mask_mode": "native",
        "input_name": config["input_name"],
        "output_names": config["output_names"],
        "end2end": config["end2end"],
        "class_names": config["names"],
        "records": [asdict(record) for record in records],
    }
    (output_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path = output_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(records[0]).keys()) if records else list(SegmentRecord.__dataclass_fields__.keys()))
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or args.input_dir / "onnx_results"
    if args.clean and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")
    if not args.input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {args.input_dir}")

    providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(args.model), providers=providers)
    config = read_model_config(session, args.imgsz)

    image_paths = list(iter_images(args.input_dir))
    if not image_paths:
        raise RuntimeError(f"No images found in {args.input_dir}")

    print(f"Model: {args.model}")
    print(f"Provider: {session.get_providers()}")
    print(f"Input: {config['input_name']} -> outputs {config['output_names']}")
    print(f"End-to-end: {config['end2end']}")
    print("Mask mode: native")
    print(f"Images: {len(image_paths)}")
    print(f"Output: {output_dir}")

    all_records: list[SegmentRecord] = []
    for image_path in image_paths:
        image_start = time.perf_counter()
        image_dir = output_dir / image_path.stem
        records = process_image(image_path, image_dir, session, config, args)
        elapsed_ms = (time.perf_counter() - image_start) * 1000
        all_records.extend(records)
        top = records[0] if records else None
        if top:
            print(
                f"{image_path.name}: {len(records)} record(s), top={top.class_name}, "
                f"conf={top.confidence}, coverage={top.mask_coverage_pct}%, "
                f"cutout={top.cutout_ms:.1f} ms, total={elapsed_ms:.1f} ms"
            )
        else:
            print(f"{image_path.name}: no records, {elapsed_ms:.1f} ms")

    write_summary(output_dir, all_records, config, args)
    print(f"Wrote {len(all_records)} segment record(s).")
    print(f"Summary: {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
