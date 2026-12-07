from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import onnx
from onnxruntime.transformers import float16
from ultralytics import YOLO
from ultralytics.utils.torch_utils import strip_optimizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train any Ultralytics YOLO segmentation model (e.g. yolo26s-seg.pt, or future YOLO drops) "
            "on a remapped 6-class garment dataset and export a static simplified one2many ONNX bundle."
        )
    )
    parser.add_argument("--data", type=Path, required=True, help="Path to merged data.yaml.")
    parser.add_argument(
        "--model",
        type=str,
        default="yolo26s-seg.pt",
        help="Base Ultralytics segmentation checkpoint (default: yolo26s-seg.pt).",
    )
    parser.add_argument("--imgsz", type=int, default=768, help="Training and ONNX export size (default: 768).")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs (default: 100).")
    parser.add_argument("--patience", type=int, default=25, help="Early stopping patience (default: 25).")
    parser.add_argument("--close-mosaic", type=int, default=15, help="Disable mosaic for the final N epochs (default: 15).")
    parser.add_argument("--batch", type=int, default=-1, help="Batch size (-1 = AutoBatch).")
    parser.add_argument("--device", type=str, default="0", help="Training device (default: 0).")
    parser.add_argument("--workers", type=int, default=8, help="Dataloader workers (default: 8).")
    parser.add_argument(
        "--cache",
        type=str,
        default="false",
        choices=("false", "ram", "disk"),
        help="Ultralytics dataset caching mode: false, ram, or disk (default: false).",
    )
    parser.add_argument("--project", type=Path, default=Path("runs/segment"), help="Ultralytics run directory.")
    parser.add_argument("--name", type=str, default="garment_yolo26s_6cls", help="Run name.")
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=Path("models"),
        help="Directory where stripped .pt and static one2many .onnx are written.",
    )
    parser.add_argument(
        "--export-stem",
        type=str,
        default="YOLO26s-seg",
        help="Output stem for exported weights (default: YOLO26s-seg).",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17).")
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="Keep FP32 ONNX weights instead of converting internal weights to FP16 (keep_io_types=True).",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_static_one2many_onnx(
    best_pt: Path,
    export_dir: Path,
    export_stem: str,
    imgsz: int,
    opset: int,
    use_fp16: bool = True,
) -> tuple[Path, Path]:
    export_dir.mkdir(parents=True, exist_ok=True)
    stripped_pt = export_dir / f"{export_stem}.pt"
    onnx_path = export_dir / f"{export_stem}.onnx"

    strip_optimizer(str(best_pt), str(stripped_pt))
    export_model = YOLO(str(stripped_pt))
    # Export higher-recall one2many head as a static simplified ONNX graph (client-side NMS).
    if hasattr(export_model.model.model[-1], "end2end"):
        export_model.model.model[-1].end2end = False

    exported = Path(
        export_model.export(
            format="onnx",
            imgsz=imgsz,
            dynamic=False,
            simplify=True,
            opset=opset,
        )
    ).resolve()
    if exported != onnx_path.resolve():
        exported.replace(onnx_path)
    if use_fp16:
        fp16_model = float16.convert_float_to_float16(
            onnx.load(str(onnx_path)),
            keep_io_types=True,
        )
        onnx.save(fp16_model, str(onnx_path))
    return stripped_pt, onnx_path


def main() -> None:
    args = parse_args()
    data_yaml = args.data.resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_yaml}")

    model = YOLO(args.model)
    # Dress-preserving augmentation schedule:
    # - mosaic=0.4 + close_mosaic=20 prevents chopping full-length dresses in half during late epochs
    # - overlap_mask=False keeps overlapping garments (jacket over top, dress) as independent crisp masks
    # - moderate scale/translate keeps full silhouettes intact
    cache_mode: bool | str = False if args.cache == "false" else args.cache
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        cache=cache_mode,
        project=str(args.project),
        name=args.name,
        cos_lr=True,
        mosaic=0.4,
        close_mosaic=args.close_mosaic,
        scale=0.35,
        translate=0.1,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.35,
        overlap_mask=False,
        mask_ratio=4,
        plots=True,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Expected best weights not found at {best_pt}")

    stripped_pt, onnx_path = export_static_one2many_onnx(
        best_pt=best_pt,
        export_dir=args.export_dir.resolve(),
        export_stem=args.export_stem,
        imgsz=args.imgsz,
        opset=args.opset,
        use_fp16=not args.fp32,
    )

    digest = sha256_file(onnx_path)
    print("\n=== Training & Export Complete ===")
    print(f"Stripped .pt : {stripped_pt} ({stripped_pt.stat().st_size / 1e6:.2f} MB)")
    print(f"Static .onnx : {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)")
    print(f"ONNX SHA-256 : {digest}")
    print("\nTo integrate into the browser extension:")
    print(f"  1. Copy {onnx_path.name} into models/{onnx_path.name}")
    print(f"  2. From ext/, run: npm run model:use -- ../models/{onnx_path.name}")
    print("  3. From ext/, run: npm run typecheck && npm run test:segmentation && npm run build && npm run verify:bundle")


if __name__ == "__main__":
    main()
