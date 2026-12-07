from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from onnxruntime.transformers import float16
from ultralytics import YOLO
from ultralytics.utils.torch_utils import strip_optimizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS_DIR = ROOT / "models"

DEFAULT_SOURCE_MODEL_PATH = HERE / "best.pt"
DEFAULT_OUTPUT_STEM = "YOLO26s-seg"

# Keep export settings aligned with the extension defaults we use for this model.
DEFAULT_EXPORT_IMGSZ = 768
EXPORT_OPSET = 17


def size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strip optimizer weights from any Ultralytics YOLO segmentation checkpoint and export a static simplified one2many ONNX model to models/."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE_MODEL_PATH,
        help="Path to the trained PyTorch checkpoint (default: onnx/best.pt).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=MODELS_DIR,
        help="Destination directory for exported weights (default: models/).",
    )
    parser.add_argument(
        "--output-stem",
        type=str,
        default=DEFAULT_OUTPUT_STEM,
        help=f"Output filename stem inside --output-dir (default: {DEFAULT_OUTPUT_STEM}).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_EXPORT_IMGSZ,
        help=f"Square ONNX input size (default: {DEFAULT_EXPORT_IMGSZ}).",
    )
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="Keep full FP32 weights instead of converting internal weights to FP16 (keep_io_types=True).",
    )
    parser.add_argument(
        "--no-pt",
        action="store_true",
        help="Remove the intermediate stripped .pt file after exporting .onnx.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_model_path = args.source.resolve()
    if not source_model_path.exists():
        raise FileNotFoundError(f"Source checkpoint not found: {source_model_path}")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stripped_model_path = output_dir / f"{args.output_stem}.pt"
    onnx_model_path = output_dir / f"{args.output_stem}.onnx"

    print(f"Stripping optimizer from {source_model_path.name} -> {stripped_model_path.name}")
    if source_model_path != stripped_model_path.resolve():
        strip_optimizer(str(source_model_path), str(stripped_model_path))
    else:
        strip_optimizer(str(source_model_path))

    print(f"Exporting {stripped_model_path.name} -> {onnx_model_path.name} (one2many static simplified, imgsz={args.imgsz})")
    model = YOLO(str(stripped_model_path))
    # Export the higher-recall one2many head as a static simplified graph (NMS runs client-side).
    if hasattr(model.model.model[-1], "end2end"):
        model.model.model[-1].end2end = False
    export_path = Path(
        model.export(
            format="onnx",
            imgsz=args.imgsz,
            dynamic=False,
            simplify=True,
            opset=EXPORT_OPSET,
        )
    ).resolve()

    if export_path != onnx_model_path.resolve():
        export_path.replace(onnx_model_path)

    if not args.fp32:
        print(f"Converting {onnx_model_path.name} internal weights to FP16 (keep_io_types=True)...")
        fp16_model = float16.convert_float_to_float16(
            onnx.load(str(onnx_model_path)),
            keep_io_types=True,
        )
        onnx.save(fp16_model, str(onnx_model_path))

    if args.no_pt and stripped_model_path != source_model_path and stripped_model_path.exists():
        stripped_model_path.unlink()

    print("")
    print(f"Source checkpoint : {source_model_path}")
    if stripped_model_path.exists():
        print(f"Stripped checkpoint: {stripped_model_path} ({size_mb(stripped_model_path):.3f} MB)")
    print(f"ONNX export       : {onnx_model_path} ({size_mb(onnx_model_path):.3f} MB)")
    print(f"Activate in ext/  : cd ext && npm run model:use -- {onnx_model_path}")


if __name__ == "__main__":
    main()
