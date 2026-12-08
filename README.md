# fitryon

Browser extension for extracting transparent clothing cutouts from images and video frames—100% locally in your browser using [ONNX Runtime Web](https://onnxruntime.ai/) (WebGPU with WASM fallback). No backend, no accounts, no uploads.

Works on **Chrome, Edge, Brave, Arc, Vivaldi, Opera**, and other Chromium 119+ browsers (Firefox and Safari are not supported yet).

[![fitryon demo](docs/demo.gif)](https://fitryon.com)

*[Watch full 1440p60 demo on fitryon.com](https://fitryon.com) · [Download MP4](https://github.com/MathiasMagambo/fitryon/releases/download/v1.0.0/fitryon-demo.mp4)*

## Install

**[Download fitryon-chrome.zip (latest)](https://github.com/MathiasMagambo/fitryon/releases/latest/download/fitryon-chrome.zip)** · [All releases](https://github.com/MathiasMagambo/fitryon/releases)

1. Download and unzip `fitryon-chrome.zip`.
2. Open your browser's extensions page (`chrome://extensions`, `edge://extensions`, `brave://extensions`, etc.) and enable **Developer mode**.
3. Click **Load unpacked** and select the unzipped `fitryon-chrome` folder.

## Features

- **1-click cutouts** on images and autoplaying videos (pauses & freezes the frame while active)
- **Multi-garment detection** (`dress`, `top`, `outerwear`, `skirt`, `trousers`, `shorts`) with pixel-accurate hover selection, copy PNG, and download
- **Local history** saved in IndexedDB via the popup and options gallery
- **Site-adaptive overlays** and automatic close 2s after scrolling out of view

## Build from Source

Requires Node.js 20+.

```bash
cd ext
npm ci
npm run build
```

Load `ext/build/chrome-mv3-prod` via **Load unpacked** on your browser's extensions page.

## Checks

```bash
cd ext
npm run typecheck
npm run test:content
npm run test:segmentation
npm run verify:bundle
```

## Swapping the Model

Any compatible YOLO segmentation `.onnx` model (`[1, 4+C+32, 12096]` + `[1, 32, 192, 192]` or end-to-end `[1, 300, 38]`) can be plugged in:

```bash
# Export from an Ultralytics .pt checkpoint (optional)
python onnx/export_onnx.py --source path/to/best.pt --output-stem my-model --no-pt

# Point the extension manifest at the new model and update its SHA-256
cd ext
npm run model:use -- ../models/my-model.onnx
npm run build
```

Training scripts and Colab notebook live in [`training/`](training/). Direct ONNX CLI testing lives in [`onnx/direct_onnx_segmentation.py`](onnx/direct_onnx_segmentation.py).

## Privacy

Everything runs locally on your device. See [PRIVACY.md](PRIVACY.md).

## License & Model Notice

- **Code & scripts:** [GNU AGPL-3.0](LICENSE) (uses [Ultralytics](https://github.com/ultralytics/ultralytics) for training/export).
- **Bundled weights (`models/YOLO26s-seg.onnx`):** Fine-tuned on [Fashionpedia](https://fashionpedia.github.io/home/) and [DeepFashion2](https://github.com/switchablenorms/DeepFashion2). DeepFashion2 restricts derivative weights to **non-commercial research use**; retrain on a commercially permissive dataset if you need commercial weights.
