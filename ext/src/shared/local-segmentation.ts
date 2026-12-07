import type { InferenceSession, Tensor } from "onnxruntime-web/wasm";

import {
  MAX_DECODED_PIXELS,
  MAX_GENERATED_PNG_BYTES,
  MAX_IMAGE_BYTES,
  MAX_RUNTIME_RESULT_BYTES
} from "./constants";
import {
  LocalSegmentationError,
  createCutoutRgba,
  postprocessModelTensors,
  prepareModelInput,
  toLocalSegmentationError,
  validateModelContract,
  validateModelTensors,
  type CoreSegment,
  type CroppedBinaryMask,
  type DecodedRgbImage,
  type PreparedModelInput,
  type TensorLike
} from "./local-segmentation-core";
import type {
  LocalClothingSegment,
  LocalCutout,
  LocalErrorCode,
  LocalSegmentation
} from "./local-types";

export {
  LocalSegmentationError,
  isLocalSegmentationError,
  toLocalSegmentationError
} from "./local-segmentation-core";
export type {
  CoreSegment,
  CroppedBinaryMask,
  DecodedRgbImage
} from "./local-segmentation-core";

export type LocalSegmentationRun = {
  imageWidth: number;
  imageHeight: number;
  segments: LocalClothingSegment[];
  masks: ReadonlyMap<string, Uint8Array>;
};

function requirePositiveDimensions(width: number, height: number): number {
  if (
    !Number.isSafeInteger(width) ||
    !Number.isSafeInteger(height) ||
    width <= 0 ||
    height <= 0
  ) {
    throw new LocalSegmentationError(
      "LOCAL_SEGMENT_DECODE_FAILED",
      "Decoded image dimensions are invalid."
    );
  }
  const pixels = width * height;
  if (!Number.isSafeInteger(pixels)) {
    throw new LocalSegmentationError(
      "LOCAL_SEGMENT_IMAGE_TOO_LARGE",
      "Decoded image dimensions are too large."
    );
  }
  return pixels;
}

function createCanvasContext(
  width: number,
  height: number,
  failureCode: LocalErrorCode,
  failureMessage: string
): { canvas: OffscreenCanvas; context: OffscreenCanvasRenderingContext2D } {
  try {
    const canvas = new OffscreenCanvas(width, height);
    const context = canvas.getContext("2d", { willReadFrequently: true });
    if (!context) {
      throw new LocalSegmentationError(failureCode, failureMessage);
    }
    return { canvas, context };
  } catch (error) {
    throw toLocalSegmentationError(error, failureCode, failureMessage);
  }
}

async function blobToDataUrl(
  blob: Blob,
  failureCode: LocalErrorCode,
  failureMessage: string
): Promise<string> {
  try {
    const bytes = new Uint8Array(await blob.arrayBuffer());
    const chunks: string[] = [];
    const chunkSize = 32_768;
    for (let offset = 0; offset < bytes.length; offset += chunkSize) {
      chunks.push(
        String.fromCharCode(...bytes.subarray(offset, offset + chunkSize))
      );
    }
    const mediaType = blob.type || "application/octet-stream";
    return `data:${mediaType};base64,${btoa(chunks.join(""))}`;
  } catch (error) {
    throw toLocalSegmentationError(error, failureCode, failureMessage);
  }
}

function estimateBase64ByteLength(dataUrl: string): number {
  const comma = dataUrl.indexOf(",");
  if (comma === -1) return dataUrl.length;
  const base64 = dataUrl.slice(comma + 1);
  let padding = 0;
  if (base64.endsWith("==")) padding = 2;
  else if (base64.endsWith("=")) padding = 1;
  return Math.floor((base64.length * 3) / 4) - padding;
}

const MAX_MASK_PREVIEW_EDGE_PX = 512;
let sharedPngCanvas: HTMLCanvasElement | null = null;

function createImageDataView(
  rgba: Uint8ClampedArray,
  width: number,
  height: number
): ImageData {
  // Avoid copying multi-megabyte RGBA buffers when already backed by an ArrayBuffer.
  const bufferView =
    rgba.buffer instanceof ArrayBuffer
      ? (rgba as Uint8ClampedArray<ArrayBuffer>)
      : new Uint8ClampedArray(rgba);
  return new ImageData(bufferView, width, height);
}

async function encodeRgbaToPngDataUrl(
  width: number,
  height: number,
  rgba: Uint8ClampedArray,
  tooLargeCode: LocalErrorCode,
  tooLargeMessage: string,
  failureCode: LocalErrorCode,
  failureMessage: string
): Promise<string> {
  // OffscreenCanvas.convertToBlob() is throttled to ~1 Hz (~1,000 ms/call) inside Chrome offscreen documents.
  // Use synchronous HTMLCanvasElement.toDataURL() (~1 ms) whenever DOM canvas is available.
  if (
    typeof document !== "undefined" &&
    typeof document.createElement === "function"
  ) {
    const canvas = sharedPngCanvas ?? (sharedPngCanvas = document.createElement("canvas"));
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    if (!context) {
      throw new LocalSegmentationError(failureCode, failureMessage);
    }
    context.putImageData(createImageDataView(rgba, width, height), 0, 0);
    const dataUrl = canvas.toDataURL("image/png");
    if (!dataUrl.startsWith("data:image/png;base64,")) {
      throw new LocalSegmentationError(failureCode, failureMessage);
    }
    if (estimateBase64ByteLength(dataUrl) > MAX_GENERATED_PNG_BYTES) {
      throw new LocalSegmentationError(tooLargeCode, tooLargeMessage);
    }
    return dataUrl;
  }

  const { canvas, context } = createCanvasContext(
    width,
    height,
    failureCode,
    failureMessage
  );
  context.putImageData(createImageDataView(rgba, width, height), 0, 0);
  const blob = await canvas.convertToBlob({ type: "image/png" });
  if (!blob) {
    throw new LocalSegmentationError(failureCode, failureMessage);
  }
  if (blob.size > MAX_GENERATED_PNG_BYTES) {
    throw new LocalSegmentationError(tooLargeCode, tooLargeMessage);
  }
  return await blobToDataUrl(blob, failureCode, failureMessage);
}

export async function decodeImageBlob(blob: Blob): Promise<DecodedRgbImage> {
  if (!(blob instanceof Blob)) {
    throw new LocalSegmentationError(
      "LOCAL_INVALID_REQUEST",
      "A local source image blob is required."
    );
  }
  if (blob.size > MAX_IMAGE_BYTES) {
    throw new LocalSegmentationError(
      "LOCAL_SEGMENT_SOURCE_TOO_LARGE",
      "The compressed image exceeds the local size limit."
    );
  }

  let bitmap: ImageBitmap;
  try {
    bitmap = await createImageBitmap(blob, {
      imageOrientation: "from-image",
      premultiplyAlpha: "none",
      colorSpaceConversion: "default"
    });
  } catch (error) {
    throw new LocalSegmentationError(
      "LOCAL_SEGMENT_DECODE_FAILED",
      "Local image decoding failed.",
      error
    );
  }

  try {
    const pixels = requirePositiveDimensions(bitmap.width, bitmap.height);
    if (pixels > MAX_DECODED_PIXELS) {
      throw new LocalSegmentationError(
        "LOCAL_SEGMENT_IMAGE_TOO_LARGE",
        "The decoded image exceeds the local pixel limit."
      );
    }
    const { context } = createCanvasContext(
      bitmap.width,
      bitmap.height,
      "LOCAL_SEGMENT_DECODE_FAILED",
      "Local image decoding failed."
    );
    context.drawImage(bitmap, 0, 0);
    const rgba = context.getImageData(0, 0, bitmap.width, bitmap.height).data;
    const rgb = new Uint8Array(pixels * 3);
    for (let pixel = 0; pixel < pixels; pixel += 1) {
      const source = pixel * 4;
      const destination = pixel * 3;
      rgb[destination] = rgba[source];
      rgb[destination + 1] = rgba[source + 1];
      rgb[destination + 2] = rgba[source + 2];
    }
    return { width: bitmap.width, height: bitmap.height, rgb };
  } catch (error) {
    throw toLocalSegmentationError(
      error,
      "LOCAL_SEGMENT_DECODE_FAILED",
      "Local image decoding failed."
    );
  } finally {
    try {
      bitmap.close();
    } catch {
      // Decoded pixels no longer depend on the bitmap.
    }
  }
}

export async function encodeMaskPreview(
  mask: CroppedBinaryMask
): Promise<string> {
  const expectedLength = mask.width * mask.height;
  if (
    !Number.isSafeInteger(mask.width) ||
    !Number.isSafeInteger(mask.height) ||
    mask.width <= 0 ||
    mask.height <= 0 ||
    !Number.isSafeInteger(expectedLength) ||
    !(mask.data instanceof Uint8Array) ||
    mask.data.length !== expectedLength
  ) {
    throw new LocalSegmentationError(
      "LOCAL_SEGMENT_POSTPROCESS_FAILED",
      "The cropped mask is invalid."
    );
  }

  try {
    // Cap preview PNG dimensions (content.ts stretches maskDataUrl to the display crop),
    // while the full-resolution binary mask stays retained in memory for createLocalCutout().
    const maxEdge = Math.max(mask.width, mask.height);
    let previewWidth = mask.width;
    let previewHeight = mask.height;
    let rgba: Uint8ClampedArray;
    if (maxEdge > MAX_MASK_PREVIEW_EDGE_PX) {
      const scale = MAX_MASK_PREVIEW_EDGE_PX / maxEdge;
      previewWidth = Math.max(1, Math.round(mask.width * scale));
      previewHeight = Math.max(1, Math.round(mask.height * scale));
      rgba = new Uint8ClampedArray(previewWidth * previewHeight * 4);
      const srcW = mask.width;
      const srcH = mask.height;
      const srcData = mask.data;
      for (let py = 0; py < previewHeight; py += 1) {
        const sy = Math.min(srcH - 1, Math.floor(((py + 0.5) * srcH) / previewHeight));
        const srcRow = sy * srcW;
        const dstRow = py * previewWidth;
        for (let px = 0; px < previewWidth; px += 1) {
          const sx = Math.min(srcW - 1, Math.floor(((px + 0.5) * srcW) / previewWidth));
          const value = srcData[srcRow + sx];
          const destination = (dstRow + px) * 4;
          rgba[destination] = value;
          rgba[destination + 1] = value;
          rgba[destination + 2] = value;
          rgba[destination + 3] = 255;
        }
      }
    } else {
      rgba = new Uint8ClampedArray(expectedLength * 4);
      for (let pixel = 0; pixel < expectedLength; pixel += 1) {
        const value = mask.data[pixel];
        const destination = pixel * 4;
        rgba[destination] = value;
        rgba[destination + 1] = value;
        rgba[destination + 2] = value;
        rgba[destination + 3] = 255;
      }
    }
    return await encodeRgbaToPngDataUrl(
      previewWidth,
      previewHeight,
      rgba,
      "LOCAL_SEGMENT_RESULT_TOO_LARGE",
      "The local mask PNG exceeds the result size limit.",
      "LOCAL_SEGMENT_POSTPROCESS_FAILED",
      "Local mask PNG encoding failed."
    );
  } catch (error) {
    throw toLocalSegmentationError(
      error,
      "LOCAL_SEGMENT_POSTPROCESS_FAILED",
      "Local mask PNG encoding failed."
    );
  }
}

async function materializeSegments(
  coreSegments: readonly CoreSegment[]
): Promise<{
  segments: LocalClothingSegment[];
  masks: ReadonlyMap<string, Uint8Array>;
}> {
  const segments: LocalClothingSegment[] = [];
  const masks = new Map<string, Uint8Array>();
  for (const coreSegment of coreSegments) {
    if (coreSegment.mask) {
      const maskDataUrl = await encodeMaskPreview(coreSegment.mask);
      masks.set(coreSegment.id, coreSegment.mask.data);
      segments.push({
        id: coreSegment.id,
        className: coreSegment.className,
        confidence: coreSegment.confidence,
        bbox: coreSegment.bbox,
        detectionSource: coreSegment.detectionSource,
        maskDataUrl
      });
    } else {
      segments.push({
        id: coreSegment.id,
        className: coreSegment.className,
        confidence: coreSegment.confidence,
        bbox: coreSegment.bbox,
        detectionSource: coreSegment.detectionSource,
        maskDataUrl: null
      });
    }
  }
  return { segments, masks };
}
type TensorConstructor = new (
  type: "float32",
  data: Float32Array,
  dimensions: readonly number[]
) => Tensor;

async function runPreparedInference(
  session: InferenceSession,
  prepared: PreparedModelInput,
  TensorClass: TensorConstructor
): Promise<InferenceSession.OnnxValueMapType> {
  let inputTensor: Tensor | undefined;
  try {
    inputTensor = new TensorClass(
      "float32",
      prepared.data,
      prepared.dimensions
    );
    return await session.run({ images: inputTensor });
  } catch (error) {
    throw new LocalSegmentationError(
      "LOCAL_SEGMENT_INFERENCE_FAILED",
      "Local model inference failed.",
      error
    );
  } finally {
    try {
      inputTensor?.dispose();
    } catch {
      // Input disposal must not replace the inference result.
    }
  }
}

type PreparedLocalImage = {
  imageWidth: number;
  imageHeight: number;
  input: PreparedModelInput;
};

function prepareDecodedImage(decoded: DecodedRgbImage): PreparedLocalImage {
  try {
    return {
      imageWidth: decoded.width,
      imageHeight: decoded.height,
      input: prepareModelInput(decoded)
    };
  } catch (error) {
    throw toLocalSegmentationError(
      error,
      "LOCAL_SEGMENT_POSTPROCESS_FAILED",
      "Local image preprocessing failed."
    );
  }
}

export async function runLocalSegmentation(
  session: InferenceSession,
  decoded: DecodedRgbImage,
  TensorClass: TensorConstructor
): Promise<LocalSegmentationRun> {
  validateModelContract(session);
  const preparedImage = prepareDecodedImage(decoded);
  const prepared = preparedImage.input;
  const letterbox = prepared.letterbox;

  const outputValues = await runPreparedInference(session, prepared, TensorClass);
  prepared.data = new Float32Array(0);

  let coreSegments: CoreSegment[];
  try {
    const tensors = validateModelTensors(
      session,
      outputValues as unknown as Readonly<Record<string, TensorLike>>
    );
    coreSegments = postprocessModelTensors(
      tensors,
      letterbox,
      preparedImage.imageWidth,
      preparedImage.imageHeight
    );
  } finally {
    for (const output of Object.values(outputValues)) {
      try {
        output.dispose();
      } catch {
        // Output disposal must not replace the operation's declared result.
      }
    }
  }
  const { segments, masks } = await materializeSegments(coreSegments);
  return {
    imageWidth: preparedImage.imageWidth,
    imageHeight: preparedImage.imageHeight,
    segments,
    masks
  };
}

export function createCutoutFilename(
  className: string,
  now = new Date()
): string {
  if (
    typeof className !== "string" ||
    !(now instanceof Date) ||
    !Number.isFinite(now.getTime())
  ) {
    throw new LocalSegmentationError(
      "LOCAL_INVALID_REQUEST",
      "A valid clothing class and timestamp are required."
    );
  }
  const timestamp = now
    .toISOString()
    .slice(0, 19)
    .replace("T", "_")
    .replaceAll(":", "-");
  const slug = className
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return `fitryon-cutout_${slug || "clothing"}_${timestamp}.png`;
}

export async function createOriginalImage(
  blob: Blob,
  width: number,
  height: number
): Promise<LocalCutout> {
  requirePositiveDimensions(width, height);
  if (blob.size > MAX_IMAGE_BYTES) {
    throw new LocalSegmentationError(
      "LOCAL_SEGMENT_SOURCE_TOO_LARGE",
      "The original image exceeds the local size limit."
    );
  }
  const extensions: Record<string, string> = {
    "image/jpeg": "jpg",
    "image/svg+xml": "svg",
    "image/x-icon": "ico",
    "image/vnd.microsoft.icon": "ico",
    "image/x-ms-bmp": "bmp",
    "image/tiff": "tif"
  };
  const extension = extensions[blob.type] ?? blob.type.slice("image/".length);
  if (!blob.type.startsWith("image/") || !/^[a-z0-9.-]+$/.test(extension)) {
    throw new LocalSegmentationError(
      "LOCAL_INVALID_REQUEST",
      "The original image format is unsupported."
    );
  }
  const original: LocalCutout = {
    dataUrl: await blobToDataUrl(
      blob,
      "LOCAL_SEGMENT_POSTPROCESS_FAILED",
      "Original image export failed."
    ),
    width,
    height,
    filename: `fitryon-original_${new Date().toISOString().slice(0, 19).replace("T", "_").replaceAll(":", "-")}.${extension}`
  };
  assertRuntimeResultSize({ ok: true, original });
  return original;
}

function validateCutoutSelection(
  decoded: DecodedRgbImage,
  expectedWidth: number,
  expectedHeight: number,
  segment: LocalClothingSegment,
  mask: Uint8Array | null
): { width: number; height: number } {
  if (
    decoded.width !== expectedWidth ||
    decoded.height !== expectedHeight ||
    !Number.isSafeInteger(expectedWidth) ||
    !Number.isSafeInteger(expectedHeight) ||
    expectedWidth <= 0 ||
    expectedHeight <= 0
  ) {
    throw new LocalSegmentationError(
      "LOCAL_SEGMENT_DECODE_FAILED",
      "The retained source image dimensions changed."
    );
  }
  if (
    typeof segment.id !== "string" ||
    segment.id.trim().length === 0 ||
    !Array.isArray(segment.bbox) ||
    segment.bbox.length !== 4 ||
    !segment.bbox.every(Number.isSafeInteger)
  ) {
    throw new LocalSegmentationError(
      "LOCAL_INVALID_REQUEST",
      "The selected local segment is invalid."
    );
  }
  const [x1, y1, x2, y2] = segment.bbox;
  if (
    x1 < 0 ||
    y1 < 0 ||
    x2 > decoded.width ||
    y2 > decoded.height ||
    x2 <= x1 ||
    y2 <= y1
  ) {
    throw new LocalSegmentationError(
      "LOCAL_INVALID_REQUEST",
      "The selected local segment is invalid."
    );
  }
  const width = x2 - x1;
  const height = y2 - y1;
  if (segment.detectionSource !== "yolo") {
    throw new LocalSegmentationError(
      "LOCAL_INVALID_REQUEST",
      "No garment was detected. Download the original image instead."
    );
  }
  if (!(mask instanceof Uint8Array) || mask.length !== width * height) {
    throw new LocalSegmentationError(
      "LOCAL_INVALID_REQUEST",
      "The selected local segment mask is invalid."
    );
  }
  return { width, height };
}

export async function createLocalCutout(
  decoded: DecodedRgbImage,
  expectedWidth: number,
  expectedHeight: number,
  segment: LocalClothingSegment,
  mask: Uint8Array | null,
  now?: Date
): Promise<LocalCutout> {
  if (!segment || typeof segment !== "object") {
    throw new LocalSegmentationError(
      "LOCAL_INVALID_REQUEST",
      "A local clothing segment is required."
    );
  }
  const { width, height } = validateCutoutSelection(
    decoded,
    expectedWidth,
    expectedHeight,
    segment,
    mask
  );

  try {
    const cutoutPixels = createCutoutRgba(
      decoded,
      segment.bbox,
      mask
    );
    const dataUrl = await encodeRgbaToPngDataUrl(
      cutoutPixels.width,
      cutoutPixels.height,
      cutoutPixels.rgba,
      "LOCAL_CUTOUT_TOO_LARGE",
      "The local cutout PNG exceeds the local size limit.",
      "LOCAL_SEGMENT_POSTPROCESS_FAILED",
      "Local cutout PNG encoding failed."
    );
    const cutout: LocalCutout = {
      dataUrl,
      width,
      height,
      filename: now
        ? createCutoutFilename(segment.className, now)
        : createCutoutFilename(segment.className)
    };
    assertRuntimeResultSize({ ok: true, cutout });
    return cutout;
  } catch (error) {
    throw toLocalSegmentationError(
      error,
      "LOCAL_SEGMENT_POSTPROCESS_FAILED",
      "Local cutout PNG encoding failed."
    );
  }
}

export async function createCombinedLocalCutout(
  decoded: DecodedRgbImage,
  expectedWidth: number,
  expectedHeight: number,
  selections: ReadonlyArray<{ segment: LocalClothingSegment; mask: Uint8Array }>,
  now?: Date
): Promise<LocalCutout> {
  if (selections.length === 0) {
    throw new LocalSegmentationError(
      "LOCAL_INVALID_REQUEST",
      "At least one local clothing segment is required."
    );
  }
  if (selections.length === 1) {
    return createLocalCutout(
      decoded,
      expectedWidth,
      expectedHeight,
      selections[0].segment,
      selections[0].mask,
      now
    );
  }

  let minX1 = expectedWidth;
  let minY1 = expectedHeight;
  let maxX2 = 0;
  let maxY2 = 0;

  for (const { segment, mask } of selections) {
    validateCutoutSelection(decoded, expectedWidth, expectedHeight, segment, mask);
    const [x1, y1, x2, y2] = segment.bbox;
    if (x1 < minX1) minX1 = x1;
    if (y1 < minY1) minY1 = y1;
    if (x2 > maxX2) maxX2 = x2;
    if (y2 > maxY2) maxY2 = y2;
  }

  const unionWidth = maxX2 - minX1;
  const unionHeight = maxY2 - minY1;
  const unionMask = new Uint8Array(unionWidth * unionHeight);

  for (const { segment, mask } of selections) {
    const [x1, y1, x2, y2] = segment.bbox;
    const segW = x2 - x1;
    const segH = y2 - y1;
    const offsetX = x1 - minX1;
    const offsetY = y1 - minY1;
    for (let y = 0; y < segH; y += 1) {
      const srcRow = y * segW;
      const dstRow = (y + offsetY) * unionWidth + offsetX;
      for (let x = 0; x < segW; x += 1) {
        if (mask[srcRow + x] > 0) {
          unionMask[dstRow + x] = 255;
        }
      }
    }
  }

  try {
    const cutoutPixels = createCutoutRgba(
      decoded,
      [minX1, minY1, maxX2, maxY2],
      unionMask
    );
    const dataUrl = await encodeRgbaToPngDataUrl(
      cutoutPixels.width,
      cutoutPixels.height,
      cutoutPixels.rgba,
      "LOCAL_CUTOUT_TOO_LARGE",
      "The combined local cutout PNG exceeds the local size limit.",
      "LOCAL_SEGMENT_POSTPROCESS_FAILED",
      "Combined local cutout PNG encoding failed."
    );
    const cutout: LocalCutout = {
      dataUrl,
      width: unionWidth,
      height: unionHeight,
      filename: now
        ? createCutoutFilename("outfit", now)
        : createCutoutFilename("outfit")
    };
    assertRuntimeResultSize({ ok: true, cutout });
    return cutout;
  } catch (error) {
    throw toLocalSegmentationError(
      error,
      "LOCAL_SEGMENT_POSTPROCESS_FAILED",
      "Combined local cutout PNG encoding failed."
    );
  }
}

function utf8ByteLength(value: string): number {
  let length = 0;
  for (let index = 0; index < value.length; index += 1) {
    const codeUnit = value.charCodeAt(index);
    if (codeUnit <= 0x7f) {
      length += 1;
    } else if (codeUnit <= 0x7ff) {
      length += 2;
    } else if (
      codeUnit >= 0xd800 &&
      codeUnit <= 0xdbff &&
      index + 1 < value.length &&
      value.charCodeAt(index + 1) >= 0xdc00 &&
      value.charCodeAt(index + 1) <= 0xdfff
    ) {
      length += 4;
      index += 1;
    } else {
      length += 3;
    }
    if (length > MAX_RUNTIME_RESULT_BYTES) return length;
  }
  return length;
}

export function assertRuntimeResultSize(value: unknown): void {
  try {
    const serialized = JSON.stringify(value);
    if (
      serialized === undefined ||
      utf8ByteLength(serialized) > MAX_RUNTIME_RESULT_BYTES
    ) {
      throw new LocalSegmentationError(
        "LOCAL_SEGMENT_RESULT_TOO_LARGE",
        "The local runtime result exceeds the local size limit."
      );
    }
  } catch (error) {
    throw toLocalSegmentationError(
      error,
      "LOCAL_SEGMENT_RESULT_TOO_LARGE",
      "The local runtime result could not be serialized."
    );
  }
}

export function createLocalSegmentation(
  segmentationId: string,
  run: LocalSegmentationRun
): LocalSegmentation {
  if (typeof segmentationId !== "string" || segmentationId.trim().length === 0) {
    throw new LocalSegmentationError(
      "LOCAL_INVALID_REQUEST",
      "A local segmentation ID is required."
    );
  }
  const segmentation: LocalSegmentation = {
    segmentationId,
    imageWidth: run.imageWidth,
    imageHeight: run.imageHeight,
    segments: run.segments
  };
  assertRuntimeResultSize({ ok: true, segmentation });
  return segmentation;
}
