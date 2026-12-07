import {
  CONFIDENCE_THRESHOLD,
  MAX_LOCAL_SEGMENTS,
  MODEL_INPUT_SIZE
} from "./constants";
import type {
  BoundingBox,
  LocalDetectionSource,
  LocalErrorCode
} from "./local-types";

export const UNIFIED_CLASS_NAMES = [
  "dress",
  "top",
  "outerwear",
  "skirt",
  "trousers",
  "shorts"
] as const;

export const LOCAL_CLASS_NAMES = [
  "long sleeve dress",
  "long sleeve outwear",
  "long sleeve top",
  "short sleeve dress",
  "short sleeve outwear",
  "short sleeve top",
  "shorts",
  "skirt",
  "sling",
  "sling dress",
  "trousers",
  "vest",
  "vest dress"
] as const;

const MASK_COEFFICIENT_COUNT = 32;
const DETECTION_ROWS = 300;
const DETECTION_COLUMNS = 38;
const UNIFIED_ANCHOR_CHANNELS = 4 + UNIFIED_CLASS_NAMES.length + MASK_COEFFICIENT_COUNT;
const LEGACY_ANCHOR_CHANNELS = 4 + LOCAL_CLASS_NAMES.length + MASK_COEFFICIENT_COUNT;
const ANCHOR_COUNT = 12_096;
const NMS_IOU_THRESHOLD = 0.45;
const PROTOTYPE_WIDTH = 192;
const PROTOTYPE_HEIGHT = 192;
const MORPHOLOGY_HALO = 4;
const FLOAT32_CONFIDENCE_THRESHOLD = Math.fround(CONFIDENCE_THRESHOLD);

export class LocalSegmentationError extends Error {
  readonly code: LocalErrorCode;

  constructor(code: LocalErrorCode, message: string, cause?: unknown) {
    super(message, cause === undefined ? undefined : { cause });
    this.name = "LocalSegmentationError";
    this.code = code;
  }
}

export function isLocalSegmentationError(
  error: unknown
): error is LocalSegmentationError {
  return error instanceof LocalSegmentationError;
}

export function toLocalSegmentationError(
  error: unknown,
  fallbackCode: LocalErrorCode,
  fallbackMessage: string
): LocalSegmentationError {
  return isLocalSegmentationError(error)
    ? error
    : new LocalSegmentationError(fallbackCode, fallbackMessage, error);
}

export type DecodedRgbImage = {
  width: number;
  height: number;
  rgb: Uint8Array;
};

export type LetterboxInfo = {
  gain: number;
  left: number;
  top: number;
  right: number;
  bottom: number;
  resizedWidth: number;
  resizedHeight: number;
  inputWidth: number;
  inputHeight: number;
};

export type PreparedModelInput = {
  data: Float32Array;
  dimensions: [1, 3, number, number];
  letterbox: LetterboxInfo;
};

export type TensorLike = {
  readonly type: string;
  readonly dims: readonly number[];
  readonly data: unknown;
};

export type ModelContractLike = {
  readonly inputNames: readonly string[];
  readonly outputNames: readonly string[];
};

export type ValidatedModelTensors = {
  detections: Float32Array;
  prototypes: Float32Array;
};

export type ParsedDetection = {
  bbox: BoundingBox;
  confidence: number;
  classId: number;
  className: string;
  coefficients: Float32Array;
};

export type CroppedBinaryMask = {
  width: number;
  height: number;
  data: Uint8Array;
};
export type RgbaImage = {
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
};

export type CoreSegment = {
  id: string;
  className: string;
  confidence: number | null;
  bbox: BoundingBox;
  detectionSource: LocalDetectionSource;
  mask: CroppedBinaryMask | null;
};

function invalidRequest(message: string): never {
  throw new LocalSegmentationError("LOCAL_INVALID_REQUEST", message);
}

function postprocessFailed(message: string, cause?: unknown): never {
  throw new LocalSegmentationError(
    "LOCAL_SEGMENT_POSTPROCESS_FAILED",
    message,
    cause
  );
}

function checkedImageLength(width: number, height: number): number {
  if (
    !Number.isSafeInteger(width) ||
    !Number.isSafeInteger(height) ||
    width <= 0 ||
    height <= 0
  ) {
    invalidRequest("Image dimensions must be positive safe integers.");
  }
  const pixels = width * height;
  if (!Number.isSafeInteger(pixels) || pixels > Math.floor(Number.MAX_SAFE_INTEGER / 3)) {
    invalidRequest("Image dimensions are too large.");
  }
  return pixels * 3;
}

function validateRgbImage(image: DecodedRgbImage): void {
  const expectedLength = checkedImageLength(image.width, image.height);
  if (!(image.rgb instanceof Uint8Array) || image.rgb.length !== expectedLength) {
    invalidRequest("RGB image data does not match its dimensions.");
  }
}

export function pythonRound(value: number): number {
  if (!Number.isFinite(value)) {
    invalidRequest("Cannot round a non-finite value.");
  }
  const lower = Math.floor(value);
  const fraction = value - lower;
  if (fraction < 0.5) return lower;
  if (fraction > 0.5) return lower + 1;
  return lower % 2 === 0 ? lower : lower + 1;
}

export function calculateLetterbox(
  sourceWidth: number,
  sourceHeight: number,
  inputSize = MODEL_INPUT_SIZE
): LetterboxInfo {
  checkedImageLength(sourceWidth, sourceHeight);
  if (!Number.isSafeInteger(inputSize) || inputSize <= 0) {
    invalidRequest("Model input size must be a positive safe integer.");
  }

  const gain = Math.min(inputSize / sourceHeight, inputSize / sourceWidth);
  const resizedWidth = pythonRound(sourceWidth * gain);
  const resizedHeight = pythonRound(sourceHeight * gain);
  const padWidth = inputSize - resizedWidth;
  const padHeight = inputSize - resizedHeight;
  const left = pythonRound(padWidth / 2 - 0.1);
  const right = pythonRound(padWidth / 2 + 0.1);
  const top = pythonRound(padHeight / 2 - 0.1);
  const bottom = pythonRound(padHeight / 2 + 0.1);

  if (
    resizedWidth <= 0 ||
    resizedHeight <= 0 ||
    left < 0 ||
    right < 0 ||
    top < 0 ||
    bottom < 0 ||
    resizedWidth + left + right !== inputSize ||
    resizedHeight + top + bottom !== inputSize
  ) {
    postprocessFailed("Letterbox geometry is invalid.");
  }

  return {
    gain,
    left,
    top,
    right,
    bottom,
    resizedWidth,
    resizedHeight,
    inputWidth: inputSize,
    inputHeight: inputSize
  };
}

export function letterboxRgb(
  image: DecodedRgbImage,
  inputSize = MODEL_INPUT_SIZE
): { rgb: Uint8Array; letterbox: LetterboxInfo } {
  validateRgbImage(image);
  const letterbox = calculateLetterbox(image.width, image.height, inputSize);
  const output = new Uint8Array(inputSize * inputSize * 3);
  output.fill(114);
  const { width: srcW, height: srcH, rgb } = image;
  const { resizedWidth: dstW, resizedHeight: dstH, left, top } = letterbox;

  for (let y = 0; y < dstH; y += 1) {
    const outputY = y + top;
    const sourceY = ((y + 0.5) * srcH) / dstH - 0.5;
    const floorY = Math.floor(sourceY);
    const yWeight = sourceY - floorY;
    const y0 = Math.max(0, Math.min(floorY, srcH - 1));
    const y1 = Math.max(0, Math.min(floorY + 1, srcH - 1));
    const row0 = y0 * srcW * 3;
    const row1 = y1 * srcW * 3;
    for (let x = 0; x < dstW; x += 1) {
      const sourceX = ((x + 0.5) * srcW) / dstW - 0.5;
      const floorX = Math.floor(sourceX);
      const xWeight = sourceX - floorX;
      const x0 = Math.max(0, Math.min(floorX, srcW - 1)) * 3;
      const x1 = Math.max(0, Math.min(floorX + 1, srcW - 1)) * 3;
      const p00 = row0 + x0;
      const p01 = row0 + x1;
      const p10 = row1 + x0;
      const p11 = row1 + x1;
      const outputOffset = (outputY * inputSize + x + left) * 3;

      const rTop = rgb[p00] + (rgb[p01] - rgb[p00]) * xWeight;
      const rBot = rgb[p10] + (rgb[p11] - rgb[p10]) * xWeight;
      output[outputOffset] = Math.round(rTop + (rBot - rTop) * yWeight);

      const gTop = rgb[p00 + 1] + (rgb[p01 + 1] - rgb[p00 + 1]) * xWeight;
      const gBot = rgb[p10 + 1] + (rgb[p11 + 1] - rgb[p10 + 1]) * xWeight;
      output[outputOffset + 1] = Math.round(gTop + (gBot - gTop) * yWeight);

      const bTop = rgb[p00 + 2] + (rgb[p01 + 2] - rgb[p00 + 2]) * xWeight;
      const bBot = rgb[p10 + 2] + (rgb[p11 + 2] - rgb[p10 + 2]) * xWeight;
      output[outputOffset + 2] = Math.round(bTop + (bBot - bTop) * yWeight);
    }
  }

  return { rgb: output, letterbox };
}

export function rgbToNchw(
  rgb: Uint8Array,
  width: number,
  height: number
): Float32Array {
  const expectedLength = checkedImageLength(width, height);
  if (!(rgb instanceof Uint8Array) || rgb.length !== expectedLength) {
    invalidRequest("RGB image data does not match its dimensions.");
  }
  const pixels = width * height;
  const output = new Float32Array(pixels * 3);
  for (let pixel = 0; pixel < pixels; pixel += 1) {
    const source = pixel * 3;
    output[pixel] = rgb[source] / 255;
    output[pixels + pixel] = rgb[source + 1] / 255;
    output[pixels * 2 + pixel] = rgb[source + 2] / 255;
  }
  return output;
}

export function prepareModelInput(image: DecodedRgbImage): PreparedModelInput {
  validateRgbImage(image);
  const letterbox = calculateLetterbox(
    image.width,
    image.height,
    MODEL_INPUT_SIZE
  );
  const planeSize = MODEL_INPUT_SIZE * MODEL_INPUT_SIZE;
  const data = new Float32Array(planeSize * 3);
  data.fill(114 / 255);
  const { width: srcW, height: srcH, rgb } = image;
  const { resizedWidth: dstW, resizedHeight: dstH, left, top } = letterbox;
  const inv255 = 1 / 255;

  // Precompute horizontal bilinear offsets & weights once per image (dstW vs dstW * dstH).
  const x0Table = new Int32Array(dstW);
  const x1Table = new Int32Array(dstW);
  const xWeightTable = new Float64Array(dstW);
  const maxSrcX = srcW - 1;
  for (let x = 0; x < dstW; x += 1) {
    const sourceX = ((x + 0.5) * srcW) / dstW - 0.5;
    const floorX = Math.floor(sourceX);
    xWeightTable[x] = sourceX - floorX;
    const clamped0 = floorX < 0 ? 0 : floorX > maxSrcX ? maxSrcX : floorX;
    const nextX = floorX + 1;
    const clamped1 = nextX < 0 ? 0 : nextX > maxSrcX ? maxSrcX : nextX;
    x0Table[x] = clamped0 * 3;
    x1Table[x] = clamped1 * 3;
  }

  const maxSrcY = srcH - 1;
  const plane2 = planeSize * 2;
  for (let y = 0; y < dstH; y += 1) {
    const outputY = y + top;
    const sourceY = ((y + 0.5) * srcH) / dstH - 0.5;
    const floorY = Math.floor(sourceY);
    const yWeight = sourceY - floorY;
    const y0 = floorY < 0 ? 0 : floorY > maxSrcY ? maxSrcY : floorY;
    const nextY = floorY + 1;
    const y1 = nextY < 0 ? 0 : nextY > maxSrcY ? maxSrcY : nextY;
    const row0 = y0 * srcW * 3;
    const row1 = y1 * srcW * 3;
    const outRow = outputY * MODEL_INPUT_SIZE + left;
    for (let x = 0; x < dstW; x += 1) {
      const x0 = x0Table[x];
      const x1 = x1Table[x];
      const xWeight = xWeightTable[x];
      const p00 = row0 + x0;
      const p01 = row0 + x1;
      const p10 = row1 + x0;
      const p11 = row1 + x1;
      const pixel = outRow + x;

      const r00 = rgb[p00];
      const r10 = rgb[p10];
      const rTop = r00 + (rgb[p01] - r00) * xWeight;
      const rBot = r10 + (rgb[p11] - r10) * xWeight;
      data[pixel] = Math.round(rTop + (rBot - rTop) * yWeight) * inv255;

      const g00 = rgb[p00 + 1];
      const g10 = rgb[p10 + 1];
      const gTop = g00 + (rgb[p01 + 1] - g00) * xWeight;
      const gBot = g10 + (rgb[p11 + 1] - g10) * xWeight;
      data[planeSize + pixel] = Math.round(gTop + (gBot - gTop) * yWeight) * inv255;

      const b00 = rgb[p00 + 2];
      const b10 = rgb[p10 + 2];
      const bTop = b00 + (rgb[p01 + 2] - b00) * xWeight;
      const bBot = b10 + (rgb[p11 + 2] - b10) * xWeight;
      data[plane2 + pixel] = Math.round(bTop + (bBot - bTop) * yWeight) * inv255;
    }
  }
  return {
    data,
    dimensions: [1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE],
    letterbox
  };
}

function sameNames(
  observed: readonly string[],
  expected: readonly string[]
): boolean {
  return (
    observed.length === expected.length &&
    expected.every((name) => observed.includes(name))
  );
}

function sameShape(observed: readonly number[], expected: readonly number[]): boolean {
  return (
    observed.length === expected.length &&
    observed.every((value, index) => value === expected[index])
  );
}

function describeTensor(tensor: TensorLike | undefined): string {
  if (!tensor) return "missing";
  return `${tensor.type}[${Array.from(tensor.dims).join(",")}]`;
}
export function validateModelContract(contract: ModelContractLike): void {
  if (
    contract.inputNames.length !== 1 ||
    contract.inputNames[0] !== "images" ||
    !sameNames(contract.outputNames, ["output0", "output1"])
  ) {
    throw new LocalSegmentationError(
      "UNSUPPORTED_MODEL_OUTPUT",
      `Unsupported model output: inputs=[${contract.inputNames.join(",")}], outputs=[${contract.outputNames.join(",")}].`
    );
  }
}


export function validateModelTensors(
  contract: ModelContractLike,
  outputs: Readonly<Record<string, TensorLike>>
): ValidatedModelTensors {
  const observedOutputNames = Object.keys(outputs);
  const output0 = outputs.output0;
  const output1 = outputs.output1;
  const validContract =
    contract.inputNames.length === 1 &&
    contract.inputNames[0] === "images" &&
    sameNames(contract.outputNames, ["output0", "output1"]) &&
    sameNames(observedOutputNames, ["output0", "output1"]);
  const isUnifiedAnchorLayout =
    output0 !== undefined && sameShape(output0.dims, [1, UNIFIED_ANCHOR_CHANNELS, ANCHOR_COUNT]);
  const isLegacyAnchorLayout =
    output0 !== undefined && sameShape(output0.dims, [1, LEGACY_ANCHOR_CHANNELS, ANCHOR_COUNT]);
  const isEnd2EndLayout =
    output0 !== undefined && sameShape(output0.dims, [1, DETECTION_ROWS, DETECTION_COLUMNS]);
  const validDescriptors =
    output0 !== undefined &&
    output1 !== undefined &&
    output0.type === "float32" &&
    output1.type === "float32" &&
    (isUnifiedAnchorLayout || isLegacyAnchorLayout || isEnd2EndLayout) &&
    sameShape(output1.dims, [
      1,
      MASK_COEFFICIENT_COUNT,
      PROTOTYPE_HEIGHT,
      PROTOTYPE_WIDTH
    ]);

  if (!validContract || !validDescriptors) {
    throw new LocalSegmentationError(
      "UNSUPPORTED_MODEL_OUTPUT",
      `Unsupported model output: inputs=[${contract.inputNames.join(",")}], outputs=[${contract.outputNames.join(",")}], returned=[${observedOutputNames.join(",")}], output0=${describeTensor(output0)}, output1=${describeTensor(output1)}.`
    );
  }

  const detectionData = output0.data;
  const prototypeData = output1.data;
  const expectedDetectionLength = isUnifiedAnchorLayout
    ? UNIFIED_ANCHOR_CHANNELS * ANCHOR_COUNT
    : isLegacyAnchorLayout
      ? LEGACY_ANCHOR_CHANNELS * ANCHOR_COUNT
      : DETECTION_ROWS * DETECTION_COLUMNS;
  if (
    !(detectionData instanceof Float32Array) ||
    detectionData.length !== expectedDetectionLength ||
    !(prototypeData instanceof Float32Array) ||
    prototypeData.length !==
      MASK_COEFFICIENT_COUNT * PROTOTYPE_HEIGHT * PROTOTYPE_WIDTH
  ) {
    throw new LocalSegmentationError(
      "UNSUPPORTED_MODEL_OUTPUT",
      `Unsupported model output: inputs=[${contract.inputNames.join(",")}], outputs=[${contract.outputNames.join(",")}], returned=[${observedOutputNames.join(",")}], output0=${describeTensor(output0)}, output1=${describeTensor(output1)}, tensor data does not match the declared float32 shapes.`
    );
  }

  return { detections: detectionData, prototypes: prototypeData };
}

function clamp(value: number, minimum: number, maximum: number): number {
  return Math.max(minimum, Math.min(value, maximum));
}

function scaleInputBox(
  data: Float32Array,
  offset: number,
  letterbox: LetterboxInfo,
  sourceWidth: number,
  sourceHeight: number
): BoundingBox {
  const x1 = clamp(
    pythonRound((data[offset] - letterbox.left) / letterbox.gain),
    0,
    sourceWidth
  );
  const y1 = clamp(
    pythonRound((data[offset + 1] - letterbox.top) / letterbox.gain),
    0,
    sourceHeight
  );
  const x2 = clamp(
    pythonRound((data[offset + 2] - letterbox.left) / letterbox.gain),
    0,
    sourceWidth
  );
  const y2 = clamp(
    pythonRound((data[offset + 3] - letterbox.top) / letterbox.gain),
    0,
    sourceHeight
  );
  return [x1, y1, x2, y2];
}

function boxIou(a: readonly [number, number, number, number], b: readonly [number, number, number, number]): number {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const interWidth = Math.max(0, x2 - x1);
  const interHeight = Math.max(0, y2 - y1);
  const inter = interWidth * interHeight;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

function scaleRawBox(
  x1In: number,
  y1In: number,
  x2In: number,
  y2In: number,
  letterbox: LetterboxInfo,
  sourceWidth: number,
  sourceHeight: number
): BoundingBox {
  const x1 = clamp(
    pythonRound((x1In - letterbox.left) / letterbox.gain),
    0,
    sourceWidth
  );
  const y1 = clamp(
    pythonRound((y1In - letterbox.top) / letterbox.gain),
    0,
    sourceHeight
  );
  const x2 = clamp(
    pythonRound((x2In - letterbox.left) / letterbox.gain),
    0,
    sourceWidth
  );
  const y2 = clamp(
    pythonRound((y2In - letterbox.top) / letterbox.gain),
    0,
    sourceHeight
  );
  return [x1, y1, x2, y2];
}

function parseAnchorDetections(
  detectionData: Float32Array,
  classNames: readonly string[],
  letterbox: LetterboxInfo,
  sourceWidth: number,
  sourceHeight: number
): ParsedDetection[] {
  const classCount = classNames.length;
  const candidates: Array<{
    anchor: number;
    classId: number;
    confidence: number;
    box: [number, number, number, number];
  }> = [];

  for (let anchor = 0; anchor < ANCHOR_COUNT; anchor += 1) {
    let bestClassId = 0;
    let bestScore = -1;
    for (let classIndex = 0; classIndex < classCount; classIndex += 1) {
      const score = detectionData[(4 + classIndex) * ANCHOR_COUNT + anchor];
      if (!Number.isFinite(score)) {
        postprocessFailed(
          `Anchor ${anchor} contains a non-finite score at class ${classIndex}.`
        );
      }
      if (score > bestScore) {
        bestScore = score;
        bestClassId = classIndex;
      }
    }
    if (bestScore <= FLOAT32_CONFIDENCE_THRESHOLD) continue;

    const cx = detectionData[anchor];
    const cy = detectionData[ANCHOR_COUNT + anchor];
    const bw = detectionData[ANCHOR_COUNT * 2 + anchor];
    const bh = detectionData[ANCHOR_COUNT * 3 + anchor];
    if (
      !Number.isFinite(cx) ||
      !Number.isFinite(cy) ||
      !Number.isFinite(bw) ||
      !Number.isFinite(bh)
    ) {
      postprocessFailed(`Anchor ${anchor} contains a non-finite box coordinate.`);
    }
    candidates.push({
      anchor,
      classId: bestClassId,
      confidence: bestScore,
      box: [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
    });
  }

  candidates.sort(
    (left, right) =>
      right.confidence - left.confidence || left.anchor - right.anchor
  );

  // Class-agnostic NMS prevents duplicate multi-class boxes on the same garment.
  const kept: typeof candidates = [];
  for (const candidate of candidates) {
    if (kept.length >= MAX_LOCAL_SEGMENTS) break;
    if (kept.some((existing) => boxIou(existing.box, candidate.box) > NMS_IOU_THRESHOLD)) {
      continue;
    }
    kept.push(candidate);
  }

  const detections: ParsedDetection[] = [];
  const coeffChannelStart = 4 + classCount;
  for (const candidate of kept) {
    const bbox = scaleRawBox(
      candidate.box[0],
      candidate.box[1],
      candidate.box[2],
      candidate.box[3],
      letterbox,
      sourceWidth,
      sourceHeight
    );
    if (bbox[2] <= bbox[0] || bbox[3] <= bbox[1]) continue;

    const coefficients = new Float32Array(MASK_COEFFICIENT_COUNT);
    for (let coeff = 0; coeff < MASK_COEFFICIENT_COUNT; coeff += 1) {
      const value =
        detectionData[(coeffChannelStart + coeff) * ANCHOR_COUNT + candidate.anchor];
      if (!Number.isFinite(value)) {
        postprocessFailed(
          `Anchor ${candidate.anchor} contains a non-finite mask coefficient at ${coeff}.`
        );
      }
      coefficients[coeff] = value;
    }
    detections.push({
      bbox,
      confidence: candidate.confidence,
      classId: candidate.classId,
      className:
        candidate.classId >= 0 && candidate.classId < classNames.length
          ? classNames[candidate.classId]
          : `unknown_class_${candidate.classId}`,
      coefficients
    });
  }
  return detections;
}

export function parseDetections(
  detectionData: Float32Array,
  letterbox: LetterboxInfo,
  sourceWidth: number,
  sourceHeight: number
): ParsedDetection[] {
  checkedImageLength(sourceWidth, sourceHeight);
  if (!(detectionData instanceof Float32Array)) {
    postprocessFailed("Detection tensor data has an unexpected length.");
  }
  if (detectionData.length === UNIFIED_ANCHOR_CHANNELS * ANCHOR_COUNT) {
    return parseAnchorDetections(
      detectionData,
      UNIFIED_CLASS_NAMES,
      letterbox,
      sourceWidth,
      sourceHeight
    );
  }
  if (detectionData.length === LEGACY_ANCHOR_CHANNELS * ANCHOR_COUNT) {
    return parseAnchorDetections(
      detectionData,
      LOCAL_CLASS_NAMES,
      letterbox,
      sourceWidth,
      sourceHeight
    );
  }
  if (detectionData.length !== DETECTION_ROWS * DETECTION_COLUMNS) {
    postprocessFailed("Detection tensor data has an unexpected length.");
  }

  const candidates: Array<{ row: number; confidence: number }> = [];
  for (let row = 0; row < DETECTION_ROWS; row += 1) {
    const offset = row * DETECTION_COLUMNS;
    for (let column = 0; column < DETECTION_COLUMNS; column += 1) {
      if (!Number.isFinite(detectionData[offset + column])) {
        postprocessFailed(
          `Detection row ${row} contains a non-finite value at column ${column}.`
        );
      }
    }
    const confidence = detectionData[offset + 4];
    if (confidence > FLOAT32_CONFIDENCE_THRESHOLD) {
      candidates.push({ row, confidence });
    }
  }

  candidates.sort(
    (left, right) =>
      right.confidence - left.confidence || left.row - right.row
  );
  if (candidates.length > MAX_LOCAL_SEGMENTS) {
    candidates.length = MAX_LOCAL_SEGMENTS;
  }

  const detections: ParsedDetection[] = [];
  for (const candidate of candidates) {
    const offset = candidate.row * DETECTION_COLUMNS;
    const bbox = scaleInputBox(
      detectionData,
      offset,
      letterbox,
      sourceWidth,
      sourceHeight
    );
    if (bbox[2] <= bbox[0] || bbox[3] <= bbox[1]) continue;

    const classId = pythonRound(detectionData[offset + 5]);
    const coefficients = new Float32Array(MASK_COEFFICIENT_COUNT);
    coefficients.set(
      detectionData.subarray(
        offset + 6,
        offset + 6 + MASK_COEFFICIENT_COUNT
      )
    );
    detections.push({
      bbox,
      confidence: candidate.confidence,
      classId,
      className:
        classId >= 0 && classId < LOCAL_CLASS_NAMES.length
          ? LOCAL_CLASS_NAMES[classId]
          : `unknown_class_${classId}`,
      coefficients
    });
  }
  return detections;
}

export class MorphologyWorkspace {
  private first = new Uint8Array(0);
  private second = new Uint8Array(0);
  private temp = new Uint8Array(0);

  get(length: number): [Uint8Array, Uint8Array, Uint8Array] {
    if (!Number.isSafeInteger(length) || length <= 0) {
      invalidRequest("Morphology buffer length must be a positive safe integer.");
    }
    if (this.first.length < length) {
      this.first = new Uint8Array(length);
      this.second = new Uint8Array(length);
      this.temp = new Uint8Array(length);
    }
    return [
      this.first.subarray(0, length),
      this.second.subarray(0, length),
      this.temp.subarray(0, length)
    ];
  }
}

/**
 * Exact separable 3x3 box erosion/dilation (1x3 horizontal pass then 3x1 vertical pass).
 * Bit-identical to the 2D 3x3 window over all [0..255] values and border rules, ~3.7x faster.
 */
function morphologyPass(
  source: Uint8Array,
  destination: Uint8Array,
  temp: Uint8Array,
  width: number,
  height: number,
  dilate: boolean
): void {
  if (width === 1 || height === 1) {
    if (!dilate) {
      destination.fill(0, 0, width * height);
      return;
    }
    for (let y = 0; y < height; y += 1) {
      const y0 = y > 0 ? y - 1 : 0;
      const y1 = y + 1 < height ? y + 1 : height - 1;
      for (let x = 0; x < width; x += 1) {
        const x0 = x > 0 ? x - 1 : 0;
        const x1 = x + 1 < width ? x + 1 : width - 1;
        let maxVal = 0;
        for (let sy = y0; sy <= y1; sy += 1) {
          const ro = sy * width;
          for (let sx = x0; sx <= x1; sx += 1) {
            const v = source[ro + sx];
            if (v > maxVal) maxVal = v;
          }
        }
        destination[y * width + x] = maxVal;
      }
    }
    return;
  }

  const lastCol = width - 1;
  const lastRow = height - 1;

  if (dilate) {
    // 1x3 horizontal max
    for (let y = 0; y < height; y += 1) {
      const ro = y * width;
      const a0 = source[ro];
      const a1 = source[ro + 1];
      temp[ro] = a0 > a1 ? a0 : a1;
      for (let x = 1; x < lastCol; x += 1) {
        const left = source[ro + x - 1];
        const mid = source[ro + x];
        const right = source[ro + x + 1];
        const m = left > mid ? left : mid;
        temp[ro + x] = m > right ? m : right;
      }
      const b0 = source[ro + lastCol - 1];
      const b1 = source[ro + lastCol];
      temp[ro + lastCol] = b0 > b1 ? b0 : b1;
    }
    // 3x1 vertical max
    for (let x = 0; x < width; x += 1) {
      const t0 = temp[x];
      const t1 = temp[width + x];
      destination[x] = t0 > t1 ? t0 : t1;
    }
    for (let y = 1; y < lastRow; y += 1) {
      const ro = y * width;
      const prev = ro - width;
      const next = ro + width;
      for (let x = 0; x < width; x += 1) {
        const up = temp[prev + x];
        const mid = temp[ro + x];
        const down = temp[next + x];
        const m = up > mid ? up : mid;
        destination[ro + x] = m > down ? m : down;
      }
    }
    const lastOffset = lastRow * width;
    const prevOffset = lastOffset - width;
    for (let x = 0; x < width; x += 1) {
      const u0 = temp[prevOffset + x];
      const u1 = temp[lastOffset + x];
      destination[lastOffset + x] = u0 > u1 ? u0 : u1;
    }
  } else {
    // 1x3 horizontal min (border columns explicitly zeroed for erode)
    for (let y = 0; y < height; y += 1) {
      const ro = y * width;
      temp[ro] = 0;
      for (let x = 1; x < lastCol; x += 1) {
        const left = source[ro + x - 1];
        const mid = source[ro + x];
        const right = source[ro + x + 1];
        const m = left < mid ? left : mid;
        temp[ro + x] = m < right ? m : right;
      }
      temp[ro + lastCol] = 0;
    }
    // 3x1 vertical min (border rows explicitly zeroed for erode)
    destination.fill(0, 0, width);
    for (let y = 1; y < lastRow; y += 1) {
      const ro = y * width;
      const prev = ro - width;
      const next = ro + width;
      destination[ro] = 0;
      for (let x = 1; x < lastCol; x += 1) {
        const up = temp[prev + x];
        const mid = temp[ro + x];
        const down = temp[next + x];
        const m = up < mid ? up : mid;
        destination[ro + x] = m < down ? m : down;
      }
      destination[ro + lastCol] = 0;
    }
    destination.fill(0, lastRow * width, height * width);
  }
}

export function cleanCroppedMask(
  mask: Uint8Array,
  width: number,
  height: number,
  workspace = new MorphologyWorkspace()
): CroppedBinaryMask {
  if (
    !Number.isSafeInteger(width) ||
    !Number.isSafeInteger(height) ||
    width <= 0 ||
    height <= 0 ||
    !(mask instanceof Uint8Array) ||
    mask.length !== width * height
  ) {
    invalidRequest("Cropped mask data does not match its dimensions.");
  }

  const haloWidth = width + MORPHOLOGY_HALO * 2;
  const haloHeight = height + MORPHOLOGY_HALO * 2;
  const haloLength = haloWidth * haloHeight;
  if (!Number.isSafeInteger(haloLength)) {
    invalidRequest("Cropped mask dimensions are too large.");
  }
  const [first, second, temp] = workspace.get(haloLength);
  first.fill(0);
  second.fill(0);
  for (let y = 0; y < height; y += 1) {
    first.set(
      mask.subarray(y * width, (y + 1) * width),
      (y + MORPHOLOGY_HALO) * haloWidth + MORPHOLOGY_HALO
    );
  }

  morphologyPass(first, second, temp, haloWidth, haloHeight, false);
  morphologyPass(second, first, temp, haloWidth, haloHeight, true);
  morphologyPass(first, second, temp, haloWidth, haloHeight, true);
  morphologyPass(second, first, temp, haloWidth, haloHeight, false);

  const cleaned = new Uint8Array(width * height);
  for (let y = 0; y < height; y += 1) {
    const start =
      (y + MORPHOLOGY_HALO) * haloWidth + MORPHOLOGY_HALO;
    cleaned.set(first.subarray(start, start + width), y * width);
  }
  return { width, height, data: cleaned };
}

function validatePrototypeValues(prototypes: Float32Array): void {
  for (let index = 0; index < prototypes.length; index += 1) {
    if (!Number.isFinite(prototypes[index])) {
      postprocessFailed(
        `Prototype tensor contains a non-finite value at index ${index}.`
      );
    }
  }
}

function combinePrototypeLogits(
  prototypes: Float32Array,
  coefficients: Float32Array,
  logits: Float32Array
): Float32Array {
  const planeSize = PROTOTYPE_WIDTH * PROTOTYPE_HEIGHT;
  if (logits.length !== planeSize) {
    postprocessFailed("Prototype logit workspace has an unexpected length.");
  }
  for (let pixel = 0; pixel < planeSize; pixel += 1) {
    let sum = 0;
    for (let channel = 0; channel < MASK_COEFFICIENT_COUNT; channel += 1) {
      sum += coefficients[channel] * prototypes[channel * planeSize + pixel];
    }
    logits[pixel] = sum;
  }
  return logits;
}

function unpaddedPrototypeBounds(
  sourceWidth: number,
  sourceHeight: number
): { left: number; top: number; right: number; bottom: number } {
  const protoGain = Math.min(
    PROTOTYPE_HEIGHT / sourceHeight,
    PROTOTYPE_WIDTH / sourceWidth
  );
  const padX = (PROTOTYPE_WIDTH - sourceWidth * protoGain) / 2;
  const padY = (PROTOTYPE_HEIGHT - sourceHeight * protoGain) / 2;
  const left = clamp(pythonRound(padX - 0.1), 0, PROTOTYPE_WIDTH - 1);
  const top = clamp(pythonRound(padY - 0.1), 0, PROTOTYPE_HEIGHT - 1);
  const right = clamp(
    PROTOTYPE_WIDTH - pythonRound(padX + 0.1),
    left + 1,
    PROTOTYPE_WIDTH
  );
  const bottom = clamp(
    PROTOTYPE_HEIGHT - pythonRound(padY + 0.1),
    top + 1,
    PROTOTYPE_HEIGHT
  );
  return { left, top, right, bottom };
}

export function buildCroppedMask(
  prototypes: Float32Array,
  detection: ParsedDetection,
  sourceWidth: number,
  sourceHeight: number,
  workspace = new MorphologyWorkspace(),
  logitWorkspace = new Float32Array(PROTOTYPE_WIDTH * PROTOTYPE_HEIGHT)
): CroppedBinaryMask | null {
  checkedImageLength(sourceWidth, sourceHeight);
  if (
    !(prototypes instanceof Float32Array) ||
    prototypes.length !==
      MASK_COEFFICIENT_COUNT * PROTOTYPE_HEIGHT * PROTOTYPE_WIDTH ||
    !(detection.coefficients instanceof Float32Array) ||
    detection.coefficients.length !== MASK_COEFFICIENT_COUNT
  ) {
    postprocessFailed("Mask tensor data has an unexpected length.");
  }
  const [x1, y1, x2, y2] = detection.bbox;
  const width = x2 - x1;
  const height = y2 - y1;
  if (width <= 0 || height <= 0) return null;

  const logits = combinePrototypeLogits(
    prototypes,
    detection.coefficients,
    logitWorkspace
  );
  const bounds = unpaddedPrototypeBounds(sourceWidth, sourceHeight);
  const unpaddedWidth = bounds.right - bounds.left;
  const unpaddedHeight = bounds.bottom - bounds.top;
  const maxProtoX = unpaddedWidth - 1;
  const maxProtoY = unpaddedHeight - 1;

  // Precompute horizontal bilinear coordinates once per mask instead of width * height times.
  const px0Table = new Int32Array(width);
  const px1Table = new Int32Array(width);
  const pxWeightTable = new Float64Array(width);
  for (let dx = 0; dx < width; dx += 1) {
    const prototypeX = ((x1 + dx + 0.5) * unpaddedWidth) / sourceWidth - 0.5;
    const floorX = Math.floor(prototypeX);
    pxWeightTable[dx] = prototypeX - floorX;
    const c0 = floorX < 0 ? 0 : floorX > maxProtoX ? maxProtoX : floorX;
    const nextX = floorX + 1;
    const c1 = nextX < 0 ? 0 : nextX > maxProtoX ? maxProtoX : nextX;
    px0Table[dx] = bounds.left + c0;
    px1Table[dx] = bounds.left + c1;
  }

  const mask = new Uint8Array(width * height);
  for (let y = y1; y < y2; y += 1) {
    const prototypeY = ((y + 0.5) * unpaddedHeight) / sourceHeight - 0.5;
    const floorY = Math.floor(prototypeY);
    const yWeight = prototypeY - floorY;
    const cy0 = floorY < 0 ? 0 : floorY > maxProtoY ? maxProtoY : floorY;
    const nextY = floorY + 1;
    const cy1 = nextY < 0 ? 0 : nextY > maxProtoY ? maxProtoY : nextY;
    const row0 = (bounds.top + cy0) * PROTOTYPE_WIDTH;
    const row1 = (bounds.top + cy1) * PROTOTYPE_WIDTH;
    const maskRow = (y - y1) * width;
    for (let dx = 0; dx < width; dx += 1) {
      const px0 = px0Table[dx];
      const px1 = px1Table[dx];
      const xWeight = pxWeightTable[dx];
      const v00 = logits[row0 + px0];
      const v10 = logits[row1 + px0];
      const topValue = v00 + (logits[row0 + px1] - v00) * xWeight;
      const bottomValue = v10 + (logits[row1 + px1] - v10) * xWeight;
      if (topValue + (bottomValue - topValue) * yWeight > 0) {
        mask[maskRow + dx] = 255;
      }
    }
  }

  const cleaned = cleanCroppedMask(mask, width, height, workspace);
  for (let index = 0; index < cleaned.data.length; index += 1) {
    if (cleaned.data[index] !== 0) return cleaned;
  }
  return null;
}

export function createCutoutRgba(
  image: DecodedRgbImage,
  bbox: BoundingBox,
  mask: Uint8Array | null
): RgbaImage {
  validateRgbImage(image);
  if (
    !Array.isArray(bbox) ||
    bbox.length !== 4 ||
    !bbox.every(Number.isSafeInteger)
  ) {
    invalidRequest("Cutout bounding box must contain four integers.");
  }
  const [x1, y1, x2, y2] = bbox;
  if (
    x1 < 0 ||
    y1 < 0 ||
    x2 > image.width ||
    y2 > image.height ||
    x2 <= x1 ||
    y2 <= y1
  ) {
    invalidRequest("Cutout bounding box is outside the source image.");
  }
  const width = x2 - x1;
  const height = y2 - y1;
  const pixels = width * height;
  if (!(mask instanceof Uint8Array) || mask.length !== pixels) {
    invalidRequest("Cutout mask data does not match its bounding box.");
  }

  const rgba = new Uint8ClampedArray(pixels * 4);
  for (let y = 0; y < height; y += 1) {
    const sourceRow = (y1 + y) * image.width;
    const destinationRow = y * width;
    for (let x = 0; x < width; x += 1) {
      const source = (sourceRow + x1 + x) * 3;
      const destinationPixel = destinationRow + x;
      const destination = destinationPixel * 4;
      rgba[destination] = image.rgb[source];
      rgba[destination + 1] = image.rgb[source + 1];
      rgba[destination + 2] = image.rgb[source + 2];
      rgba[destination + 3] = mask[destinationPixel];
    }
  }
  return { width, height, rgba };
}

export function createFallbackSegment(
  sourceWidth: number,
  sourceHeight: number
): CoreSegment {
  checkedImageLength(sourceWidth, sourceHeight);
  return {
    id: "seg_1",
    className: "full_image_fallback",
    confidence: null,
    bbox: [0, 0, sourceWidth, sourceHeight],
    detectionSource: "full_image_fallback",
    mask: null
  };
}

export function postprocessModelTensors(
  tensors: ValidatedModelTensors,
  letterbox: LetterboxInfo,
  sourceWidth: number,
  sourceHeight: number
): CoreSegment[] {
  try {
    const detections = parseDetections(
      tensors.detections,
      letterbox,
      sourceWidth,
      sourceHeight
    );
    if (detections.length === 0) {
      return [createFallbackSegment(sourceWidth, sourceHeight)];
    }

    validatePrototypeValues(tensors.prototypes);
    const workspace = new MorphologyWorkspace();
    const logitWorkspace = new Float32Array(
      PROTOTYPE_WIDTH * PROTOTYPE_HEIGHT
    );
    const segments: CoreSegment[] = [];
    for (const detection of detections) {
      const mask = buildCroppedMask(
        tensors.prototypes,
        detection,
        sourceWidth,
        sourceHeight,
        workspace,
        logitWorkspace
      );
      if (!mask) continue;
      segments.push({
        id: `seg_${segments.length + 1}`,
        className: detection.className,
        confidence: detection.confidence,
        bbox: detection.bbox,
        detectionSource: "yolo",
        mask
      });
    }
    return segments.length > 0
      ? segments
      : [createFallbackSegment(sourceWidth, sourceHeight)];
  } catch (error) {
    throw toLocalSegmentationError(
      error,
      "LOCAL_SEGMENT_POSTPROCESS_FAILED",
      "Local segmentation postprocessing failed."
    );
  }
}
