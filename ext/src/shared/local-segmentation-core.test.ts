import { describe, expect, it } from "vitest";

import {
  LOCAL_CLASS_NAMES,
  LocalSegmentationError,
  buildCroppedMask,
  calculateLetterbox,
  cleanCroppedMask,
  createCutoutRgba,
  letterboxRgb,
  parseDetections,
  postprocessModelTensors,
  rgbToNchw,
  validateModelContract,
  validateModelTensors,
  type LetterboxInfo,
  type ParsedDetection,
  type TensorLike,
} from "./local-segmentation-core";
import type { BoundingBox, LocalErrorCode } from "./local-types";

const DETECTION_ROWS = 300;
const DETECTION_COLUMNS = 38;
const MASK_COEFFICIENT_COUNT = 32;
const PROTOTYPE_WIDTH = 192;
const PROTOTYPE_HEIGHT = 192;
const DETECTION_LENGTH = DETECTION_ROWS * DETECTION_COLUMNS;
const PROTOTYPE_PLANE_SIZE = PROTOTYPE_WIDTH * PROTOTYPE_HEIGHT;
const PROTOTYPE_LENGTH = MASK_COEFFICIENT_COUNT * PROTOTYPE_PLANE_SIZE;

const exactContract = {
  inputNames: ["images"],
  outputNames: ["output0", "output1"]
} as const;

function identityLetterbox(size: number): LetterboxInfo {
  return {
    gain: 1,
    left: 0,
    top: 0,
    right: 0,
    bottom: 0,
    resizedWidth: size,
    resizedHeight: size,
    inputWidth: size,
    inputHeight: size
  };
}

function writeDetection(
  data: Float32Array,
  row: number,
  bbox: BoundingBox,
  confidence: number,
  classId: number,
  coefficientAt: (channel: number) => number = () => 0
): void {
  const offset = row * DETECTION_COLUMNS;
  data[offset] = bbox[0];
  data[offset + 1] = bbox[1];
  data[offset + 2] = bbox[2];
  data[offset + 3] = bbox[3];
  data[offset + 4] = confidence;
  data[offset + 5] = classId;
  for (let channel = 0; channel < MASK_COEFFICIENT_COUNT; channel += 1) {
    data[offset + 6 + channel] = coefficientAt(channel);
  }
}

function exactOutputs(
  detections = new Float32Array(DETECTION_LENGTH),
  prototypes = new Float32Array(PROTOTYPE_LENGTH)
): Readonly<Record<string, TensorLike>> {
  return {
    output0: {
      type: "float32",
      dims: [1, DETECTION_ROWS, DETECTION_COLUMNS],
      data: detections
    },
    output1: {
      type: "float32",
      dims: [
        1,
        MASK_COEFFICIENT_COUNT,
        PROTOTYPE_HEIGHT,
        PROTOTYPE_WIDTH
      ],
      data: prototypes
    }
  };
}

function expectLocalError(
  action: () => unknown,
  code: LocalErrorCode
): LocalSegmentationError {
  let thrown: unknown;
  try {
    action();
  } catch (error) {
    thrown = error;
  }
  expect(thrown).toBeInstanceOf(LocalSegmentationError);
  expect(thrown).toMatchObject({ code });
  return thrown as LocalSegmentationError;
}

function solidRgb(
  width: number,
  height: number,
  color: readonly [number, number, number]
): Uint8Array {
  const rgb = new Uint8Array(width * height * 3);
  for (let pixel = 0; pixel < width * height; pixel += 1) {
    rgb.set(color, pixel * 3);
  }
  return rgb;
}

function rgbPixel(
  rgb: Uint8Array,
  width: number,
  x: number,
  y: number
): number[] {
  const offset = (y * width + x) * 3;
  return Array.from(rgb.subarray(offset, offset + 3));
}

function parsedDetection(
  bbox: BoundingBox,
  firstCoefficient = 1
): ParsedDetection {
  const coefficients = new Float32Array(MASK_COEFFICIENT_COUNT);
  coefficients[0] = firstCoefficient;
  return {
    bbox,
    confidence: Math.fround(0.9),
    classId: 0,
    className: LOCAL_CLASS_NAMES[0],
    coefficients
  };
}

function maskFromRows(rows: readonly string[]): Uint8Array {
  const width = rows[0]?.length ?? 0;
  const mask = new Uint8Array(width * rows.length);
  for (let y = 0; y < rows.length; y += 1) {
    expect(rows[y]).toHaveLength(width);
    for (let x = 0; x < width; x += 1) {
      mask[y * width + x] = rows[y][x] === "#" ? 255 : 0;
    }
  }
  return mask;
}

function referenceMorphologyPass(
  source: Uint8Array,
  width: number,
  height: number,
  dilate: boolean
): Uint8Array {
  const destination = new Uint8Array(source.length);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let selected = dilate ? 0 : 255;
      for (let sampleY = y - 1; sampleY <= y + 1; sampleY += 1) {
        for (let sampleX = x - 1; sampleX <= x + 1; sampleX += 1) {
          const value =
            sampleX < 0 ||
            sampleY < 0 ||
            sampleX >= width ||
            sampleY >= height
              ? 0
              : source[sampleY * width + sampleX];
          selected = dilate
            ? Math.max(selected, value)
            : Math.min(selected, value);
        }
      }
      destination[y * width + x] = selected;
    }
  }
  return destination;
}

function referenceFourPassMorphology(
  source: Uint8Array,
  width: number,
  height: number
): Uint8Array {
  let current = source;
  current = referenceMorphologyPass(current, width, height, false);
  current = referenceMorphologyPass(current, width, height, true);
  current = referenceMorphologyPass(current, width, height, true);
  return referenceMorphologyPass(current, width, height, false);
}

function cropMask(
  source: Uint8Array,
  sourceWidth: number,
  x: number,
  y: number,
  width: number,
  height: number
): Uint8Array {
  const cropped = new Uint8Array(width * height);
  for (let row = 0; row < height; row += 1) {
    const start = (y + row) * sourceWidth + x;
    cropped.set(source.subarray(start, start + width), row * width);
  }
  return cropped;
}

describe("model input geometry", () => {
  it("letterboxes portrait and landscape images on the correct sides", () => {
    const portrait = calculateLetterbox(3, 5, 8);
    expect(portrait).toEqual({
      gain: 1.6,
      left: 1,
      top: 0,
      right: 2,
      bottom: 0,
      resizedWidth: 5,
      resizedHeight: 8,
      inputWidth: 8,
      inputHeight: 8
    });

    const portraitPixels = letterboxRgb(
      { width: 3, height: 5, rgb: solidRgb(3, 5, [12, 34, 56]) },
      8
    ).rgb;
    expect(rgbPixel(portraitPixels, 8, 0, 3)).toEqual([114, 114, 114]);
    expect(rgbPixel(portraitPixels, 8, 1, 3)).toEqual([12, 34, 56]);
    expect(rgbPixel(portraitPixels, 8, 5, 3)).toEqual([12, 34, 56]);
    expect(rgbPixel(portraitPixels, 8, 6, 3)).toEqual([114, 114, 114]);
    expect(rgbPixel(portraitPixels, 8, 7, 3)).toEqual([114, 114, 114]);

    const landscape = calculateLetterbox(5, 3, 8);
    expect(landscape).toEqual({
      gain: 1.6,
      left: 0,
      top: 1,
      right: 0,
      bottom: 2,
      resizedWidth: 8,
      resizedHeight: 5,
      inputWidth: 8,
      inputHeight: 8
    });

    const landscapePixels = letterboxRgb(
      { width: 5, height: 3, rgb: solidRgb(5, 3, [78, 90, 123]) },
      8
    ).rgb;
    expect(rgbPixel(landscapePixels, 8, 4, 0)).toEqual([114, 114, 114]);
    expect(rgbPixel(landscapePixels, 8, 4, 1)).toEqual([78, 90, 123]);
    expect(rgbPixel(landscapePixels, 8, 4, 5)).toEqual([78, 90, 123]);
    expect(rgbPixel(landscapePixels, 8, 4, 6)).toEqual([114, 114, 114]);
    expect(rgbPixel(landscapePixels, 8, 4, 7)).toEqual([114, 114, 114]);
  });

  it("converts interleaved RGB bytes to normalized channel-first float32", () => {
    const rgb = new Uint8Array([
      255, 0, 10,
      128, 64, 32,
      0, 255, 64,
      1, 2, 3
    ]);

    expect(rgbToNchw(rgb, 2, 2)).toEqual(
      new Float32Array([
        1,
        128 / 255,
        0,
        1 / 255,
        0,
        64 / 255,
        1,
        2 / 255,
        10 / 255,
        32 / 255,
        64 / 255,
        3 / 255
      ])
    );
  });
});

describe("runtime tensor and detection contract", () => {
  it("accepts only the exact names, float32 shapes, and matching typed data", () => {
    const detections = new Float32Array(DETECTION_LENGTH);
    const prototypes = new Float32Array(PROTOTYPE_LENGTH);
    const outputs = exactOutputs(detections, prototypes);

    expect(validateModelContract(exactContract)).toBeUndefined();
    const validated = validateModelTensors(exactContract, outputs);
    expect(validated.detections).toBe(detections);
    expect(validated.prototypes).toBe(prototypes);

    expectLocalError(
      () =>
        validateModelContract({
          inputNames: ["images", "scale"],
          outputNames: ["output0", "output1"]
        }),
      "UNSUPPORTED_MODEL_OUTPUT"
    );
    expectLocalError(
      () =>
        validateModelContract({
          inputNames: ["images"],
          outputNames: ["output0", "output1", "debug"]
        }),
      "UNSUPPORTED_MODEL_OUTPUT"
    );
    expectLocalError(
      () =>
        validateModelTensors(
          { inputNames: ["pixels"], outputNames: ["output0", "output1"] },
          outputs
        ),
      "UNSUPPORTED_MODEL_OUTPUT"
    );
    expectLocalError(
      () =>
        validateModelTensors(
          { inputNames: ["images"], outputNames: ["output0"] },
          outputs
        ),
      "UNSUPPORTED_MODEL_OUTPUT"
    );
    expectLocalError(
      () =>
        validateModelTensors(exactContract, {
          output0: outputs.output0
        }),
      "UNSUPPORTED_MODEL_OUTPUT"
    );
    expectLocalError(
      () =>
        validateModelTensors(exactContract, {
          ...outputs,
          output2: { type: "float32", dims: [1], data: new Float32Array(1) }
        }),
      "UNSUPPORTED_MODEL_OUTPUT"
    );
    expectLocalError(
      () =>
        validateModelTensors(exactContract, {
          output0: {
            type: "float32",
            dims: [1, DETECTION_COLUMNS, DETECTION_ROWS],
            data: detections
          },
          output1: outputs.output1
        }),
      "UNSUPPORTED_MODEL_OUTPUT"
    );
    expectLocalError(
      () =>
        validateModelTensors(exactContract, {
          output0: outputs.output0,
          output1: {
            type: "float32",
            dims: [1, MASK_COEFFICIENT_COUNT, 191, PROTOTYPE_WIDTH],
            data: prototypes
          }
        }),
      "UNSUPPORTED_MODEL_OUTPUT"
    );
    expectLocalError(
      () =>
        validateModelTensors(exactContract, {
          output0: outputs.output0,
          output1: {
            type: "float64",
            dims: [
              1,
              MASK_COEFFICIENT_COUNT,
              PROTOTYPE_HEIGHT,
              PROTOTYPE_WIDTH
            ],
            data: prototypes
          }
        }),
      "UNSUPPORTED_MODEL_OUTPUT"
    );
    expectLocalError(
      () =>
        validateModelTensors(exactContract, {
          output0: {
            type: "float32",
            dims: [1, DETECTION_ROWS, DETECTION_COLUMNS],
            data: new Float32Array(DETECTION_LENGTH - 1)
          },
          output1: outputs.output1
        }),
      "UNSUPPORTED_MODEL_OUTPUT"
    );
    expectLocalError(
      () =>
        validateModelTensors(exactContract, {
          output0: outputs.output0,
          output1: {
            type: "float32",
            dims: [
              1,
              MASK_COEFFICIENT_COUNT,
              PROTOTYPE_HEIGHT,
              PROTOTYPE_WIDTH
            ],
            data: new Int8Array(PROTOTYPE_LENGTH)
          }
        }),
      "UNSUPPORTED_MODEL_OUTPUT"
    );

    const descriptorWhoseDataMustNotBeRead: TensorLike = {
      type: "float64",
      dims: [1, DETECTION_ROWS, DETECTION_COLUMNS],
      get data(): unknown {
        throw new Error("tensor data was read before its descriptor was rejected");
      }
    };
    expectLocalError(
      () =>
        validateModelTensors(exactContract, {
          output0: descriptorWhoseDataMustNotBeRead,
          output1: outputs.output1
        }),
      "UNSUPPORTED_MODEL_OUTPUT"
    );
  });

  it("parses the exact row layout and maps rounded known and unknown classes", () => {
    const detections = new Float32Array(DETECTION_LENGTH);
    writeDetection(
      detections,
      0,
      [1, 2, 11, 12],
      0.9,
      8.5,
      (channel) => channel + 0.25
    );
    writeDetection(
      detections,
      1,
      [3, 4, 13, 14],
      0.8,
      13.5,
      (channel) => -(channel + 0.5)
    );
    const prototypes = new Float32Array(PROTOTYPE_LENGTH);
    const validated = validateModelTensors(
      exactContract,
      exactOutputs(detections, prototypes)
    );
    const parsed = parseDetections(validated.detections, identityLetterbox(20), 20, 20);

    expect(parsed).toHaveLength(2);
    expect(parsed[0]).toMatchObject({
      bbox: [1, 2, 11, 12],
      confidence: Math.fround(0.9),
      classId: 8,
      className: "sling"
    });
    expect(parsed[0].coefficients).toEqual(
      new Float32Array(
        Array.from({ length: MASK_COEFFICIENT_COUNT }, (_, index) => index + 0.25)
      )
    );
    expect(parsed[1]).toMatchObject({
      bbox: [3, 4, 13, 14],
      confidence: Math.fround(0.8),
      classId: 14,
      className: "unknown_class_14"
    });
    expect(parsed[1].coefficients).toEqual(
      new Float32Array(
        Array.from(
          { length: MASK_COEFFICIENT_COUNT },
          (_, index) => -(index + 0.5)
        )
      )
    );
  });

  it("rejects a non-finite value even in a below-threshold row", () => {
    const detections = new Float32Array(DETECTION_LENGTH);
    detections[(DETECTION_ROWS - 1) * DETECTION_COLUMNS + 37] = Number.POSITIVE_INFINITY;

    expectLocalError(
      () => parseDetections(detections, identityLetterbox(20), 20, 20),
      "LOCAL_SEGMENT_POSTPROCESS_FAILED"
    );
  });
});

describe("detection filtering and boxes", () => {
  it("uses a strict float32 confidence threshold", () => {
    const detections = new Float32Array(DETECTION_LENGTH);
    writeDetection(detections, 0, [1, 1, 10, 10], 0.2, 0);
    writeDetection(detections, 1, [1, 1, 10, 10], 0.19999999, 1);
    writeDetection(detections, 2, [1, 1, 10, 10], 0.20000002, 2);

    const parsed = parseDetections(detections, identityLetterbox(20), 20, 20);
    expect(parsed.map((detection) => detection.classId)).toEqual([2]);
    expect(parsed[0].confidence).toBe(Math.fround(0.20000002));
  });

  it("sorts descending, preserves row order for ties, and keeps only five", () => {
    const detections = new Float32Array(DETECTION_LENGTH);
    const confidences = [0.61, 0.92, 0.71, 0.92, 0.8, 0.75];
    confidences.forEach((confidence, row) => {
      writeDetection(
        detections,
        row,
        [row + 1, 1, row + 8, 10],
        confidence,
        row
      );
    });

    const parsed = parseDetections(detections, identityLetterbox(20), 20, 20);
    expect(parsed.map((detection) => detection.classId)).toEqual([1, 3, 4, 5, 2]);
    expect(parsed.map((detection) => detection.confidence)).toEqual([
      Math.fround(0.92),
      Math.fround(0.92),
      Math.fround(0.8),
      Math.fround(0.75),
      Math.fround(0.71)
    ]);
  });

  it("unletterboxes, ties-to-even rounds, and clamps both box edges once", () => {
    const letterbox: LetterboxInfo = {
      gain: 2,
      left: 10,
      top: 20,
      right: 10,
      bottom: 20,
      resizedWidth: 40,
      resizedHeight: 20,
      inputWidth: 60,
      inputHeight: 60
    };
    const detections = new Float32Array(DETECTION_LENGTH);
    writeDetection(detections, 0, [-10, -10, 100, 100], 0.9, 0);
    writeDetection(detections, 1, [15, 27, 25, 33], 0.8, 1);

    const parsed = parseDetections(detections, letterbox, 20, 10);
    expect(parsed.map((detection) => detection.bbox)).toEqual([
      [0, 0, 20, 10],
      [2, 4, 8, 6]
    ]);
    expect(parsed.every((detection) => detection.bbox.every(Number.isSafeInteger))).toBe(
      true
    );
  });

  it("decodes [1, 49, 12096] one2many anchor outputs with class-agnostic NMS", () => {
    const anchors = 12_096;
    const channels = 49;
    const data = new Float32Array(channels * anchors);
    const writeAnchor = (
      anchor: number,
      [cx, cy, w, h]: [number, number, number, number],
      classId: number,
      conf: number
    ) => {
      data[anchor] = cx;
      data[anchors + anchor] = cy;
      data[anchors * 2 + anchor] = w;
      data[anchors * 3 + anchor] = h;
      data[(4 + classId) * anchors + anchor] = conf;
      data[17 * anchors + anchor] = 0.5;
    };

    // Two overlapping detections on the same garment (different classes) + one distinct garment.
    writeAnchor(10, [50, 50, 40, 60], 2, 0.72); // long sleeve top
    writeAnchor(11, [51, 50, 40, 60], 1, 0.41); // overlapping duplicate long sleeve outwear
    writeAnchor(20, [50, 140, 40, 60], 10, 0.91); // distinct trousers

    const validated = validateModelTensors(exactContract, {
      output0: { type: "float32", dims: [1, channels, anchors], data },
      output1: {
        type: "float32",
        dims: [1, MASK_COEFFICIENT_COUNT, PROTOTYPE_HEIGHT, PROTOTYPE_WIDTH],
        data: new Float32Array(PROTOTYPE_LENGTH)
      }
    });
    const parsed = parseDetections(
      validated.detections,
      identityLetterbox(200),
      200,
      200
    );

    expect(parsed).toHaveLength(2);
    expect(parsed[0]).toMatchObject({
      className: "trousers",
      confidence: Math.fround(0.91),
      bbox: [30, 110, 70, 170]
    });
    expect(parsed[1]).toMatchObject({
      className: "long sleeve top",
      confidence: Math.fround(0.72),
      bbox: [30, 20, 70, 80]
    });
  });

  it("decodes [1, 42, 12096] unified 6-class anchor outputs with NMS", () => {
    const anchors = 12_096;
    const channels = 42;
    const data = new Float32Array(channels * anchors);
    const writeAnchor = (
      anchor: number,
      [cx, cy, w, h]: [number, number, number, number],
      classId: number,
      conf: number
    ) => {
      data[anchor] = cx;
      data[anchors + anchor] = cy;
      data[anchors * 2 + anchor] = w;
      data[anchors * 3 + anchor] = h;
      data[(4 + classId) * anchors + anchor] = conf;
      data[10 * anchors + anchor] = 0.75;
    };

    writeAnchor(5, [100, 100, 80, 140], 0, 0.88); // dress
    writeAnchor(6, [100, 102, 78, 138], 2, 0.35); // overlapping outerwear duplicate
    writeAnchor(12, [40, 160, 30, 40], 4, 0.61); // distinct trousers

    const validated = validateModelTensors(exactContract, {
      output0: { type: "float32", dims: [1, channels, anchors], data },
      output1: {
        type: "float32",
        dims: [1, MASK_COEFFICIENT_COUNT, PROTOTYPE_HEIGHT, PROTOTYPE_WIDTH],
        data: new Float32Array(PROTOTYPE_LENGTH)
      }
    });
    const parsed = parseDetections(
      validated.detections,
      identityLetterbox(200),
      200,
      200
    );

    expect(parsed).toHaveLength(2);
    expect(parsed[0]).toMatchObject({
      className: "dress",
      confidence: Math.fround(0.88),
      bbox: [60, 30, 140, 170]
    });
    expect(parsed[1]).toMatchObject({
      className: "trousers",
      confidence: Math.fround(0.61),
      bbox: [25, 140, 55, 180]
    });
  });
});

describe("prototype masks and morphology", () => {
  it("uses the exact rounded unpadded prototype rectangle", () => {
    const prototypes = new Float32Array(PROTOTYPE_LENGTH);
    prototypes.fill(-1, 0, PROTOTYPE_PLANE_SIZE);
    for (let y = 49; y < 143; y += 1) {
      prototypes.fill(1, y * PROTOTYPE_WIDTH, (y + 1) * PROTOTYPE_WIDTH);
    }

    const mask = buildCroppedMask(
      prototypes,
      parsedDetection([0, 0, 192, 95]),
      192,
      95
    );
    expect(mask).not.toBeNull();
    if (!mask) throw new Error("expected a nonempty synthetic prototype mask");

    const expected = new Uint8Array(192 * 95);
    expected.fill(255, 192);
    expect(mask.width).toBe(192);
    expect(mask.height).toBe(95);
    expect(mask.data).toEqual(expected);
  });

  it("bilinearly samples prototype logits with half-pixel coordinates", () => {
    const prototypes = new Float32Array(PROTOTYPE_LENGTH);
    prototypes.fill(1, 0, PROTOTYPE_PLANE_SIZE);
    for (let y = 0; y < PROTOTYPE_HEIGHT; y += 1) {
      const row = y * PROTOTYPE_WIDTH;
      prototypes[row] = -3;
      prototypes[row + 1] = 1;
      prototypes[row + 2] = -1;
      prototypes[row + 3] = 3;
    }

    const mask = buildCroppedMask(
      prototypes,
      parsedDetection([0, 0, 96, 96]),
      96,
      96
    );
    expect(mask).not.toBeNull();
    if (!mask) throw new Error("expected a nonempty half-pixel mask");

    const expected = new Uint8Array(96 * 96);
    expected.fill(255);
    for (let y = 0; y < 96; y += 1) expected[y * 96] = 0;
    expect(mask.data).toEqual(expected);
  });

  it("matches four full-image zero-padded passes after cropping the halo", () => {
    const inputRows = [
      "#..........",
      "...........",
      "..#######..",
      "..#######..",
      "..#######..",
      "..###.####.",
      "..#######..",
      "..#######..",
      "..#######..",
      "...........",
      "..........."
    ] as const;
    const expectedRows = [
      "...........",
      "...........",
      "..#######..",
      "..#######..",
      "..#######..",
      "..#######..",
      "..#######..",
      "..#######..",
      "..#######..",
      "...........",
      "..........."
    ] as const;
    const croppedInput = maskFromRows(inputRows);
    const expected = maskFromRows(expectedRows);

    const fullWidth = 23;
    const fullHeight = 19;
    const cropX = 6;
    const cropY = 4;
    const cropWidth = 11;
    const cropHeight = 11;
    const fullInput = new Uint8Array(fullWidth * fullHeight);
    for (let row = 0; row < cropHeight; row += 1) {
      fullInput.set(
        croppedInput.subarray(row * cropWidth, (row + 1) * cropWidth),
        (cropY + row) * fullWidth + cropX
      );
    }

    const fullCleaned = referenceFourPassMorphology(
      fullInput,
      fullWidth,
      fullHeight
    );
    const fullReferenceCrop = cropMask(
      fullCleaned,
      fullWidth,
      cropX,
      cropY,
      cropWidth,
      cropHeight
    );
    const croppedCleaned = cleanCroppedMask(
      croppedInput,
      cropWidth,
      cropHeight
    );

    expect(fullReferenceCrop).toEqual(expected);
    expect(croppedCleaned).toEqual({
      width: cropWidth,
      height: cropHeight,
      data: fullReferenceCrop
    });
  });
});

describe("segment assembly", () => {
  it("removes empty masks and assigns compact IDs only to survivors", () => {
    const detections = new Float32Array(DETECTION_LENGTH);
    writeDetection(detections, 0, [0, 0, 10, 10], 0.95, 0);
    writeDetection(
      detections,
      1,
      [1, 1, 12, 12],
      0.9,
      1,
      (channel) => (channel === 0 ? 1 : 0)
    );
    writeDetection(detections, 2, [2, 2, 14, 14], 0.85, 2);
    writeDetection(
      detections,
      3,
      [3, 3, 16, 16],
      0.8,
      3,
      (channel) => (channel === 0 ? 1 : 0)
    );
    const prototypes = new Float32Array(PROTOTYPE_LENGTH);
    prototypes.fill(1, 0, PROTOTYPE_PLANE_SIZE);

    const segments = postprocessModelTensors(
      { detections, prototypes },
      identityLetterbox(20),
      20,
      20
    );

    expect(
      segments.map(({ id, className, confidence, bbox, detectionSource }) => ({
        id,
        className,
        confidence,
        bbox,
        detectionSource
      }))
    ).toEqual([
      {
        id: "seg_1",
        className: "long sleeve outwear",
        confidence: Math.fround(0.9),
        bbox: [1, 1, 12, 12],
        detectionSource: "yolo"
      },
      {
        id: "seg_2",
        className: "short sleeve dress",
        confidence: Math.fround(0.8),
        bbox: [3, 3, 16, 16],
        detectionSource: "yolo"
      }
    ]);
    expect(segments[0].mask).toMatchObject({ width: 11, height: 11 });
    expect(segments[1].mask).toMatchObject({ width: 13, height: 13 });
    expect(segments[0].mask?.data.every((value) => value === 255)).toBe(true);
    expect(segments[1].mask?.data.every((value) => value === 255)).toBe(true);
  });

  it("returns the exact fallback for no detections and for all-empty masks", () => {
    const expectedFallback = [
      {
        id: "seg_1",
        className: "full_image_fallback",
        confidence: null,
        bbox: [0, 0, 20, 20],
        detectionSource: "full_image_fallback",
        mask: null
      }
    ];

    expect(
      postprocessModelTensors(
        {
          detections: new Float32Array(DETECTION_LENGTH),
          prototypes: new Float32Array(PROTOTYPE_LENGTH)
        },
        identityLetterbox(20),
        20,
        20
      )
    ).toEqual(expectedFallback);

    const emptyMaskDetection = new Float32Array(DETECTION_LENGTH);
    writeDetection(emptyMaskDetection, 0, [2, 2, 18, 18], 0.9, 4);
    expect(
      postprocessModelTensors(
        {
          detections: emptyMaskDetection,
          prototypes: new Float32Array(PROTOTYPE_LENGTH)
        },
        identityLetterbox(20),
        20,
        20
      )
    ).toEqual(expectedFallback);
  });

  it("does not turn invalid prototype data into a successful fallback", () => {
    const detections = new Float32Array(DETECTION_LENGTH);
    writeDetection(
      detections,
      0,
      [2, 2, 18, 18],
      0.9,
      0,
      (channel) => (channel === 0 ? 1 : 0)
    );
    const prototypes = new Float32Array(PROTOTYPE_LENGTH);
    prototypes[PROTOTYPE_LENGTH - 1] = Number.NaN;

    expectLocalError(
      () =>
        postprocessModelTensors(
          { detections, prototypes },
          identityLetterbox(20),
          20,
          20
        ),
      "LOCAL_SEGMENT_POSTPROCESS_FAILED"
    );
  });
});

describe("cutout pixels", () => {
  it("crops source RGB without resampling and applies mask bytes as alpha", () => {
    const image = {
      width: 3,
      height: 2,
      rgb: new Uint8Array([
        1, 2, 3,
        4, 5, 6,
        7, 8, 9,
        10, 11, 12,
        13, 14, 15,
        16, 17, 18
      ])
    };

    const cutout = createCutoutRgba(
      image,
      [1, 0, 3, 2],
      new Uint8Array([0, 64, 128, 255])
    );
    expect(cutout).toEqual({
      width: 2,
      height: 2,
      rgba: new Uint8ClampedArray([
        4, 5, 6, 0,
        7, 8, 9, 64,
        13, 14, 15, 128,
        16, 17, 18, 255
      ])
    });

    expect(() => createCutoutRgba(image, [0, 0, 3, 2], null)).toThrowError(
      expect.objectContaining({ code: "LOCAL_INVALID_REQUEST" })
    );
  });
});
