import type * as Ort from "onnxruntime-web";

import modelManifest from "../scripts/model-manifest.json";

declare const ort: typeof Ort;

import {
  BACKGROUND_TARGET,
  LOCAL_SEGMENT_TTL_MS,
  MAX_IMAGE_BYTES,
  MAX_RETAINED_SEGMENTATIONS,
  OFFSCREEN_IDLE_MS,
  OFFSCREEN_TARGET
} from "./shared/constants";
import {
  assertRuntimeResultSize,
  createCombinedLocalCutout,
  createLocalCutout,
  createOriginalImage,
  decodeImageBlob,
  createLocalSegmentation,
  LocalSegmentationError,
  runLocalSegmentation,
  toLocalSegmentationError
} from "./shared/local-segmentation";
import type { DecodedRgbImage } from "./shared/local-segmentation";
import type {
  CreateLocalCutoutResult,
  CreateLocalCutoutsResult,
  GetLocalModelStatusResult,
  GetOriginalImageResult,
  GetSegmentsResult,
  LocalClothingSegment,
  LocalErrorCode,
  LocalModelStatus,
  LocalOffscreenIdleMessage,
  LocalPrewarmResult,
  LocalSegmentCutout,
  LocalSegmentation
} from "./shared/local-types";

ort.env.wasm.wasmPaths = chrome.runtime.getURL("assets/ort/");
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
const MODEL_FILENAME = modelManifest.source.split(/[\\/]/).pop() ?? "YOLO26s-seg.onnx";
const MODEL_URL = chrome.runtime.getURL(`assets/models/${MODEL_FILENAME}`);
const MAX_WASM_THREADS = 4;

type SessionAttempt =
  | "webgpu"
  | "wasm-threaded"
  | "wasm-single";

type WebGpuNavigator = Navigator & {
  gpu?: {
    requestAdapter?: unknown;
  };
};

const failedSessionAttempts = new Set<SessionAttempt>();
let selectedSessionAttempt: SessionAttempt | null = null;

type RuntimeFailure = {
  ok: false;
  error: {
    code: LocalErrorCode;
    message: string;
  };
};

type OffscreenResponse =
  | GetSegmentsResult
  | CreateLocalCutoutResult
  | CreateLocalCutoutsResult
  | GetOriginalImageResult
  | GetLocalModelStatusResult
  | LocalPrewarmResult;

type SegmentationRecord = {
  sourceHash: string;
  source: DecodedRgbImage;
  segmentation: LocalSegmentation;
  masks: ReadonlyMap<string, Uint8Array>;
  originalBlob: Blob | null;
  expiresAt: number;
};

const records = new Map<string, SegmentationRecord>();
const sourceHashIndex = new Map<string, string>();
const sourceUrlIndex = new Map<string, string>();

let modelStatus: LocalModelStatus = "idle";
let modelSessionPromise: Promise<Ort.InferenceSession> | null = null;
let prewarmPromise: Promise<LocalPrewarmResult> | null = null;
let operationQueue: Promise<void> = Promise.resolve();
let pendingOperationCount = 0;
let idleTimer: number | null = null;
let recordExpiryTimer: number | null = null;

function serializeKnownFailure(code: LocalErrorCode, message: string): RuntimeFailure {
  return {
    ok: false,
    error: { code, message }
  };
}

function serializeError(
  error: unknown,
  fallbackCode: LocalErrorCode,
  fallbackMessage: string
): RuntimeFailure {
  const localError = toLocalSegmentationError(error, fallbackCode, fallbackMessage);
  return serializeKnownFailure(localError.code, localError.message);
}

function supportsWebGpu(): boolean {
  const gpu = (navigator as WebGpuNavigator).gpu;
  return gpu !== undefined && typeof gpu.requestAdapter === "function";
}

function threadedWasmThreadCount(): number {
  if (
    globalThis.crossOriginIsolated !== true ||
    typeof globalThis.SharedArrayBuffer !== "function"
  ) {
    return 1;
  }

  const hardwareConcurrency =
    Number.isSafeInteger(navigator.hardwareConcurrency) &&
    navigator.hardwareConcurrency > 1
      ? navigator.hardwareConcurrency
      : 1;
  return hardwareConcurrency === 1
    ? 1
    : Math.min(
        MAX_WASM_THREADS,
        Math.max(2, Math.floor(hardwareConcurrency / 2))
      );
}

async function tryCreateSession(
  attempt: SessionAttempt,
  options: Ort.InferenceSession.SessionOptions
): Promise<Ort.InferenceSession | null> {
  if (failedSessionAttempts.has(attempt)) return null;
  try {
    const session = await ort.InferenceSession.create(MODEL_URL, options);
    selectedSessionAttempt = attempt;
    return session;
  } catch {
    failedSessionAttempts.add(attempt);
    return null;
  }
}

async function createModelSession(): Promise<Ort.InferenceSession> {
  if (selectedSessionAttempt !== null) {
    throw new Error("The selected model session is unavailable.");
  }
  const threadCount = threadedWasmThreadCount();
  ort.env.wasm.numThreads = threadCount;


  if (supportsWebGpu()) {
    const webGpu = await tryCreateSession("webgpu", {
      executionProviders: ["webgpu"]
    });
    if (webGpu) return webGpu;
  }

  if (threadCount > 1) {
    const threadedWasm = await tryCreateSession("wasm-threaded", {
      executionProviders: ["wasm"]
    });
    if (threadedWasm) return threadedWasm;
  }

  ort.env.wasm.numThreads = 1;
  const singleThreadedWasm = await tryCreateSession("wasm-single", {
    executionProviders: ["wasm"]
  });
  if (singleThreadedWasm) return singleThreadedWasm;

  throw new Error("No supported local inference provider could be initialized.");
}

function getModelSession(): Promise<Ort.InferenceSession> {
  if (modelSessionPromise) return modelSessionPromise;

  modelStatus = "loading";
  modelSessionPromise = createModelSession().then(
    (session) => {
      modelStatus = "ready";
      return session;
    },
    (error: unknown) => {
      modelStatus = "error";
      throw new LocalSegmentationError(
        "LOCAL_SEGMENT_MODEL_INIT_FAILED",
        "Failed to initialize the local clothing model.",
        error
      );
    }
  );
  return modelSessionPromise;
}

function removeRecord(segmentationId: string, record: SegmentationRecord): void {
  records.delete(segmentationId);
  if (sourceHashIndex.get(record.sourceHash) === segmentationId) {
    sourceHashIndex.delete(record.sourceHash);
  }
  for (const [sourceUrl, sourceHash] of sourceUrlIndex) {
    if (sourceHash === record.sourceHash) sourceUrlIndex.delete(sourceUrl);
  }
  record.source.rgb = new Uint8Array(0);
  record.originalBlob = null;
}

function scheduleRecordExpiry(now: number): void {
  if (recordExpiryTimer !== null) {
    window.clearTimeout(recordExpiryTimer);
    recordExpiryTimer = null;
  }

  let nearestExpiry = Number.POSITIVE_INFINITY;
  for (const record of records.values()) {
    nearestExpiry = Math.min(nearestExpiry, record.expiresAt);
  }
  if (!Number.isFinite(nearestExpiry)) return;

  recordExpiryTimer = window.setTimeout(() => {
    recordExpiryTimer = null;
    evictExpiredRecords(Date.now());
  }, Math.max(0, nearestExpiry - now));
}

function evictExpiredRecords(now: number): void {
  for (const [segmentationId, record] of records) {
    if (record.expiresAt <= now) removeRecord(segmentationId, record);
  }
  scheduleRecordExpiry(now);
}

function touchRecord(segmentationId: string, record: SegmentationRecord): void {
  records.delete(segmentationId);
  records.set(segmentationId, record);
}

function cacheSourceUrl(sourceUrl: string, sourceHash: string): void {
  sourceUrlIndex.delete(sourceUrl);
  sourceUrlIndex.set(sourceUrl, sourceHash);
  while (sourceUrlIndex.size > MAX_RETAINED_SEGMENTATIONS) {
    const oldest = sourceUrlIndex.keys().next().value;
    if (!oldest) break;
    sourceUrlIndex.delete(oldest);
  }
}

function insertRecord(
  segmentationId: string,
  record: SegmentationRecord,
  sourceUrl: string,
  now: number
): void {
  evictExpiredRecords(now);
  while (records.size >= MAX_RETAINED_SEGMENTATIONS) {
    const oldest = records.entries().next().value;
    if (!oldest) break;
    removeRecord(oldest[0], oldest[1]);
  }
  records.set(segmentationId, record);
  sourceHashIndex.set(record.sourceHash, segmentationId);
  cacheSourceUrl(sourceUrl, record.sourceHash);
  scheduleRecordExpiry(now);
}

function clearRecords(): void {
  for (const [segmentationId, record] of records) {
    removeRecord(segmentationId, record);
  }
  sourceUrlIndex.clear();
  if (recordExpiryTimer !== null) {
    window.clearTimeout(recordExpiryTimer);
    recordExpiryTimer = null;
  }
}

function sendIdleSignal(): void {
  const message: LocalOffscreenIdleMessage = {
    target: BACKGROUND_TARGET,
    type: "LOCAL_OFFSCREEN_IDLE"
  };
  void chrome.runtime.sendMessage(message).catch(() => undefined);
}

function resetIdleTimer(): void {
  if (idleTimer !== null) window.clearTimeout(idleTimer);
  idleTimer = window.setTimeout(() => {
    idleTimer = null;
    if (pendingOperationCount !== 0) return;
    clearRecords();
    sendIdleSignal();
  }, OFFSCREEN_IDLE_MS);
}

function enqueueOperation<T>(operation: () => Promise<T>): Promise<T> {
  pendingOperationCount += 1;
  const result = operationQueue.then(operation);
  const settled = result.finally(() => {
    pendingOperationCount -= 1;
    resetIdleTimer();
  });
  operationQueue = settled.then(
    () => undefined,
    () => undefined
  );
  return settled;
}
function prewarmModel(): Promise<LocalPrewarmResult> {
  if (prewarmPromise) return prewarmPromise;

  const request = enqueueOperation<LocalPrewarmResult>(async () => {
    await getModelSession();
    return { ok: true };
  });
  const tracked = request.finally(() => {
    if (prewarmPromise === tracked) prewarmPromise = null;
  });
  prewarmPromise = tracked;
  return tracked;
}


async function readSourceBytes(
  response: Response
): Promise<Uint8Array<ArrayBuffer>> {
  const declaredLengthHeader = response.headers.get("content-length");
  if (declaredLengthHeader && /^\d+$/.test(declaredLengthHeader.trim())) {
    const declaredLength = Number(declaredLengthHeader);
    if (declaredLength > MAX_IMAGE_BYTES) {
      throw new LocalSegmentationError(
        "LOCAL_SEGMENT_SOURCE_TOO_LARGE",
        "Source image exceeds the 12 MiB local limit."
      );
    }
  }

  if (!response.body) {
    const buffer = await response.arrayBuffer();
    if (buffer.byteLength > MAX_IMAGE_BYTES) {
      throw new LocalSegmentationError(
        "LOCAL_SEGMENT_SOURCE_TOO_LARGE",
        "Source image exceeds the 12 MiB local limit."
      );
    }
    return new Uint8Array(buffer);
  }

  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let totalLength = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    totalLength += value.byteLength;
    if (totalLength > MAX_IMAGE_BYTES) {
      void reader.cancel().catch(() => undefined);
      throw new LocalSegmentationError(
        "LOCAL_SEGMENT_SOURCE_TOO_LARGE",
        "Source image exceeds the 12 MiB local limit."
      );
    }
    chunks.push(value);
  }

  const bytes = new Uint8Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bytes;
}

async function hashSourceBytes(
  bytes: Uint8Array<ArrayBuffer>
): Promise<string> {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  let sourceHash = "";
  for (const byte of digest) {
    sourceHash += byte.toString(16).padStart(2, "0");
  }
  return sourceHash;
}

async function acquireSource(
  imageUrl: string
): Promise<{ sourceHash: string; blob: Blob }> {
  try {
    const response = await fetch(imageUrl, {
      cache: "force-cache",
      credentials: "omit",
      referrerPolicy: "no-referrer"
    });
    if (!response.ok) {
      throw new LocalSegmentationError(
        "LOCAL_SEGMENT_SOURCE_FETCH_FAILED",
        `Failed to read source image (${response.status}).`
      );
    }

    const mediaType = response.headers
      .get("content-type")
      ?.split(";", 1)[0]
      .trim()
      .toLowerCase();
    if (!mediaType?.startsWith("image/")) {
      throw new LocalSegmentationError(
        "LOCAL_SEGMENT_SOURCE_FETCH_FAILED",
        "The source URL did not return an image."
      );
    }

    const bytes = await readSourceBytes(response);
    const sourceHash = await hashSourceBytes(bytes);
    return {
      sourceHash,
      blob: new Blob([bytes], { type: mediaType })
    };
  } catch (error) {
    if (error instanceof LocalSegmentationError) throw error;
    throw new LocalSegmentationError(
      "LOCAL_SEGMENT_SOURCE_FETCH_FAILED",
      "Failed to read the source image locally.",
      error
    );
  }
}

function requireSourceImageUrl(value: string): string {
  try {
    const parsed = new URL(value.trim());
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      throw new TypeError("Unsupported source image URL protocol.");
    }
    return parsed.href;
  } catch (error) {
    throw new LocalSegmentationError(
      "LOCAL_INVALID_REQUEST",
      "A valid HTTP source image URL is required.",
      error
    );
  }
}

function buildSegmentationId(): string {
  return crypto.randomUUID();
}

function getLiveRecordBySourceHash(
  sourceHash: string,
  now: number
): [string, SegmentationRecord] | null {
  evictExpiredRecords(now);
  const segmentationId = sourceHashIndex.get(sourceHash);
  if (!segmentationId) return null;
  const record = records.get(segmentationId);
  if (!record) {
    sourceHashIndex.delete(sourceHash);
    return null;
  }
  touchRecord(segmentationId, record);
  return [segmentationId, record];
}

function getLiveRecordBySourceUrl(
  sourceUrl: string,
  now: number
): [string, SegmentationRecord] | null {
  const sourceHash = sourceUrlIndex.get(sourceUrl);
  if (!sourceHash) return null;
  const cached = getLiveRecordBySourceHash(sourceHash, now);
  if (!cached) {
    sourceUrlIndex.delete(sourceUrl);
    return null;
  }
  cacheSourceUrl(sourceUrl, sourceHash);
  return cached;
}

async function acquireSourceFromDataUrl(
  imageDataUrl: string
): Promise<{ sourceHash: string; blob: Blob }> {
  const commaIndex = imageDataUrl.indexOf(",");
  if (commaIndex === -1 || !imageDataUrl.startsWith("data:")) {
    throw new LocalSegmentationError(
      "LOCAL_INVALID_REQUEST",
      "A valid image data URL is required."
    );
  }

  const header = imageDataUrl.slice(5, commaIndex);
  const mediaType = header.split(";", 1)[0]?.trim().toLowerCase();
  if (!mediaType?.startsWith("image/") || !/;base64(?:;|$)/i.test(header)) {
    throw new LocalSegmentationError(
      "LOCAL_INVALID_REQUEST",
      "Only base64 image data URLs are supported."
    );
  }

  const payload = imageDataUrl.slice(commaIndex + 1);
  let binary: string;
  try {
    binary = atob(payload);
  } catch (error) {
    throw new LocalSegmentationError(
      "LOCAL_SEGMENT_DECODE_FAILED",
      "Failed to decode the captured image frame.",
      error
    );
  }

  if (binary.length === 0) {
    throw new LocalSegmentationError(
      "LOCAL_SEGMENT_DECODE_FAILED",
      "The captured image frame is empty."
    );
  }
  if (binary.length > MAX_IMAGE_BYTES) {
    throw new LocalSegmentationError(
      "LOCAL_SEGMENT_SOURCE_TOO_LARGE",
      "Source image exceeds the 12 MiB local limit."
    );
  }

  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  const sourceHash = await hashSourceBytes(bytes);
  return {
    sourceHash,
    blob: new Blob([bytes], { type: mediaType })
  };
}

async function segmentImageDataUrl(imageDataUrl: string): Promise<GetSegmentsResult> {
  return enqueueOperation(async () => {
    const acquired = await acquireSourceFromDataUrl(imageDataUrl);
    const cachedByHash = getLiveRecordBySourceHash(
      acquired.sourceHash,
      Date.now()
    );
    if (cachedByHash) {
      acquired.blob = new Blob();
      const success: GetSegmentsResult = {
        ok: true,
        segmentation: cachedByHash[1].segmentation
      };
      assertRuntimeResultSize(success);
      return success;
    }

    const source = await decodeImageBlob(acquired.blob);
    const session = await getModelSession();
    const run = await runLocalSegmentation(session, source, ort.Tensor);
    const segmentationId = buildSegmentationId();
    const segmentation = createLocalSegmentation(segmentationId, run);
    const success: GetSegmentsResult = { ok: true, segmentation };

    insertRecord(
      segmentationId,
      {
        sourceHash: acquired.sourceHash,
        source,
        segmentation,
        masks: run.masks,
        originalBlob: segmentation.segments.some(
          (segment) => segment.detectionSource === "full_image_fallback"
        ) ? acquired.blob : null,
        expiresAt: Date.now() + LOCAL_SEGMENT_TTL_MS
      },
      `frame:${acquired.sourceHash}`,
      Date.now()
    );
    return success;
  });
}

async function segmentImage(imageUrl: string): Promise<GetSegmentsResult> {
  return enqueueOperation(async () => {
    const sourceUrl = requireSourceImageUrl(imageUrl);
    const now = Date.now();
    const cachedByUrl = getLiveRecordBySourceUrl(sourceUrl, now);
    if (cachedByUrl) {
      const success: GetSegmentsResult = {
        ok: true,
        segmentation: cachedByUrl[1].segmentation
      };
      assertRuntimeResultSize(success);
      return success;
    }

    const acquired = await acquireSource(sourceUrl);
    const cachedByHash = getLiveRecordBySourceHash(
      acquired.sourceHash,
      Date.now()
    );
    if (cachedByHash) {
      cacheSourceUrl(sourceUrl, acquired.sourceHash);
      acquired.blob = new Blob();
      const success: GetSegmentsResult = {
        ok: true,
        segmentation: cachedByHash[1].segmentation
      };
      assertRuntimeResultSize(success);
      return success;
    }

    const source = await decodeImageBlob(acquired.blob);
    const session = await getModelSession();
    const run = await runLocalSegmentation(session, source, ort.Tensor);
    const segmentationId = buildSegmentationId();
    const segmentation = createLocalSegmentation(segmentationId, run);
    const success: GetSegmentsResult = { ok: true, segmentation };

    insertRecord(
      segmentationId,
      {
        sourceHash: acquired.sourceHash,
        source,
        segmentation,
        masks: run.masks,
        originalBlob: segmentation.segments.some(
          (segment) => segment.detectionSource === "full_image_fallback"
        ) ? acquired.blob : null,
        expiresAt: Date.now() + LOCAL_SEGMENT_TTL_MS
      },
      sourceUrl,
      Date.now()
    );
    return success;
  });
}

function findSegment(
  record: SegmentationRecord,
  segmentId: string
): LocalClothingSegment | null {
  return record.segmentation.segments.find((segment) => segment.id === segmentId) ?? null;
}

async function createCutout(
  segmentationId: string,
  segmentId: string
): Promise<CreateLocalCutoutResult> {
  return enqueueOperation(async () => {
    const now = Date.now();
    evictExpiredRecords(now);
    const record = records.get(segmentationId);
    if (!record) {
      return serializeKnownFailure(
        "LOCAL_SEGMENT_EXPIRED",
        "The local segmentation has expired."
      );
    }

    const segment = findSegment(record, segmentId);
    if (!segment) {
      return serializeKnownFailure(
        "LOCAL_SEGMENT_EXPIRED",
        "The local segmentation has expired."
      );
    }

    if (segment.detectionSource !== "yolo") {
      return serializeKnownFailure(
        "LOCAL_INVALID_REQUEST",
        "No garment was detected. Download the original image instead."
      );
    }
    const mask = record.masks.get(segment.id);
    if (!mask) {
      return serializeKnownFailure(
        "LOCAL_SEGMENT_EXPIRED",
        "The local segmentation has expired."
      );
    }

    touchRecord(segmentationId, record);
    const cutout = await createLocalCutout(
      record.source,
      record.segmentation.imageWidth,
      record.segmentation.imageHeight,
      segment,
      mask
    );
    const success: CreateLocalCutoutResult = { ok: true, cutout };
    assertRuntimeResultSize(success);
    return success;
  });
}

async function createCutouts(
  segmentationId: string,
  segmentIds: string[]
): Promise<CreateLocalCutoutsResult> {
  return enqueueOperation(async () => {
    const now = Date.now();
    evictExpiredRecords(now);
    const record = records.get(segmentationId);
    if (!record) {
      return serializeKnownFailure(
        "LOCAL_SEGMENT_EXPIRED",
        "The local segmentation has expired."
      );
    }

    const requestedIds = Array.from(
      new Set(segmentIds.map((id) => id.trim()).filter(Boolean))
    );
    if (requestedIds.length === 0) {
      return serializeKnownFailure(
        "LOCAL_INVALID_REQUEST",
        "At least one segment ID is required."
      );
    }

    touchRecord(segmentationId, record);
    const cutouts: LocalSegmentCutout[] = [];
    const selections: Array<{ segment: LocalClothingSegment; mask: Uint8Array }> = [];
    for (const segmentId of requestedIds) {
      const segment = findSegment(record, segmentId);
      if (!segment) {
        return serializeKnownFailure(
          "LOCAL_SEGMENT_EXPIRED",
          "The local segmentation has expired."
        );
      }
      if (segment.detectionSource !== "yolo") {
        return serializeKnownFailure(
          "LOCAL_INVALID_REQUEST",
          "No garment was detected. Download the original image instead."
        );
      }
      const mask = record.masks.get(segment.id);
      if (!mask) {
        return serializeKnownFailure(
          "LOCAL_SEGMENT_EXPIRED",
          "The local segmentation has expired."
        );
      }

      const cutout = await createLocalCutout(
        record.source,
        record.segmentation.imageWidth,
        record.segmentation.imageHeight,
        segment,
        mask
      );
      cutouts.push({
        segmentId: segment.id,
        className: segment.className,
        cutout
      });
      selections.push({ segment, mask });
    }

    const combinedCutout =
      selections.length > 1
        ? await createCombinedLocalCutout(
            record.source,
            record.segmentation.imageWidth,
            record.segmentation.imageHeight,
            selections
          )
        : cutouts[0]?.cutout;

    const success: CreateLocalCutoutsResult = {
      ok: true,
      cutouts,
      combinedCutout
    };
    assertRuntimeResultSize(success);
    return success;
  });
}

async function getOriginalImage(
  segmentationId: string
): Promise<GetOriginalImageResult> {
  return enqueueOperation(async () => {
    evictExpiredRecords(Date.now());
    const record = records.get(segmentationId);
    if (!record) {
      return serializeKnownFailure(
        "LOCAL_SEGMENT_EXPIRED",
        "The local segmentation has expired."
      );
    }
    if (!record.originalBlob) {
      return serializeKnownFailure(
        "LOCAL_INVALID_REQUEST",
        "Original image download is available only when no garment was detected."
      );
    }
    touchRecord(segmentationId, record);
    const original = await createOriginalImage(
      record.originalBlob,
      record.segmentation.imageWidth,
      record.segmentation.imageHeight
    );
    const success: GetOriginalImageResult = { ok: true, original };
    assertRuntimeResultSize(success);
    return success;
  });
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isNonBlankString(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

async function handleTargetedMessage(
  message: Record<string, unknown>
): Promise<OffscreenResponse> {
  if (message.type === "LOCAL_PREWARM") {
    try {
      return await prewarmModel();
    } catch (error) {
      return serializeError(
        error,
        "LOCAL_SEGMENT_MODEL_INIT_FAILED",
        "Failed to initialize the local clothing model."
      );
    }
  }

  if (message.type === "LOCAL_GET_MODEL_STATUS") {
    const success: GetLocalModelStatusResult = { ok: true, status: modelStatus };
    return success;
  }

  if (message.type === "LOCAL_SEGMENT_IMAGE") {
    if (isNonBlankString(message.imageDataUrl)) {
      try {
        return await segmentImageDataUrl(message.imageDataUrl);
      } catch (error) {
        return serializeError(
          error,
          "LOCAL_SEGMENT_INFERENCE_FAILED",
          "Local clothing model inference failed."
        );
      }
    }
    if (!isNonBlankString(message.imageUrl)) {
      return serializeKnownFailure(
        "LOCAL_INVALID_REQUEST",
        "A source image URL is required."
      );
    }
    try {
      return await segmentImage(message.imageUrl);
    } catch (error) {
      return serializeError(
        error,
        "LOCAL_SEGMENT_INFERENCE_FAILED",
        "Local clothing model inference failed."
      );
    }
  }

  if (message.type === "LOCAL_CREATE_CUTOUT") {
    if (!isNonBlankString(message.segmentationId) || !isNonBlankString(message.segmentId)) {
      return serializeKnownFailure(
        "LOCAL_INVALID_REQUEST",
        "A segmentation ID and segment ID are required."
      );
    }
    try {
      return await createCutout(message.segmentationId, message.segmentId);
    } catch (error) {
      return serializeError(
        error,
        "LOCAL_SEGMENT_POSTPROCESS_FAILED",
        "Failed to create the local cutout."
      );
    }
  }

  if (message.type === "LOCAL_CREATE_CUTOUTS") {
    if (
      !isNonBlankString(message.segmentationId) ||
      !Array.isArray(message.segmentIds) ||
      message.segmentIds.length === 0 ||
      !message.segmentIds.every((id) => isNonBlankString(id))
    ) {
      return serializeKnownFailure(
        "LOCAL_INVALID_REQUEST",
        "A segmentation ID and at least one segment ID are required."
      );
    }
    try {
      return await createCutouts(
        message.segmentationId,
        message.segmentIds as string[]
      );
    } catch (error) {
      return serializeError(
        error,
        "LOCAL_SEGMENT_POSTPROCESS_FAILED",
        "Failed to create the local cutouts."
      );
    }
  }

  if (message.type === "LOCAL_GET_ORIGINAL_IMAGE") {
    if (!isNonBlankString(message.segmentationId)) {
      return serializeKnownFailure(
        "LOCAL_INVALID_REQUEST",
        "A segmentation ID is required."
      );
    }
    try {
      return await getOriginalImage(message.segmentationId.trim());
    } catch (error) {
      return serializeError(
        error,
        "LOCAL_SEGMENT_POSTPROCESS_FAILED",
        "Original image export failed."
      );
    }
  }

  return serializeKnownFailure("LOCAL_INVALID_REQUEST", "Unsupported local operation.");
}

chrome.runtime.onMessage.addListener((message: unknown, _sender, sendResponse) => {
  if (!isRecord(message) || message.target !== OFFSCREEN_TARGET) {
    return undefined;
  }

  void handleTargetedMessage(message).then(
    (response) => sendResponse(response),
    (error: unknown) => {
      sendResponse(
        serializeError(
          error,
          "LOCAL_SEGMENT_POSTPROCESS_FAILED",
          "Local offscreen operation failed."
        )
      );
    }
  );
  return true;
});
