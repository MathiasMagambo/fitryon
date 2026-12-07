import offscreenDocumentUrl from "url:~src/offscreen.html";

import {
  BACKGROUND_TARGET,
  MAX_LOCAL_SEGMENTS,
  OFFSCREEN_TARGET
} from "./shared/constants";
import {
  isCutoutHistorySupported,
  sanitizeHttpUrl,
  saveCutoutGroupRecord,
  saveCutoutRecord
} from "./shared/cutout-history";
import type {
  CreateLocalCutoutResult,
  CreateLocalCutoutsResult,
  FitryonOpenPickerMessage,
  GetLocalModelStatusResult,
  GetOriginalImageResult,
  GetSegmentsResult,
  LocalClothingSegment,
  LocalCutout,
  LocalErrorCode,
  LocalIdleResult,
  LocalPrewarmResult,
  LocalModelStatus,
  LocalSegmentCutout,
  LocalSegmentation,
  OffscreenRequest,
  RuntimeResult
} from "./shared/local-types";


type LocalFailure = {
  ok: false;
  error: {
    code: LocalErrorCode;
    message: string;
  };
};


const CONTEXT_MENU_ID = "fitryon-cutout";
const CONTEXT_MENU_TITLE = "Create clothing cutout";
const OFFSCREEN_JUSTIFICATION = "Decode images and run local clothing segmentation.";
const MAX_TRACKED_SEGMENTATION_SOURCES = 20;
const segmentationSourceUrls = new Map<string, string>();

function rememberSegmentationSourceUrl(segmentationId: string, imageUrl: string): void {
  segmentationSourceUrls.delete(segmentationId);
  segmentationSourceUrls.set(segmentationId, imageUrl);
  while (segmentationSourceUrls.size > MAX_TRACKED_SEGMENTATION_SOURCES) {
    const oldest = segmentationSourceUrls.keys().next().value;
    if (!oldest) break;
    segmentationSourceUrls.delete(oldest);
  }
}

const LOCAL_ERROR_CODES: Record<LocalErrorCode, true> = {
  LOCAL_INVALID_REQUEST: true,
  LOCAL_SEGMENT_SOURCE_FETCH_FAILED: true,
  LOCAL_SEGMENT_SOURCE_TOO_LARGE: true,
  LOCAL_SEGMENT_IMAGE_TOO_LARGE: true,
  LOCAL_SEGMENT_DECODE_FAILED: true,
  LOCAL_SEGMENT_MODEL_INIT_FAILED: true,
  LOCAL_SEGMENT_INFERENCE_FAILED: true,
  UNSUPPORTED_MODEL_OUTPUT: true,
  LOCAL_SEGMENT_POSTPROCESS_FAILED: true,
  LOCAL_SEGMENT_RESULT_TOO_LARGE: true,
  LOCAL_SEGMENT_EXPIRED: true,
  LOCAL_CUTOUT_TOO_LARGE: true
};


let offscreenCreationPromise: Promise<void> | null = null;
let offscreenClosePromise: Promise<void> | null = null;
let prewarmPromise: Promise<LocalPrewarmResult> | null = null;

class LocalRequestError extends Error {
  readonly code: LocalErrorCode;

  constructor(code: LocalErrorCode, message: string) {
    super(message);
    this.name = "LocalRequestError";
    this.code = code;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isLocalClothingSegment(
  value: unknown,
  imageWidth: number,
  imageHeight: number
): value is LocalClothingSegment {
  if (!isRecord(value) || !Array.isArray(value.bbox) || value.bbox.length !== 4) {
    return false;
  }

  const [x1, y1, x2, y2] = value.bbox;
  const validBox =
    Number.isSafeInteger(x1) &&
    Number.isSafeInteger(y1) &&
    Number.isSafeInteger(x2) &&
    Number.isSafeInteger(y2) &&
    (x1 as number) >= 0 &&
    (y1 as number) >= 0 &&
    (x2 as number) > (x1 as number) &&
    (y2 as number) > (y1 as number) &&
    (x2 as number) <= imageWidth &&
    (y2 as number) <= imageHeight;
  if (!validBox) return false;

  if (
    typeof value.id !== "string" ||
    typeof value.className !== "string" ||
    (value.detectionSource !== "yolo" &&
      value.detectionSource !== "full_image_fallback")
  ) {
    return false;
  }

  if (value.detectionSource === "yolo") {
    return (
      typeof value.confidence === "number" &&
      Number.isFinite(value.confidence) &&
      typeof value.maskDataUrl === "string"
    );
  }

  return value.confidence === null && value.maskDataUrl === null;
}

function isLocalSegmentation(value: unknown): value is LocalSegmentation {
  if (
    !isRecord(value) ||
    typeof value.segmentationId !== "string" ||
    !Number.isSafeInteger(value.imageWidth) ||
    (value.imageWidth as number) <= 0 ||
    !Number.isSafeInteger(value.imageHeight) ||
    (value.imageHeight as number) <= 0 ||
    !Array.isArray(value.segments) ||
    value.segments.length === 0 ||
    value.segments.length > MAX_LOCAL_SEGMENTS
  ) {
    return false;
  }

  return value.segments.every((segment) =>
    isLocalClothingSegment(
      segment,
      value.imageWidth as number,
      value.imageHeight as number
    )
  );
}

function isLocalCutout(value: unknown): value is LocalCutout {
  return (
    isRecord(value) &&
    typeof value.dataUrl === "string" &&
    Number.isSafeInteger(value.width) &&
    (value.width as number) > 0 &&
    Number.isSafeInteger(value.height) &&
    (value.height as number) > 0 &&
    typeof value.filename === "string"
  );
}

function isLocalSegmentCutout(value: unknown): value is LocalSegmentCutout {
  return (
    isRecord(value) &&
    typeof value.segmentId === "string" &&
    value.segmentId.length > 0 &&
    typeof value.className === "string" &&
    value.className.length > 0 &&
    isLocalCutout(value.cutout)
  );
}

function failure(code: LocalErrorCode, message: string): LocalFailure {
  return {
    ok: false,
    error: { code, message }
  };
}

function serializeError(
  error: unknown,
  fallbackCode: LocalErrorCode,
  fallbackMessage: string
): LocalFailure {
  if (error instanceof LocalRequestError) {
    return failure(error.code, error.message);
  }
  return failure(fallbackCode, fallbackMessage);
}


function getOffscreenDocumentUrls(): { createUrl: string; fullUrl: string } {
  const extensionRoot = chrome.runtime.getURL("");
  const fullUrl = new URL(offscreenDocumentUrl, extensionRoot).href;
  const createUrl = fullUrl.startsWith(extensionRoot)
    ? fullUrl.slice(extensionRoot.length)
    : offscreenDocumentUrl;
  return { createUrl, fullUrl };
}

async function hasOffscreenDocument(): Promise<boolean> {
  const { fullUrl } = getOffscreenDocumentUrls();

  if (typeof chrome.runtime.getContexts === "function") {
    const contexts = await chrome.runtime.getContexts({
      contextTypes: ["OFFSCREEN_DOCUMENT" as chrome.runtime.ContextType],
      documentUrls: [fullUrl]
    });
    return contexts.length > 0;
  }

  const workerGlobal = globalThis as unknown as {
    clients?: {
      matchAll(): Promise<Array<{ url: string }>>;
    };
  };
  const extensionClients = await workerGlobal.clients?.matchAll();
  return extensionClients?.some((client) => client.url === fullUrl) ?? false;
}

async function createOffscreenDocument(): Promise<void> {
  const { createUrl } = getOffscreenDocumentUrls();
  await chrome.offscreen.createDocument({
    url: createUrl,
    reasons: ["BLOBS"],
    justification: OFFSCREEN_JUSTIFICATION
  });
}

function trackOffscreenCreation(operation: Promise<void>): Promise<void> {
  const tracked = operation.finally(() => {
    if (offscreenCreationPromise === tracked) {
      offscreenCreationPromise = null;
    }
  });
  offscreenCreationPromise = tracked;
  return tracked;
}

async function ensureOffscreenDocument(): Promise<void> {
  const closing = offscreenClosePromise;
  if (closing) {
    try {
      await closing;
    } catch {
      // Discovery below determines whether a document remains usable.
    }
  }

  if (offscreenCreationPromise) {
    await offscreenCreationPromise;
    return;
  }

  await trackOffscreenCreation(
    (async () => {
      if (await hasOffscreenDocument()) return;
      await createOffscreenDocument();
    })()
  );
}

async function recreateOffscreenDocument(): Promise<void> {
  const closing = offscreenClosePromise;
  if (closing) {
    try {
      await closing;
    } catch {
      // A failed close is rechecked before replacement.
    }
  }

  if (offscreenCreationPromise) {
    await offscreenCreationPromise;
    return;
  }

  await trackOffscreenCreation(
    (async () => {
      try {
        if (await hasOffscreenDocument()) {
          await chrome.offscreen.closeDocument();
        }
      } catch {
        // The idle close may have completed between discovery and close.
      }
      await createOffscreenDocument();
    })()
  );
}

function isClosedReceivingPortError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error);
  return (
    /receiving end does not exist/i.test(message) ||
    /message port closed/i.test(message) ||
    /message channel closed/i.test(message)
  );
}

function validateRuntimeResult<T>(
  value: unknown,
  validateSuccess: (response: Record<string, unknown>) => boolean
): RuntimeResult<T> {
  if (isRecord(value) && value.ok === true && validateSuccess(value)) {
    return value as RuntimeResult<T>;
  }

  if (
    isRecord(value) &&
    value.ok === false &&
    isRecord(value.error) &&
    typeof value.error.code === "string" &&
    LOCAL_ERROR_CODES[value.error.code as LocalErrorCode] === true &&
    typeof value.error.message === "string"
  ) {
    return value as RuntimeResult<T>;
  }

  throw new LocalRequestError(
    "LOCAL_SEGMENT_INFERENCE_FAILED",
    "The local segmentation worker returned an invalid response."
  );
}

async function sendAndValidateOffscreenMessage<T>(
  message: OffscreenRequest,
  validateSuccess: (response: Record<string, unknown>) => boolean
): Promise<RuntimeResult<T>> {
  const response: unknown = await chrome.runtime.sendMessage(message);
  return validateRuntimeResult<T>(response, validateSuccess);
}

async function sendOffscreenMessage<T>(
  message: OffscreenRequest,
  validateSuccess: (response: Record<string, unknown>) => boolean
): Promise<RuntimeResult<T>> {
  await ensureOffscreenDocument();

  try {
    return await sendAndValidateOffscreenMessage<T>(message, validateSuccess);
  } catch (error) {
    if (!isClosedReceivingPortError(error)) throw error;
  }

  await recreateOffscreenDocument();
  return sendAndValidateOffscreenMessage<T>(message, validateSuccess);
}
function prewarmLocalModel(): Promise<LocalPrewarmResult> {
  if (prewarmPromise) return prewarmPromise;

  const request = (async (): Promise<LocalPrewarmResult> => {
    try {
      return await sendOffscreenMessage<Record<never, never>>(
        {
          target: OFFSCREEN_TARGET,
          type: "LOCAL_PREWARM"
        },
        (response) => Object.keys(response).length === 1
      );
    } catch (error) {
      return serializeError(
        error,
        "LOCAL_SEGMENT_MODEL_INIT_FAILED",
        "Failed to initialize the local clothing model."
      );
    }
  })();
  const tracked = request.finally(() => {
    if (prewarmPromise === tracked) prewarmPromise = null;
  });
  prewarmPromise = tracked;
  return tracked;
}



const MAX_IMAGE_DATA_URL_LENGTH = 18 * 1024 * 1024;

async function getSegments(message: Record<string, unknown>): Promise<GetSegmentsResult> {
  const rawDataUrl =
    typeof message.imageDataUrl === "string" ? message.imageDataUrl.trim() : "";

  if (rawDataUrl) {
    if (!/^data:image\/[a-z0-9.+-]+;base64,/i.test(rawDataUrl)) {
      return failure(
        "LOCAL_INVALID_REQUEST",
        "A valid image data URL is required."
      );
    }
    if (rawDataUrl.length > MAX_IMAGE_DATA_URL_LENGTH) {
      return failure(
        "LOCAL_SEGMENT_SOURCE_TOO_LARGE",
        "Source image exceeds the 12 MiB local limit."
      );
    }
    const sourceUrl = sanitizeHttpUrl(message.clothingImageUrl);
    try {
      const result = await sendOffscreenMessage<{ segmentation: LocalSegmentation }>(
        {
          target: OFFSCREEN_TARGET,
          type: "LOCAL_SEGMENT_IMAGE",
          imageDataUrl: rawDataUrl
        },
        (response) => isLocalSegmentation(response.segmentation)
      );
      if (result.ok && sourceUrl) {
        rememberSegmentationSourceUrl(result.segmentation.segmentationId, sourceUrl);
      }
      return result;
    } catch (error) {
      return serializeError(
        error,
        "LOCAL_SEGMENT_INFERENCE_FAILED",
        "Local clothing segmentation failed."
      );
    }
  }

  const clothingImageUrl =
    typeof message.clothingImageUrl === "string"
      ? message.clothingImageUrl.trim()
      : "";
  if (!clothingImageUrl) {
    return failure(
      "LOCAL_INVALID_REQUEST",
      "A clothing image URL is required."
    );
  }

  let imageUrl: string;
  try {
    const parsed = new URL(clothingImageUrl);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      throw new TypeError("Unsupported source image URL protocol.");
    }
    imageUrl = parsed.href;
  } catch {
    return failure(
      "LOCAL_INVALID_REQUEST",
      "A valid HTTP clothing image URL is required."
    );
  }

  try {
    const result = await sendOffscreenMessage<{ segmentation: LocalSegmentation }>(
      {
        target: OFFSCREEN_TARGET,
        type: "LOCAL_SEGMENT_IMAGE",
        imageUrl
      },
      (response) => isLocalSegmentation(response.segmentation)
    );
    if (result.ok) {
      rememberSegmentationSourceUrl(result.segmentation.segmentationId, imageUrl);
    }
    return result;
  } catch (error) {
    return serializeError(
      error,
      "LOCAL_SEGMENT_INFERENCE_FAILED",
      "Local clothing segmentation failed."
    );
  }
}

async function createLocalCutout(
  message: Record<string, unknown>
): Promise<CreateLocalCutoutResult> {
  const segmentationId =
    typeof message.segmentationId === "string"
      ? message.segmentationId.trim()
      : "";
  const segmentId =
    typeof message.segmentId === "string" ? message.segmentId.trim() : "";

  if (!segmentationId || !segmentId) {
    return failure(
      "LOCAL_INVALID_REQUEST",
      "A segmentation ID and segment ID are required."
    );
  }

  try {
    const result = await sendOffscreenMessage<{ cutout: LocalCutout }>(
      {
        target: OFFSCREEN_TARGET,
        type: "LOCAL_CREATE_CUTOUT",
        segmentationId,
        segmentId
      },
      (response) => isLocalCutout(response.cutout)
    );
    if (result.ok && isCutoutHistorySupported()) {
      const originalImageUrl =
        sanitizeHttpUrl(message.originalImageUrl) ??
        segmentationSourceUrls.get(segmentationId) ??
        "";
      const sourcePageUrl = sanitizeHttpUrl(message.sourcePageUrl);
      const className =
        typeof message.className === "string" ? message.className : undefined;
      const confidence =
        typeof message.confidence === "number" && Number.isFinite(message.confidence)
          ? message.confidence
          : null;
      try {
        await saveCutoutRecord({
          cutout: result.cutout,
          originalImageUrl,
          sourcePageUrl,
          className,
          confidence
        });
      } catch {
        // Storage failures should never block returning the freshly created cutout.
      }
    }
    return result;
  } catch (error) {
    return serializeError(
      error,
      "LOCAL_SEGMENT_POSTPROCESS_FAILED",
      "Local cutout creation failed."
    );
  }
}

async function createLocalCutouts(
  message: Record<string, unknown>
): Promise<CreateLocalCutoutsResult> {
  const segmentationId =
    typeof message.segmentationId === "string"
      ? message.segmentationId.trim()
      : "";
  const rawSegmentIds = Array.isArray(message.segmentIds)
    ? message.segmentIds
    : [];
  const segmentIds = Array.from(
    new Set(
      rawSegmentIds
        .filter((id): id is string => typeof id === "string")
        .map((id) => id.trim())
        .filter(Boolean)
    )
  ).slice(0, MAX_LOCAL_SEGMENTS);

  if (!segmentationId || segmentIds.length === 0) {
    return failure(
      "LOCAL_INVALID_REQUEST",
      "A segmentation ID and at least one segment ID are required."
    );
  }

  try {
    const result = await sendOffscreenMessage<{
      cutouts: LocalSegmentCutout[];
      combinedCutout?: LocalCutout;
    }>(
      {
        target: OFFSCREEN_TARGET,
        type: "LOCAL_CREATE_CUTOUTS",
        segmentationId,
        segmentIds
      },
      (response) =>
        Array.isArray(response.cutouts) &&
        response.cutouts.length > 0 &&
        response.cutouts.length <= MAX_LOCAL_SEGMENTS &&
        response.cutouts.every((item) => isLocalSegmentCutout(item)) &&
        (response.combinedCutout === undefined || isLocalCutout(response.combinedCutout))
    );
    if (result.ok && isCutoutHistorySupported()) {
      const originalImageUrl =
        sanitizeHttpUrl(message.originalImageUrl) ??
        segmentationSourceUrls.get(segmentationId) ??
        "";
      const sourcePageUrl = sanitizeHttpUrl(message.sourcePageUrl);
      try {
        await saveCutoutGroupRecord({
          items: result.cutouts.map((entry) => ({
            cutout: entry.cutout,
            className: entry.className
          })),
          originalImageUrl,
          sourcePageUrl
        });
      } catch {
        // Storage failures should never block returning the freshly created cutouts.
      }
    }
    return result;
  } catch (error) {
    return serializeError(
      error,
      "LOCAL_SEGMENT_POSTPROCESS_FAILED",
      "Local cutout creation failed."
    );
  }
}

async function getOriginalImage(
  message: Record<string, unknown>
): Promise<GetOriginalImageResult> {
  const segmentationId =
    typeof message.segmentationId === "string"
      ? message.segmentationId.trim()
      : "";
  if (!segmentationId) {
    return failure("LOCAL_INVALID_REQUEST", "A segmentation ID is required.");
  }

  try {
    return await sendOffscreenMessage<{ original: LocalCutout }>(
      {
        target: OFFSCREEN_TARGET,
        type: "LOCAL_GET_ORIGINAL_IMAGE",
        segmentationId
      },
      (response) => isLocalCutout(response.original)
    );
  } catch (error) {
    return serializeError(
      error,
      "LOCAL_SEGMENT_POSTPROCESS_FAILED",
      "Original image export failed."
    );
  }
}

async function getLocalModelStatus(): Promise<GetLocalModelStatusResult> {
  if (offscreenClosePromise) {
    return { ok: true, status: "idle" };
  }
  try {
    if (!(await hasOffscreenDocument())) {
      return { ok: true, status: "idle" };
    }

    try {
      return await sendAndValidateOffscreenMessage<{ status: LocalModelStatus }>(
        {
          target: OFFSCREEN_TARGET,
          type: "LOCAL_GET_MODEL_STATUS"
        },
        (response) =>
          response.status === "idle" ||
          response.status === "loading" ||
          response.status === "ready" ||
          response.status === "error"
      );
    } catch (error) {
      if (isClosedReceivingPortError(error)) {
        return { ok: true, status: "idle" };
      }
      throw error;
    }
  } catch (error) {
    return serializeError(
      error,
      "LOCAL_SEGMENT_MODEL_INIT_FAILED",
      "Could not read the local model status."
    );
  }
}

async function closeIdleOffscreenDocument(): Promise<LocalIdleResult> {
  if (!offscreenClosePromise) {
    const closeOperation = (async () => {
      const creating = offscreenCreationPromise;
      if (creating) {
        try {
          await creating;
        } catch {
          // A failed creation still leaves closeDocument safe to attempt.
        }
      }
      await chrome.offscreen.closeDocument();
    })();
    const tracked = closeOperation.finally(() => {
      if (offscreenClosePromise === tracked) {
        offscreenClosePromise = null;
      }
    });
    offscreenClosePromise = tracked;
  }

  const closing = offscreenClosePromise;
  try {
    await closing;
    return { ok: true };
  } catch (error) {
    return serializeError(
      error,
      "LOCAL_SEGMENT_INFERENCE_FAILED",
      "Could not close the idle local segmentation worker."
    );
  }
}

function ensureContextMenu(): void {
  chrome.contextMenus.removeAll(() => {
    void chrome.runtime.lastError;
    chrome.contextMenus.create(
      {
        id: CONTEXT_MENU_ID,
        title: CONTEXT_MENU_TITLE,
        contexts: ["image"]
      },
      () => {
        void chrome.runtime.lastError;
      }
    );
  });
}

chrome.runtime.onInstalled.addListener(ensureContextMenu);
chrome.runtime.onStartup.addListener(ensureContextMenu);

chrome.contextMenus.onClicked.addListener((info, tab) => {
  if (
    info.menuItemId !== CONTEXT_MENU_ID ||
    !info.srcUrl ||
    typeof tab?.id !== "number"
  ) {
    return;
  }

  const pickerMessage: FitryonOpenPickerMessage = {
    type: "FITRYON_OPEN_PICKER",
    originalUrl: info.srcUrl
  };
  void chrome.tabs
    .sendMessage(tab.id, pickerMessage, { frameId: info.frameId ?? 0 })
    .catch(() => undefined);
});

chrome.runtime.onMessage.addListener((message: unknown, sender, sendResponse) => {
  if (chrome.runtime.id && sender.id !== chrome.runtime.id) return false;
  if (!isRecord(message)) return false;

  if (message.target === OFFSCREEN_TARGET) {
    return false;
  }

  if (
    message.target !== undefined &&
    message.target !== BACKGROUND_TARGET
  ) {
    return false;
  }

  if (
    message.target === BACKGROUND_TARGET &&
    message.type === "LOCAL_OFFSCREEN_IDLE"
  ) {
    void closeIdleOffscreenDocument().then(sendResponse);
    return true;
  }

  if (message.target !== undefined) {
    return false;
  }

  if (message.type === "PREWARM") {
    void prewarmLocalModel().then(sendResponse);
    return true;
  }

  if (message.type === "GET_SEGMENTS") {
    void getSegments(message).then(sendResponse);
    return true;
  }

  if (message.type === "CREATE_LOCAL_CUTOUT") {
    void createLocalCutout(message).then(sendResponse);
    return true;
  }

  if (message.type === "CREATE_LOCAL_CUTOUTS") {
    void createLocalCutouts(message).then(sendResponse);
    return true;
  }

  if (message.type === "GET_ORIGINAL_IMAGE") {
    void getOriginalImage(message).then(sendResponse);
    return true;
  }

  if (message.type === "GET_LOCAL_MODEL_STATUS") {
    void getLocalModelStatus().then(sendResponse);
    return true;
  }

  return false;
});
