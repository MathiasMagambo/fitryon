import { Buffer } from "node:buffer";
import { EventEmitter, once } from "node:events";

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import modelManifest from "../scripts/model-manifest.json";

const EXPECTED_MODEL_URL = `chrome-extension://test/assets/models/${modelManifest.source.split(/[\\/]/).pop() ?? "YOLO26s-seg.onnx"}`;

import {
  BACKGROUND_TARGET,
  LOCAL_SEGMENT_TTL_MS,
  MAX_IMAGE_BYTES,
  OFFSCREEN_IDLE_MS,
  OFFSCREEN_TARGET
} from "./shared/constants";
import type {
  LocalCutout,
  LocalSegmentation
} from "./shared/local-types";
import type {
  DecodedRgbImage,
  LocalSegmentationRun
} from "./shared/local-segmentation";
import type * as SegmentationAdapter from "./shared/local-segmentation";

const adapters = vi.hoisted(() => {
  class MockLocalSegmentationError extends Error {
    readonly code: string;
    readonly causeValue: unknown;

    constructor(code: string, message: string, causeValue?: unknown) {
      super(message);
      this.name = "LocalSegmentationError";
      this.code = code;
      this.causeValue = causeValue;
    }
  }

  return {
    MockLocalSegmentationError,
    decodeImageBlob: vi.fn(),
    runLocalSegmentation: vi.fn(),
    createLocalSegmentation: vi.fn(),
    createLocalCutout: vi.fn(),
    assertRuntimeResultSize: vi.fn()
  };
});

vi.mock("./shared/local-segmentation", async (importOriginal) => {
  const actual = await importOriginal<typeof SegmentationAdapter>();
  return {
    createOriginalImage: actual.createOriginalImage,
    LocalSegmentationError: adapters.MockLocalSegmentationError,
    toLocalSegmentationError: (
      error: unknown,
      fallbackCode: string,
      fallbackMessage: string
    ) =>
      error instanceof adapters.MockLocalSegmentationError
        ? error
        : new adapters.MockLocalSegmentationError(
            fallbackCode,
            fallbackMessage,
            error
          ),
    decodeImageBlob: adapters.decodeImageBlob,
    runLocalSegmentation: adapters.runLocalSegmentation,
    createLocalSegmentation: adapters.createLocalSegmentation,
    createLocalCutout: adapters.createLocalCutout,
    assertRuntimeResultSize: adapters.assertRuntimeResultSize
  };
});

type RuntimeMessageListener = Parameters<
  typeof chrome.runtime.onMessage.addListener
>[0];

const session = {
  inputNames: ["images"],
  outputNames: ["output0", "output1"]
};

let messageListener: RuntimeMessageListener | undefined;
let sessionCreateMock = vi.fn();
let backgroundSendMessageMock = vi.fn();
let fetchMock = vi.fn();
let digestMock = vi.fn();
let wasmEnvironment: {
  wasmPaths?: string;
  numThreads?: number;
  proxy?: boolean;
};
let decodedLabels: WeakMap<DecodedRgbImage, string>;
let nextSegmentationId = 0;

function makeRun(label: string): LocalSegmentationRun {
  return {
    imageWidth: 10,
    imageHeight: 8,
    segments: [
      {
        id: "seg_1",
        className: label,
        confidence: 0.9,
        bbox: [1, 2, 9, 8],
        detectionSource: "yolo",
        maskDataUrl: `data:image/png;base64,${label}`
      }
    ],
    masks: new Map([["seg_1", Uint8Array.of(1, 0, 1)]])
  };
}

function makeDecoded(label: string): DecodedRgbImage {
  const decoded = {
    width: 10,
    height: 8,
    rgb: new Uint8Array(10 * 8 * 3).fill(label.charCodeAt(0))
  };
  decodedLabels.set(decoded, label);
  return decoded;
}

function makeSegmentation(
  segmentationId: string,
  run: LocalSegmentationRun
): LocalSegmentation {
  return {
    segmentationId,
    imageWidth: run.imageWidth,
    imageHeight: run.imageHeight,
    segments: run.segments
  };
}

function makeCutout(className: string): LocalCutout {
  return {
    dataUrl: `data:image/png;base64,cutout-${className}`,
    width: 8,
    height: 6,
    filename: `${className}.png`
  };
}

async function flushMicrotasks(iterations = 8) {
  for (let index = 0; index < iterations; index += 1) {
    await Promise.resolve();
  }
}

async function sendOffscreenMessage(message: unknown) {
  if (!messageListener) throw new Error("Offscreen listener was not registered.");
  const responseEmitter = new EventEmitter();
  const responsePromise = once(responseEmitter, "response");
  const sender: chrome.runtime.MessageSender = {};
  const keepsChannelOpen = messageListener(message, sender, (response) => {
    responseEmitter.emit("response", response);
  });
  expect(keepsChannelOpen).toBe(true);
  const responseValues = await responsePromise;
  return responseValues[0];
}

function segmentRequest(value: string) {
  const imageUrl = /^https?:\/\//.test(value)
    ? value
    : `https://images.test/${value}.jpg`;
  return {
    target: OFFSCREEN_TARGET,
    type: "LOCAL_SEGMENT_IMAGE",
    imageUrl
  };
}

function imageResponse(
  bytes: Uint8Array<ArrayBuffer>,
  type = "image/jpeg",
  declaredLength = bytes.byteLength
) {
  return new Response(bytes.buffer, {
    status: 200,
    headers: {
      "content-type": type,
      "content-length": String(declaredLength)
    }
  });
}

function cutoutRequest(segmentationId: string, segmentId = "seg_1") {
  return {
    target: OFFSCREEN_TARGET,
    type: "LOCAL_CREATE_CUTOUT",
    segmentationId,
    segmentId
  };
}

function sizeFailure(message: string) {
  return new adapters.MockLocalSegmentationError(
    "LOCAL_SEGMENT_RESULT_TOO_LARGE",
    message
  );
}

beforeEach(async () => {
  vi.resetModules();
  vi.useFakeTimers();
  vi.setSystemTime(0);
  adapters.decodeImageBlob.mockReset();
  adapters.runLocalSegmentation.mockReset();
  adapters.createLocalSegmentation.mockReset();
  adapters.createLocalCutout.mockReset();
  adapters.assertRuntimeResultSize.mockReset();
  sessionCreateMock = vi.fn().mockResolvedValue(session);
  backgroundSendMessageMock = vi.fn().mockResolvedValue({ ok: true });
  fetchMock = vi.fn().mockImplementation(async (input: string) =>
    imageResponse(new TextEncoder().encode(input))
  );
  digestMock = vi.fn().mockImplementation(
    async (_algorithm: string, source: ArrayBufferView) => {
      const bytes = new Uint8Array(
        source.buffer,
        source.byteOffset,
        source.byteLength
      );
      const digest = new Uint8Array(32);
      for (let index = 0; index < bytes.length; index += 1) {
        digest[index % digest.length] ^= bytes[index];
      }
      return digest.buffer;
    }
  );
  wasmEnvironment = {};
  decodedLabels = new WeakMap();
  nextSegmentationId = 0;
  messageListener = undefined;

  adapters.decodeImageBlob.mockImplementation(async (blob: Blob) =>
    makeDecoded(await blob.text())
  );
  adapters.runLocalSegmentation.mockImplementation(
    async (_session: unknown, decoded: DecodedRgbImage) =>
      makeRun(decodedLabels.get(decoded) ?? "unknown")
  );
  adapters.createLocalSegmentation.mockImplementation(
    (segmentationId: string, run: LocalSegmentationRun) => {
      const value = makeSegmentation(segmentationId, run);
      adapters.assertRuntimeResultSize({ ok: true, segmentation: value });
      return value;
    }
  );
  adapters.createLocalCutout.mockImplementation(
    async (
      _decoded: DecodedRgbImage,
      _width: number,
      _height: number,
      segment: LocalSegmentation["segments"][number]
    ) => makeCutout(segment.className)
  );

  vi.stubGlobal("window", globalThis);
  vi.stubGlobal("fetch", fetchMock);
  vi.stubGlobal("navigator", { hardwareConcurrency: 8 });
  vi.stubGlobal("crossOriginIsolated", false);
  vi.stubGlobal("crypto", {
    randomUUID: () => `segmentation-${++nextSegmentationId}`,
    subtle: { digest: digestMock }
  });
  vi.stubGlobal("ort", {
    env: { wasm: wasmEnvironment },
    InferenceSession: { create: sessionCreateMock },
    Tensor: class MockTensor {}
  });
  vi.stubGlobal("chrome", {
    runtime: {
      getURL: (path: string) => `chrome-extension://test/${path}`,
      sendMessage: backgroundSendMessageMock,
      onMessage: {
        addListener: vi.fn((listener: RuntimeMessageListener) => {
          messageListener = listener;
        })
      }
    }
  });

  // The offscreen document is intentionally reloaded to isolate its singleton state.
  await import("./offscreen");
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("offscreen original image download", () => {
  it("retains fetched fallback bytes for explicit original download, never for cutout", async () => {
    const bytes = Buffer.from(
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNgYAAAAAMAASsJTYQAAAAASUVORK5CYII=",
      "base64"
    );
    fetchMock.mockResolvedValueOnce(imageResponse(new Uint8Array(bytes), "image/png"));
    adapters.runLocalSegmentation.mockResolvedValueOnce({
      imageWidth: 1,
      imageHeight: 1,
      segments: [{
        id: "seg_1",
        className: "full_image_fallback",
        confidence: null,
        bbox: [0, 0, 1, 1],
        detectionSource: "full_image_fallback",
        maskDataUrl: null
      }],
      masks: new Map()
    });
    const scan = await sendOffscreenMessage(segmentRequest("transparent"));
    const request = {
      target: OFFSCREEN_TARGET,
      type: "LOCAL_GET_ORIGINAL_IMAGE",
      segmentationId: scan.segmentation.segmentationId
    };
    await expect(sendOffscreenMessage(cutoutRequest(request.segmentationId))).resolves.toMatchObject({
      ok: false,
      error: { code: "LOCAL_INVALID_REQUEST" }
    });
    const result = await sendOffscreenMessage(request);
    expect(result.ok).toBe(true);
    expect(Buffer.from(result.original.dataUrl.split(",")[1], "base64")).toEqual(bytes);
    expect(result.original.dataUrl).toMatch(/^data:image\/png;base64,/);
    expect(result.original.filename).toMatch(/^fitryon-original_.*\.png$/);
    expect(result.original).toMatchObject({ width: 1, height: 1 });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(adapters.createLocalCutout).not.toHaveBeenCalled();

    vi.setSystemTime(LOCAL_SEGMENT_TTL_MS - 1);
    expect((await sendOffscreenMessage(request)).ok).toBe(true);
    vi.setSystemTime(LOCAL_SEGMENT_TTL_MS);
    await expect(sendOffscreenMessage(request)).resolves.toMatchObject({
      ok: false,
      error: { code: "LOCAL_SEGMENT_EXPIRED" }
    });
  });

  it("rejects original export for detected garments and invalid or missing records", async () => {
    await sendOffscreenMessage(segmentRequest("garment"));
    for (const [segmentationId, code] of [
      ["segmentation-1", "LOCAL_INVALID_REQUEST"],
      [" ", "LOCAL_INVALID_REQUEST"],
      ["missing", "LOCAL_SEGMENT_EXPIRED"]
    ]) {
      await expect(sendOffscreenMessage({
        target: OFFSCREEN_TARGET,
        type: "LOCAL_GET_ORIGINAL_IMAGE",
        segmentationId
      })).resolves.toMatchObject({ ok: false, error: { code } });
    }
    await expect(sendOffscreenMessage(cutoutRequest("segmentation-1"))).resolves.toEqual({
      ok: true,
      cutout: makeCutout("https://images.test/garment.jpg")
    });
  });
});

describe("offscreen source acquisition", () => {
  it("fetches with force-cache, hashes exact bytes, and decodes the source Blob once", async () => {
    const bytes = Uint8Array.of(0, 1, 127, 128, 255);
    const digest = Uint8Array.from({ length: 32 }, (_, index) => index);
    fetchMock.mockResolvedValueOnce(imageResponse(bytes, "image/webp"));
    digestMock.mockResolvedValueOnce(digest.buffer);
    const imageUrl = "https://images.test/source.webp";

    const result = await sendOffscreenMessage(segmentRequest(imageUrl));

    expect(result).toMatchObject({ ok: true });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock).toHaveBeenCalledWith(imageUrl, {
      cache: "force-cache",
      credentials: "omit",
      referrerPolicy: "no-referrer"
    });
    expect(digestMock).toHaveBeenCalledWith("SHA-256", bytes);
    expect(adapters.decodeImageBlob).toHaveBeenCalledTimes(1);
    const decodedBlob = adapters.decodeImageBlob.mock.calls[0]?.[0] as Blob;
    expect(decodedBlob.type).toBe("image/webp");
    expect(new Uint8Array(await decodedBlob.arrayBuffer())).toEqual(bytes);
  });

  it("rejects non-image and failed responses before hashing or model work", async () => {
    fetchMock
      .mockResolvedValueOnce(
        new Response("denied", {
          status: 403,
          headers: { "content-type": "text/plain" }
        })
      )
      .mockResolvedValueOnce(imageResponse(Uint8Array.of(1), "text/html"));

    await expect(
      sendOffscreenMessage(segmentRequest("https://images.test/denied.jpg"))
    ).resolves.toEqual({
      ok: false,
      error: {
        code: "LOCAL_SEGMENT_SOURCE_FETCH_FAILED",
        message: "Failed to read source image (403)."
      }
    });
    await expect(
      sendOffscreenMessage(segmentRequest("https://images.test/not-image"))
    ).resolves.toEqual({
      ok: false,
      error: {
        code: "LOCAL_SEGMENT_SOURCE_FETCH_FAILED",
        message: "The source URL did not return an image."
      }
    });

    expect(digestMock).not.toHaveBeenCalled();
    expect(adapters.decodeImageBlob).not.toHaveBeenCalled();
    expect(sessionCreateMock).not.toHaveBeenCalled();
  });

  it("accepts exactly 12 MiB and passes the complete Blob to decoding", async () => {
    const bytes = new Uint8Array(MAX_IMAGE_BYTES);
    bytes[0] = 255;
    bytes[bytes.length - 1] = 127;
    const exactResponse = {
      ok: true,
      status: 200,
      headers: new Headers({
        "content-type": "image/jpeg",
        "content-length": String(MAX_IMAGE_BYTES)
      }),
      body: null,
      arrayBuffer: vi.fn().mockResolvedValue(bytes.buffer)
    } as unknown as Response;
    fetchMock.mockResolvedValueOnce(exactResponse);
    digestMock.mockResolvedValueOnce(new Uint8Array(32).fill(5).buffer);
    adapters.decodeImageBlob.mockResolvedValueOnce(makeDecoded("max"));

    await expect(
      sendOffscreenMessage(segmentRequest("https://images.test/exact.jpg"))
    ).resolves.toMatchObject({ ok: true });

    expect(digestMock).toHaveBeenCalledTimes(1);
    const hashedBytes = digestMock.mock.calls[0]?.[1] as Uint8Array;
    expect(hashedBytes.byteLength).toBe(MAX_IMAGE_BYTES);
    expect(hashedBytes.buffer).toBe(bytes.buffer);
    expect(hashedBytes[0]).toBe(255);
    expect(hashedBytes[hashedBytes.length - 1]).toBe(127);
    const decodedBlob = adapters.decodeImageBlob.mock.calls[0]?.[0] as Blob;
    expect(decodedBlob.size).toBe(MAX_IMAGE_BYTES);
    expect(decodedBlob.type).toBe("image/jpeg");
  });

  it("rejects declared and streamed payloads over 12 MiB before hashing or decoding", async () => {
    fetchMock
      .mockResolvedValueOnce(
        imageResponse(Uint8Array.of(1), "image/jpeg", MAX_IMAGE_BYTES + 1)
      )
      .mockResolvedValueOnce((() => {
        const chunks = [
          { done: false, value: new Uint8Array(MAX_IMAGE_BYTES) },
          { done: false, value: Uint8Array.of(1) },
          { done: true, value: undefined }
        ];
        return {
          ok: true,
          status: 200,
          headers: new Headers({ "content-type": "image/png" }),
          body: {
            getReader: () => ({
              read: vi.fn(async () => chunks.shift()),
              cancel: vi.fn().mockResolvedValue(undefined)
            })
          }
        } as unknown as Response;
      })());

    for (const imageUrl of [
      "https://images.test/declared-too-large.jpg",
      "https://images.test/streamed-too-large.png"
    ]) {
      await expect(
        sendOffscreenMessage(segmentRequest(imageUrl))
      ).resolves.toEqual({
        ok: false,
        error: {
          code: "LOCAL_SEGMENT_SOURCE_TOO_LARGE",
          message: "Source image exceeds the 12 MiB local limit."
        }
      });
    }

    expect(digestMock).not.toHaveBeenCalled();
    expect(adapters.decodeImageBlob).not.toHaveBeenCalled();
    expect(sessionCreateMock).not.toHaveBeenCalled();
  });
});

describe("offscreen work serialization and reuse", () => {
  it("serializes model work through one queue", async () => {
    const firstRunGate = new EventEmitter();
    const firstRunReleased = once(firstRunGate, "release");
    const firstRunStarted = once(firstRunGate, "start");
    let activeRuns = 0;
    let maximumActiveRuns = 0;
    const runOrder: string[] = [];
    adapters.runLocalSegmentation.mockImplementation(
      async (_session: unknown, decoded: DecodedRgbImage) => {
        const label = decodedLabels.get(decoded) ?? "unknown";
        activeRuns += 1;
        maximumActiveRuns = Math.max(maximumActiveRuns, activeRuns);
        runOrder.push(`start:${label}`);
        if (label === "https://images.test/first.jpg") {
          firstRunGate.emit("start");
          await firstRunReleased;
        }
        runOrder.push(`finish:${label}`);
        activeRuns -= 1;
        return makeRun(label);
      }
    );

    const first = sendOffscreenMessage(segmentRequest("first"));
    const second = sendOffscreenMessage(segmentRequest("second"));
    await firstRunStarted;

    expect(adapters.runLocalSegmentation).toHaveBeenCalledTimes(1);
    expect(runOrder).toEqual(["start:https://images.test/first.jpg"]);
    firstRunGate.emit("release");

    await expect(Promise.all([first, second])).resolves.toEqual([
      {
        ok: true,
        segmentation: makeSegmentation(
          "segmentation-1",
          makeRun("https://images.test/first.jpg")
        )
      },
      {
        ok: true,
        segmentation: makeSegmentation(
          "segmentation-2",
          makeRun("https://images.test/second.jpg")
        )
      }
    ]);
    expect(maximumActiveRuns).toBe(1);
    expect(runOrder).toEqual([
      "start:https://images.test/first.jpg",
      "finish:https://images.test/first.jpg",
      "start:https://images.test/second.jpg",
      "finish:https://images.test/second.jpg"
    ]);
  });

  it("keeps cutout work behind an in-flight inference", async () => {
    await sendOffscreenMessage(segmentRequest("existing"));
    adapters.runLocalSegmentation.mockClear();
    adapters.createLocalCutout.mockClear();

    const inferenceGate = new EventEmitter();
    const inferenceReleased = once(inferenceGate, "release");
    const inferenceStarted = once(inferenceGate, "start");
    adapters.runLocalSegmentation.mockImplementationOnce(async () => {
      inferenceGate.emit("start");
      await inferenceReleased;
      return makeRun("https://images.test/slow.jpg");
    });

    const inference = sendOffscreenMessage(segmentRequest("slow"));
    const cutout = sendOffscreenMessage(cutoutRequest("segmentation-1"));
    await inferenceStarted;

    expect(adapters.runLocalSegmentation).toHaveBeenCalledTimes(1);
    expect(adapters.createLocalCutout).not.toHaveBeenCalled();
    inferenceGate.emit("release");

    await expect(inference).resolves.toMatchObject({ ok: true });
    await expect(cutout).resolves.toMatchObject({ ok: true });
    expect(adapters.createLocalCutout).toHaveBeenCalledTimes(1);
  });

  it("serves a live URL from cache without another fetch, hash, decode, or inference", async () => {
    const first = await sendOffscreenMessage(segmentRequest("same-url"));
    const second = await sendOffscreenMessage(segmentRequest("same-url"));

    expect(second).toEqual(first);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(digestMock).toHaveBeenCalledTimes(1);
    expect(adapters.decodeImageBlob).toHaveBeenCalledTimes(1);
    expect(adapters.runLocalSegmentation).toHaveBeenCalledTimes(1);
  });

  it("aliases a different URL with the same hash without decoding or inference again", async () => {
    digestMock.mockResolvedValue(new Uint8Array(32).fill(7).buffer);
    const first = await sendOffscreenMessage(segmentRequest("first-hash-url"));
    const second = await sendOffscreenMessage(segmentRequest("second-hash-url"));

    expect(first).toEqual({
      ok: true,
      segmentation: makeSegmentation(
        "segmentation-1",
        makeRun("https://images.test/first-hash-url.jpg")
      )
    });
    expect(second).toEqual(first);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(digestMock).toHaveBeenCalledTimes(2);
    expect(adapters.decodeImageBlob).toHaveBeenCalledTimes(1);
    expect(sessionCreateMock).toHaveBeenCalledTimes(1);
    expect(adapters.runLocalSegmentation).toHaveBeenCalledTimes(1);
  });

  it("bounds URL aliases while retaining the shared live hash record", async () => {
    digestMock.mockResolvedValue(new Uint8Array(32).fill(9).buffer);
    await sendOffscreenMessage(segmentRequest("alias-one"));
    await sendOffscreenMessage(segmentRequest("alias-two"));
    await sendOffscreenMessage(segmentRequest("alias-three"));

    await sendOffscreenMessage(segmentRequest("alias-two"));
    expect(fetchMock).toHaveBeenCalledTimes(3);

    await sendOffscreenMessage(segmentRequest("alias-one"));
    expect(fetchMock).toHaveBeenCalledTimes(4);
    expect(digestMock).toHaveBeenCalledTimes(4);
    expect(adapters.decodeImageBlob).toHaveBeenCalledTimes(1);
    expect(adapters.runLocalSegmentation).toHaveBeenCalledTimes(1);
  });

  it("evicts the least-recently-used record and releases its decoded pixels", async () => {
    await sendOffscreenMessage(segmentRequest("a"));
    await sendOffscreenMessage(segmentRequest("b"));
    const firstSource = adapters.runLocalSegmentation.mock.calls[0]?.[1] as DecodedRgbImage;
    const secondSource = adapters.runLocalSegmentation.mock.calls[1]?.[1] as DecodedRgbImage;
    await sendOffscreenMessage(segmentRequest("a"));
    await sendOffscreenMessage(segmentRequest("c"));
    const thirdSource = adapters.runLocalSegmentation.mock.calls[2]?.[1] as DecodedRgbImage;

    await expect(
      sendOffscreenMessage(cutoutRequest("segmentation-2"))
    ).resolves.toMatchObject({
      ok: false,
      error: { code: "LOCAL_SEGMENT_EXPIRED" }
    });
    await expect(
      sendOffscreenMessage(cutoutRequest("segmentation-1"))
    ).resolves.toMatchObject({ ok: true });
    await expect(
      sendOffscreenMessage(cutoutRequest("segmentation-3"))
    ).resolves.toMatchObject({ ok: true });
    expect(firstSource.rgb).toHaveLength(10 * 8 * 3);
    expect(secondSource.rgb).toHaveLength(0);
    expect(thirdSource.rgb).toHaveLength(10 * 8 * 3);
  });
});

describe("offscreen lifetime and lookup", () => {
  it("expires a record at exactly five minutes", async () => {
    await sendOffscreenMessage(segmentRequest("ttl"));
    const expiredSource = adapters.runLocalSegmentation.mock.calls[0]?.[1] as DecodedRgbImage;
    vi.setSystemTime(LOCAL_SEGMENT_TTL_MS);

    await expect(
      sendOffscreenMessage(cutoutRequest("segmentation-1"))
    ).resolves.toEqual({
      ok: false,
      error: {
        code: "LOCAL_SEGMENT_EXPIRED",
        message: "The local segmentation has expired."
      }
    });
    expect(expiredSource.rgb).toHaveLength(0);
  });

  it("expires records at five minutes but retains the ready session for 30 idle minutes", async () => {
    await sendOffscreenMessage(segmentRequest("idle"));
    const retainedSource = adapters.runLocalSegmentation.mock.calls[0]?.[1] as DecodedRgbImage;
    expect(LOCAL_SEGMENT_TTL_MS).toBe(5 * 60 * 1_000);
    expect(OFFSCREEN_IDLE_MS).toBe(30 * 60 * 1_000);

    await vi.advanceTimersByTimeAsync(LOCAL_SEGMENT_TTL_MS);

    expect(retainedSource.rgb).toHaveLength(0);
    expect(backgroundSendMessageMock).not.toHaveBeenCalled();
    await expect(
      sendOffscreenMessage({
        target: OFFSCREEN_TARGET,
        type: "LOCAL_GET_MODEL_STATUS"
      })
    ).resolves.toEqual({ ok: true, status: "ready" });

    await vi.advanceTimersByTimeAsync(
      OFFSCREEN_IDLE_MS - LOCAL_SEGMENT_TTL_MS - 1
    );
    expect(backgroundSendMessageMock).not.toHaveBeenCalled();

    await expect(
      sendOffscreenMessage({
        target: OFFSCREEN_TARGET,
        type: "LOCAL_GET_MODEL_STATUS"
      })
    ).resolves.toEqual({ ok: true, status: "ready" });
    await vi.advanceTimersByTimeAsync(1);
    expect(backgroundSendMessageMock).toHaveBeenCalledTimes(1);
    expect(backgroundSendMessageMock).toHaveBeenCalledWith({
      target: BACKGROUND_TARGET,
      type: "LOCAL_OFFSCREEN_IDLE"
    });
  });

  it("does not signal idle while queued work is still in flight", async () => {
    await sendOffscreenMessage(segmentRequest("idle-base"));

    const activeRun = new EventEmitter();
    adapters.runLocalSegmentation.mockReturnValueOnce(
      once(activeRun, "run").then(([run]) => run as LocalSegmentationRun)
    );
    const active = sendOffscreenMessage(segmentRequest("active"));
    await flushMicrotasks();

    await vi.advanceTimersByTimeAsync(OFFSCREEN_IDLE_MS);
    expect(backgroundSendMessageMock).not.toHaveBeenCalled();
    activeRun.emit("run", makeRun("https://images.test/active.jpg"));
    await expect(active).resolves.toMatchObject({ ok: true });

    await vi.advanceTimersByTimeAsync(OFFSCREEN_IDLE_MS);
    expect(backgroundSendMessageMock).toHaveBeenCalledTimes(1);
    expect(backgroundSendMessageMock).toHaveBeenCalledWith({
      target: BACKGROUND_TARGET,
      type: "LOCAL_OFFSCREEN_IDLE"
    });
  });

  it("reuses one decoded source for inference and every cutout without decoding again", async () => {
    await sendOffscreenMessage(segmentRequest("lookup"));
    const retainedSource = adapters.runLocalSegmentation.mock.calls[0]?.[1] as DecodedRgbImage;

    await expect(
      sendOffscreenMessage(cutoutRequest(" ", " "))
    ).resolves.toMatchObject({
      ok: false,
      error: { code: "LOCAL_INVALID_REQUEST" }
    });
    await expect(
      sendOffscreenMessage(cutoutRequest("missing"))
    ).resolves.toMatchObject({
      ok: false,
      error: { code: "LOCAL_SEGMENT_EXPIRED" }
    });
    await expect(
      sendOffscreenMessage(cutoutRequest("segmentation-1", "missing"))
    ).resolves.toMatchObject({
      ok: false,
      error: { code: "LOCAL_SEGMENT_EXPIRED" }
    });

    const expectedCutout = makeCutout("https://images.test/lookup.jpg");
    await expect(
      sendOffscreenMessage(cutoutRequest("segmentation-1"))
    ).resolves.toEqual({ ok: true, cutout: expectedCutout });
    await expect(
      sendOffscreenMessage(cutoutRequest("segmentation-1"))
    ).resolves.toEqual({ ok: true, cutout: expectedCutout });

    expect(adapters.decodeImageBlob).toHaveBeenCalledTimes(1);
    expect(adapters.runLocalSegmentation).toHaveBeenCalledWith(
      session,
      retainedSource,
      expect.any(Function)
    );
    expect(adapters.createLocalCutout).toHaveBeenCalledTimes(2);
    expect(adapters.createLocalCutout).toHaveBeenCalledWith(
      retainedSource,
      10,
      8,
      makeRun("https://images.test/lookup.jpg").segments[0],
      Uint8Array.of(1, 0, 1)
    );
  });
});

describe("offscreen model providers, prewarm, and failures", () => {
  it("transitions idle to loading to ready while prewarm performs no source work", async () => {
    await expect(
      sendOffscreenMessage({
        target: OFFSCREEN_TARGET,
        type: "LOCAL_GET_MODEL_STATUS"
      })
    ).resolves.toEqual({ ok: true, status: "idle" });
    expect(sessionCreateMock).not.toHaveBeenCalled();

    const initialization = new EventEmitter();
    sessionCreateMock.mockReturnValueOnce(
      once(initialization, "session").then(([created]) => created as typeof session)
    );
    const warm = sendOffscreenMessage({
      target: OFFSCREEN_TARGET,
      type: "LOCAL_PREWARM"
    });
    await flushMicrotasks();

    await expect(
      sendOffscreenMessage({
        target: OFFSCREEN_TARGET,
        type: "LOCAL_GET_MODEL_STATUS"
      })
    ).resolves.toEqual({ ok: true, status: "loading" });
    expect(fetchMock).not.toHaveBeenCalled();
    expect(adapters.decodeImageBlob).not.toHaveBeenCalled();

    initialization.emit("session", session);
    await expect(warm).resolves.toEqual({ ok: true });
    await expect(
      sendOffscreenMessage({
        target: OFFSCREEN_TARGET,
        type: "LOCAL_GET_MODEL_STATUS"
      })
    ).resolves.toEqual({ ok: true, status: "ready" });
    expect(sessionCreateMock).toHaveBeenCalledWith(
      EXPECTED_MODEL_URL,
      { executionProviders: ["wasm"] }
    );
    expect(wasmEnvironment.numThreads).toBe(1);
  });

  it("deduplicates concurrent prewarm and segmentation through one session promise", async () => {
    const initialization = new EventEmitter();
    sessionCreateMock.mockReturnValueOnce(
      once(initialization, "session").then(([created]) => created as typeof session)
    );

    const firstWarm = sendOffscreenMessage({
      target: OFFSCREEN_TARGET,
      type: "LOCAL_PREWARM"
    });
    const secondWarm = sendOffscreenMessage({
      target: OFFSCREEN_TARGET,
      type: "LOCAL_PREWARM"
    });
    const scan = sendOffscreenMessage(segmentRequest("after-warm"));
    await flushMicrotasks();

    expect(sessionCreateMock).toHaveBeenCalledTimes(1);
    expect(fetchMock).not.toHaveBeenCalled();

    initialization.emit("session", session);
    await expect(Promise.all([firstWarm, secondWarm])).resolves.toEqual([
      { ok: true },
      { ok: true }
    ]);
    await expect(scan).resolves.toMatchObject({ ok: true });
    expect(sessionCreateMock).toHaveBeenCalledTimes(1);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("selects WebGPU graph capture first and reuses the selected session", async () => {
    vi.stubGlobal("navigator", {
      hardwareConcurrency: 8,
      gpu: { requestAdapter: vi.fn() }
    });

    await expect(
      sendOffscreenMessage({
        target: OFFSCREEN_TARGET,
        type: "LOCAL_PREWARM"
      })
    ).resolves.toEqual({ ok: true });
    await expect(
      sendOffscreenMessage({
        target: OFFSCREEN_TARGET,
        type: "LOCAL_PREWARM"
      })
    ).resolves.toEqual({ ok: true });
    await expect(
      sendOffscreenMessage(segmentRequest("webgpu"))
    ).resolves.toMatchObject({ ok: true });

    expect(sessionCreateMock).toHaveBeenCalledTimes(1);
    expect(sessionCreateMock).toHaveBeenCalledWith(
      EXPECTED_MODEL_URL,
      {
        executionProviders: ["webgpu"]
      }
    );
  });

  it.each([
    [2, 2],
    [6, 3],
    [12, 4]
  ] as const)(
    "selects %i-core hardware as %i bounded WASM threads when isolation permits",
    async (hardwareConcurrency, expectedThreads) => {
      vi.stubGlobal("navigator", { hardwareConcurrency });
      vi.stubGlobal("crossOriginIsolated", true);
      vi.stubGlobal("SharedArrayBuffer", class MockSharedArrayBuffer {});

      await expect(
        sendOffscreenMessage({
          target: OFFSCREEN_TARGET,
          type: "LOCAL_PREWARM"
        })
      ).resolves.toEqual({ ok: true });

      expect(sessionCreateMock).toHaveBeenCalledTimes(1);
      expect(sessionCreateMock).toHaveBeenCalledWith(
        EXPECTED_MODEL_URL,
        { executionProviders: ["wasm"] }
      );
      expect(wasmEnvironment.numThreads).toBe(expectedThreads);
    }
  );

  it("falls back from failed WebGPU sessions to threaded WASM", async () => {
    vi.stubGlobal("navigator", {
      hardwareConcurrency: 6,
      gpu: { requestAdapter: vi.fn() }
    });
    vi.stubGlobal("crossOriginIsolated", true);
    vi.stubGlobal("SharedArrayBuffer", class MockSharedArrayBuffer {});
    sessionCreateMock
      .mockRejectedValueOnce(new Error("WebGPU failed"))
      .mockResolvedValueOnce(session);

    await expect(
      sendOffscreenMessage({
        target: OFFSCREEN_TARGET,
        type: "LOCAL_PREWARM"
      })
    ).resolves.toEqual({ ok: true });

    expect(sessionCreateMock).toHaveBeenCalledTimes(2);
    expect(sessionCreateMock).toHaveBeenNthCalledWith(
      2,
      EXPECTED_MODEL_URL,
      { executionProviders: ["wasm"] }
    );
    expect(wasmEnvironment.numThreads).toBe(3);
  });

  it("falls back from failed threaded WASM to one-thread WASM", async () => {
    vi.stubGlobal("navigator", { hardwareConcurrency: 16 });
    vi.stubGlobal("crossOriginIsolated", true);
    vi.stubGlobal("SharedArrayBuffer", class MockSharedArrayBuffer {});
    const configuredThreads: Array<number | undefined> = [];
    sessionCreateMock.mockImplementation(async () => {
      configuredThreads.push(wasmEnvironment.numThreads);
      if (configuredThreads.length === 1) {
        throw new Error("threaded WASM failed");
      }
      return session;
    });

    await expect(
      sendOffscreenMessage({
        target: OFFSCREEN_TARGET,
        type: "LOCAL_PREWARM"
      })
    ).resolves.toEqual({ ok: true });

    expect(sessionCreateMock).toHaveBeenCalledTimes(2);
    expect(configuredThreads).toEqual([4, 1]);
    expect(sessionCreateMock).toHaveBeenNthCalledWith(
      2,
      EXPECTED_MODEL_URL,
      { executionProviders: ["wasm"] }
    );
  });

  it("retains a final initialization failure instead of retrying providers", async () => {
    sessionCreateMock.mockRejectedValue(new Error("WASM unavailable"));

    await expect(
      sendOffscreenMessage({
        target: OFFSCREEN_TARGET,
        type: "LOCAL_PREWARM"
      })
    ).resolves.toEqual({
      ok: false,
      error: {
        code: "LOCAL_SEGMENT_MODEL_INIT_FAILED",
        message: "Failed to initialize the local clothing model."
      }
    });
    await expect(
      sendOffscreenMessage(segmentRequest("failed-session"))
    ).resolves.toEqual({
      ok: false,
      error: {
        code: "LOCAL_SEGMENT_MODEL_INIT_FAILED",
        message: "Failed to initialize the local clothing model."
      }
    });
    await expect(
      sendOffscreenMessage({
        target: OFFSCREEN_TARGET,
        type: "LOCAL_GET_MODEL_STATUS"
      })
    ).resolves.toEqual({ ok: true, status: "error" });
    expect(sessionCreateMock).toHaveBeenCalledTimes(1);
  });

  it.each([
    [
      new adapters.MockLocalSegmentationError(
        "LOCAL_SEGMENT_DECODE_FAILED",
        "Cannot decode fixture."
      ),
      "LOCAL_SEGMENT_DECODE_FAILED",
      "Cannot decode fixture."
    ],
    [
      new Error("unexpected adapter failure"),
      "LOCAL_SEGMENT_INFERENCE_FAILED",
      "Local clothing model inference failed."
    ]
  ] as const)(
    "serializes adapter errors as declared runtime failures",
    async (thrown, code, message) => {
      adapters.runLocalSegmentation.mockRejectedValueOnce(thrown);

      await expect(
        sendOffscreenMessage(segmentRequest(`error-${code}`))
      ).resolves.toEqual({ ok: false, error: { code, message } });
    }
  );

  it("serializes unsupported operations and ignores messages for other targets", async () => {
    await expect(
      sendOffscreenMessage({ target: OFFSCREEN_TARGET, type: "UNKNOWN" })
    ).resolves.toMatchObject({
      ok: false,
      error: { code: "LOCAL_INVALID_REQUEST" }
    });

    if (!messageListener) throw new Error("Offscreen listener was not registered.");
    const sender: chrome.runtime.MessageSender = {};
    expect(
      messageListener(
        { target: BACKGROUND_TARGET, type: "LOCAL_SEGMENT_IMAGE" },
        sender,
        vi.fn()
      )
    ).toBeUndefined();
  });
});

describe("offscreen runtime response limits", () => {
  it("serializes an oversized segmentation response", async () => {
    adapters.assertRuntimeResultSize.mockImplementation((value: unknown) => {
      if (value && typeof value === "object" && "segmentation" in value) {
        throw sizeFailure("Segmentation response is too large.");
      }
    });

    await expect(
      sendOffscreenMessage(segmentRequest("large-segmentation"))
    ).resolves.toEqual({
      ok: false,
      error: {
        code: "LOCAL_SEGMENT_RESULT_TOO_LARGE",
        message: "Segmentation response is too large."
      }
    });
  });

  it("serializes an oversized cutout response", async () => {
    await sendOffscreenMessage(segmentRequest("large-cutout"));
    adapters.assertRuntimeResultSize.mockImplementation((value: unknown) => {
      if (value && typeof value === "object" && "cutout" in value) {
        throw sizeFailure("Cutout response is too large.");
      }
    });

    await expect(
      sendOffscreenMessage(cutoutRequest("segmentation-1"))
    ).resolves.toEqual({
      ok: false,
      error: {
        code: "LOCAL_SEGMENT_RESULT_TOO_LARGE",
        message: "Cutout response is too large."
      }
    });
  });
});
