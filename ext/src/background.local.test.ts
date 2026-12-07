import { EventEmitter, once } from "node:events";

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { OFFSCREEN_TARGET } from "./shared/constants";
import type { LocalSegmentation } from "./shared/local-types";

vi.mock("url:~src/offscreen.html", () => ({ default: "offscreen.html" }));

type RuntimeMessageListener = Parameters<
  typeof chrome.runtime.onMessage.addListener
>[0];

const segmentation: LocalSegmentation = {
  segmentationId: "segmentation-1",
  imageWidth: 20,
  imageHeight: 10,
  segments: [
    {
      id: "seg_1",
      className: "full_image_fallback",
      confidence: null,
      bbox: [0, 0, 20, 10],
      detectionSource: "full_image_fallback",
      maskDataUrl: null
    }
  ]
};

let messageListener: RuntimeMessageListener | undefined;
let fetchMock = vi.fn();
let digestMock = vi.fn();
let sendMessageMock = vi.fn();
let getContextsMock = vi.fn();
let createDocumentMock = vi.fn();
let closeDocumentMock = vi.fn();


async function sendBackgroundMessage(message: unknown) {
  if (!messageListener) throw new Error("Background listener was not registered.");
  let didRespond = false;
  let responseValue: unknown;
  const sender: chrome.runtime.MessageSender = { id: "test-extension-id" };
  const keepsChannelOpen = messageListener(message, sender, (response) => {
    responseValue = response;
    didRespond = true;
  });
  expect(keepsChannelOpen).toBe(true);
  await vi.waitFor(() => {
    expect(didRespond).toBe(true);
  });
  return responseValue;
}

beforeEach(async () => {
  vi.resetModules();
  fetchMock = vi.fn();
  digestMock = vi
    .fn()
    .mockResolvedValue(Uint8Array.from({ length: 32 }, (_, index) => index).buffer);
  sendMessageMock = vi
    .fn()
    .mockResolvedValue({ ok: true, segmentation });
  getContextsMock = vi.fn().mockResolvedValue([]);
  createDocumentMock = vi.fn().mockResolvedValue(undefined);
  closeDocumentMock = vi.fn().mockResolvedValue(undefined);
  messageListener = undefined;

  vi.stubGlobal("fetch", fetchMock);
  vi.stubGlobal("crypto", { subtle: { digest: digestMock } });
  vi.stubGlobal("chrome", {
    runtime: {
      id: "test-extension-id",
      getURL: (path: string) => `chrome-extension://test/${path}`,
      getContexts: getContextsMock,
      sendMessage: sendMessageMock,
      lastError: undefined,
      onInstalled: { addListener: vi.fn() },
      onStartup: { addListener: vi.fn() },
      onMessage: {
        addListener: vi.fn((listener: RuntimeMessageListener) => {
          messageListener = listener;
        })
      }
    },
    offscreen: {
      createDocument: createDocumentMock,
      closeDocument: closeDocumentMock
    },
    contextMenus: {
      removeAll: vi.fn(),
      create: vi.fn(),
      onClicked: { addListener: vi.fn() }
    },
    tabs: { sendMessage: vi.fn().mockResolvedValue(undefined) }
  });

  // The service-worker module is intentionally reloaded to isolate its module state.
  await import("./background");
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("background local image routing", () => {
  it("rejects a missing image URL before offscreen creation", async () => {
    const result = await sendBackgroundMessage({
      type: "GET_SEGMENTS",
      clothingImageUrl: "   "
    });

    expect(result).toEqual({
      ok: false,
      error: {
        code: "LOCAL_INVALID_REQUEST",
        message: "A clothing image URL is required."
      }
    });
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("ignores runtime messages from a different extension ID", () => {
    if (!messageListener) throw new Error("Background listener was not registered.");
    const sendResponse = vi.fn();
    const handled = messageListener(
      { type: "GET_LOCAL_MODEL_STATUS" },
      { id: "other-extension-id" },
      sendResponse
    );
    expect(handled).toBe(false);
    expect(sendResponse).not.toHaveBeenCalled();
    expect(sendMessageMock).not.toHaveBeenCalled();
    expect(createDocumentMock).not.toHaveBeenCalled();
  });

  it("routes URL metadata without fetching, hashing, or base64 transport", async () => {
    const imageUrl = "https://images.test/original.jpg?size=large";

    await expect(
      sendBackgroundMessage({
        type: "GET_SEGMENTS",
        clothingImageUrl: `  ${imageUrl}  `
      })
    ).resolves.toEqual({ ok: true, segmentation });

    expect(fetchMock).not.toHaveBeenCalled();
    expect(digestMock).not.toHaveBeenCalled();
    expect(sendMessageMock).toHaveBeenCalledTimes(1);
    expect(sendMessageMock).toHaveBeenCalledWith({
      target: OFFSCREEN_TARGET,
      type: "LOCAL_SEGMENT_IMAGE",
      imageUrl
    });
    const offscreenMessage = sendMessageMock.mock.calls[0]?.[0];
    expect(offscreenMessage).not.toHaveProperty("imageDataUrl");
    expect(offscreenMessage).not.toHaveProperty("sourceHash");
  });

  it("forwards each URL request so offscreen owns bounded URL/hash caching", async () => {
    const imageUrl = "https://images.test/repeated.jpg";

    await expect(
      Promise.all([
        sendBackgroundMessage({
          type: "GET_SEGMENTS",
          clothingImageUrl: imageUrl
        }),
        sendBackgroundMessage({
          type: "GET_SEGMENTS",
          clothingImageUrl: imageUrl
        })
      ])
    ).resolves.toEqual([
      { ok: true, segmentation },
      { ok: true, segmentation }
    ]);

    expect(fetchMock).not.toHaveBeenCalled();
    expect(digestMock).not.toHaveBeenCalled();
    expect(sendMessageMock).toHaveBeenCalledTimes(2);
    expect(sendMessageMock).toHaveBeenNthCalledWith(1, {
      target: OFFSCREEN_TARGET,
      type: "LOCAL_SEGMENT_IMAGE",
      imageUrl
    });
    expect(sendMessageMock).toHaveBeenNthCalledWith(2, {
      target: OFFSCREEN_TARGET,
      type: "LOCAL_SEGMENT_IMAGE",
      imageUrl
    });
  });
});

describe("background original image validation", () => {
  it.each([undefined, null, 123, "   "])("rejects invalid segmentation ID %s before creating a worker", async (segmentationId) => {
    await expect(sendBackgroundMessage({
      type: "GET_ORIGINAL_IMAGE",
      segmentationId
    })).resolves.toMatchObject({
      ok: false,
      error: { code: "LOCAL_INVALID_REQUEST" }
    });
    expect(createDocumentMock).not.toHaveBeenCalled();
  });

  it.each([
    { dataUrl: "data:image/png;base64,AQID", width: 0, height: 1, filename: "original.png" },
    { dataUrl: "data:image/png;base64,AQID", width: 1, height: 1.5, filename: "original.png" },
    { dataUrl: null, width: 1, height: 1, filename: "original.png" },
    { cutout: { dataUrl: "data:image/png;base64,AQID", width: 1, height: 1, filename: "cutout.png" } }
  ])("rejects malformed original image responses", async (original) => {
    sendMessageMock.mockResolvedValue({ ok: true, original });
    await expect(sendBackgroundMessage({
      type: "GET_ORIGINAL_IMAGE",
      segmentationId: "segmentation-1"
    })).resolves.toMatchObject({
      ok: false,
      error: { code: "LOCAL_SEGMENT_INFERENCE_FAILED" }
    });
  });
});

describe("background offscreen coordination", () => {
  it("reports idle status without creating an offscreen document", async () => {
    getContextsMock.mockResolvedValue([]);

    await expect(
      sendBackgroundMessage({ type: "GET_LOCAL_MODEL_STATUS" })
    ).resolves.toEqual({ ok: true, status: "idle" });

    expect(createDocumentMock).not.toHaveBeenCalled();
    expect(sendMessageMock).not.toHaveBeenCalled();
  });

  it("deduplicates concurrent prewarm intent through one offscreen request", async () => {
    const warmResponse = new EventEmitter();
    sendMessageMock.mockReturnValue(
      once(warmResponse, "response").then(([response]) => response)
    );

    const first = sendBackgroundMessage({ type: "PREWARM" });
    const second = sendBackgroundMessage({ type: "PREWARM" });
    await vi.waitFor(() => {
      expect(sendMessageMock).toHaveBeenCalledTimes(1);
    });

    expect(createDocumentMock).toHaveBeenCalledTimes(1);
    expect(sendMessageMock).toHaveBeenCalledWith({
      target: OFFSCREEN_TARGET,
      type: "LOCAL_PREWARM"
    });

    warmResponse.emit("response", { ok: true });
    await expect(Promise.all([first, second])).resolves.toEqual([
      { ok: true },
      { ok: true }
    ]);
  });

  it("queries an existing document directly without running the create path", async () => {
    getContextsMock.mockResolvedValue([{ contextType: "OFFSCREEN_DOCUMENT" }]);
    sendMessageMock.mockResolvedValue({ ok: true, status: "ready" });

    await expect(
      sendBackgroundMessage({ type: "GET_LOCAL_MODEL_STATUS" })
    ).resolves.toEqual({ ok: true, status: "ready" });

    expect(createDocumentMock).not.toHaveBeenCalled();
    expect(sendMessageMock).toHaveBeenCalledWith({
      target: OFFSCREEN_TARGET,
      type: "LOCAL_GET_MODEL_STATUS"
    });
  });

  it("returns idle when an existing status port closes without recreating it", async () => {
    getContextsMock.mockResolvedValue([{ contextType: "OFFSCREEN_DOCUMENT" }]);
    sendMessageMock.mockRejectedValue(new Error("Message port closed"));

    await expect(
      sendBackgroundMessage({ type: "GET_LOCAL_MODEL_STATUS" })
    ).resolves.toEqual({ ok: true, status: "idle" });

    expect(sendMessageMock).toHaveBeenCalledTimes(1);
    expect(createDocumentMock).not.toHaveBeenCalled();
  });

  it("recreates and returns the single retry result after an idle-port race", async () => {
    sendMessageMock
      .mockRejectedValueOnce(new Error("Receiving end does not exist"))
      .mockResolvedValueOnce({ ok: true, segmentation });

    await expect(
      sendBackgroundMessage({
        type: "GET_SEGMENTS",
        clothingImageUrl: "https://images.test/recovered-race.jpg"
      })
    ).resolves.toEqual({ ok: true, segmentation });

    expect(sendMessageMock).toHaveBeenCalledTimes(2);
    expect(createDocumentMock).toHaveBeenCalledTimes(2);
  });

  it("recreates once after an idle-port race and never attempts a third send", async () => {
    sendMessageMock
      .mockRejectedValueOnce(new Error("Receiving end does not exist"))
      .mockRejectedValueOnce(new Error("Message port closed"));

    const result = await sendBackgroundMessage({
      type: "GET_SEGMENTS",
      clothingImageUrl: "https://images.test/idle-race.jpg"
    });

    expect(result).toEqual({
      ok: false,
      error: {
        code: "LOCAL_SEGMENT_INFERENCE_FAILED",
        message: "Local clothing segmentation failed."
      }
    });
    expect(sendMessageMock).toHaveBeenCalledTimes(2);
    expect(createDocumentMock).toHaveBeenCalledTimes(2);
  });

  it.each([
    "LOCAL_SEGMENT_MODEL_INIT_FAILED",
    "LOCAL_SEGMENT_DECODE_FAILED"
  ] as const)("does not retry a returned %s operation error", async (code) => {
    sendMessageMock.mockResolvedValue({
      ok: false,
      error: { code, message: "declared failure" }
    });

    const result = await sendBackgroundMessage({
      type: "GET_SEGMENTS",
      clothingImageUrl: `https://images.test/${code}.jpg`
    });

    expect(result).toEqual({
      ok: false,
      error: { code, message: "declared failure" }
    });
    expect(sendMessageMock).toHaveBeenCalledTimes(1);
    expect(createDocumentMock).toHaveBeenCalledTimes(1);
    expect(closeDocumentMock).not.toHaveBeenCalled();
  });
});
