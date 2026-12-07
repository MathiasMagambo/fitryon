import { Buffer } from "node:buffer";
import { inflateSync } from "node:zlib";

import { afterEach, beforeEach, describe, expect, it, vi, type Mock } from "vitest";

import {
  createLocalCutout,
  createOriginalImage,
  decodeImageBlob
} from "./local-segmentation";
import type { LocalClothingSegment } from "./local-types";
import { MAX_IMAGE_BYTES } from "./constants";

let canvasContextMock: {
  drawImage: Mock;
  getImageData: Mock;
  putImageData: Mock;
};
let convertToBlobMock: Mock;

beforeEach(() => {
  canvasContextMock = {
    drawImage: vi.fn(),
    getImageData: vi.fn(),
    putImageData: vi.fn()
  };
  convertToBlobMock = vi.fn();

  vi.stubGlobal(
    "OffscreenCanvas",
    class MockOffscreenCanvas {
      readonly width: number;
      readonly height: number;

      constructor(width: number, height: number) {
        this.width = width;
        this.height = height;
      }

      getContext() {
        return canvasContextMock;
      }

      convertToBlob(options?: ImageEncodeOptions) {
        return convertToBlobMock(options);
      }
    }
  );
  vi.stubGlobal(
    "ImageData",
    class MockImageData {
      readonly data: Uint8ClampedArray;
      readonly width: number;
      readonly height: number;

      constructor(data: Uint8ClampedArray, width: number, height: number) {
        this.data = data;
        this.width = width;
        this.height = height;
      }
    }
  );
  vi.stubGlobal("btoa", (value: string) =>
    Buffer.from(value, "binary").toString("base64")
  );
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("decoded source image reuse", () => {
  it("decodes a source Blob once into retained RGB pixels and releases the bitmap", async () => {
    const close = vi.fn();
    const bitmap = { width: 2, height: 1, close };
    const createImageBitmapMock = vi.fn().mockResolvedValue(bitmap);
    vi.stubGlobal("createImageBitmap", createImageBitmapMock);
    canvasContextMock.getImageData.mockReturnValue({
      data: Uint8ClampedArray.of(10, 20, 30, 255, 40, 50, 60, 128)
    });
    const blob = new Blob([Uint8Array.of(1, 2, 3)], { type: "image/png" });

    await expect(decodeImageBlob(blob)).resolves.toEqual({
      width: 2,
      height: 1,
      rgb: Uint8Array.of(10, 20, 30, 40, 50, 60)
    });

    expect(createImageBitmapMock).toHaveBeenCalledTimes(1);
    expect(createImageBitmapMock).toHaveBeenCalledWith(blob, {
      imageOrientation: "from-image",
      premultiplyAlpha: "none",
      colorSpaceConversion: "default"
    });
    expect(canvasContextMock.drawImage).toHaveBeenCalledWith(bitmap, 0, 0);
    expect(close).toHaveBeenCalledTimes(1);
  });

  it("creates a masked garment cutout directly from retained RGB pixels", async () => {
    const createImageBitmapMock = vi.fn();
    const fetchMock = vi.fn();
    vi.stubGlobal("createImageBitmap", createImageBitmapMock);
    vi.stubGlobal("fetch", fetchMock);
    convertToBlobMock.mockResolvedValue(
      new Blob([Uint8Array.of(1, 2, 3)], { type: "image/png" })
    );
    const decoded = {
      width: 2,
      height: 1,
      rgb: Uint8Array.of(10, 20, 30, 40, 50, 60)
    };
    const segment: LocalClothingSegment = {
      id: "seg_shirt",
      className: "shirt",
      confidence: 0.9,
      bbox: [0, 0, 2, 1],
      detectionSource: "yolo",
      maskDataUrl: "data:image/png;base64,mask"
    };

    await expect(
      createLocalCutout(
        decoded,
        2,
        1,
        segment,
        Uint8Array.of(255, 0),
        new Date("2026-01-02T03:04:05.000Z")
      )
    ).resolves.toEqual({
      dataUrl: "data:image/png;base64,AQID",
      width: 2,
      height: 1,
      filename: "fitryon-cutout_shirt_2026-01-02_03-04-05.png"
    });

    expect(createImageBitmapMock).not.toHaveBeenCalled();
    expect(fetchMock).not.toHaveBeenCalled();
    expect(canvasContextMock.putImageData).toHaveBeenCalledTimes(1);
    expect(convertToBlobMock).toHaveBeenCalledWith({ type: "image/png" });
    expect(canvasContextMock.putImageData.mock.calls[0][0].data).toEqual(
      Uint8ClampedArray.of(10, 20, 30, 255, 40, 50, 60, 0)
    );
  });
});

describe("original image export", () => {
  it("preserves a transparent PNG byte-for-byte without flattening alpha", async () => {
    const bytes = Buffer.from(
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNgYAAAAAMAASsJTYQAAAAASUVORK5CYII=",
      "base64"
    );
    const result = await createOriginalImage(new Blob([bytes], { type: "image/png" }), 1, 1);
    const exported = Buffer.from(result.dataUrl.split(",")[1], "base64");
    expect(exported).toEqual(bytes);
    // PNG grayscale+alpha scanline: filter, gray, alpha (fully transparent).
    expect(inflateSync(exported.subarray(41, 52))).toEqual(Buffer.from([0, 0, 0]));
    expect(result.dataUrl).toMatch(/^data:image\/png;base64,/);
    expect(result.filename).toMatch(/^fitryon-original_.*\.png$/);
    expect(result.width).toBe(1);
    expect(result.height).toBe(1);
    expect(convertToBlobMock).not.toHaveBeenCalled();
  });

  it.each([
    ["image/jpeg", "jpg"],
    ["image/webp", "webp"],
    ["image/avif", "avif"],
    ["image/svg+xml", "svg"]
  ])("preserves %s bytes and uses a matching .%s extension", async (mime, extension) => {
    const bytes = Uint8Array.of(0, 127, 128, 255);
    const result = await createOriginalImage(new Blob([bytes], { type: mime }), 2, 3);
    expect(result.dataUrl).toBe(`data:${mime};base64,AH+A/w==`);
    expect(result.filename).toMatch(new RegExp(`^fitryon-original_.*\\.${extension}$`));
  });

  it("rejects original bytes above the existing compressed-image limit", async () => {
    await expect(createOriginalImage(
      new Blob([new Uint8Array(MAX_IMAGE_BYTES + 1)], { type: "image/png" }),
      1,
      1
    )).rejects.toMatchObject({ code: "LOCAL_SEGMENT_SOURCE_TOO_LARGE" });
  });

  it("never materializes the no-detection signal as an opaque cutout", async () => {
    await expect(createLocalCutout(
      { width: 1, height: 1, rgb: Uint8Array.of(10, 20, 30) },
      1,
      1,
      {
        id: "seg_1",
        className: "full_image_fallback",
        confidence: null,
        bbox: [0, 0, 1, 1],
        detectionSource: "full_image_fallback",
        maskDataUrl: null
      },
      null
    )).rejects.toMatchObject({ code: "LOCAL_INVALID_REQUEST" });
    expect(convertToBlobMock).not.toHaveBeenCalled();
  });
});
