// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from "vitest";

import { computeVisiblePairs } from "./CutoutCard";
import {
  copyPngDataUrlToClipboard,
  dataUrlToPngBlob,
  normalizeStoredCutoutRecord,
  sanitizeHttpUrl
} from "./cutout-history";

const TINY_PNG_DATA_URL =
  "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO7+f9sAAAAASUVORK5CYII=";

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("cutout history helpers", () => {
  it("sanitizes only valid http and https URLs", () => {
    expect(sanitizeHttpUrl("  https://i.pinimg.com/736x/a.jpg  ")).toBe(
      "https://i.pinimg.com/736x/a.jpg"
    );
    expect(sanitizeHttpUrl("http://shop.example/item.png")).toBe(
      "http://shop.example/item.png"
    );
    expect(sanitizeHttpUrl("javascript:alert(1)")).toBeNull();
    expect(sanitizeHttpUrl("data:image/png;base64,AA==")).toBeNull();
    expect(sanitizeHttpUrl("")).toBeNull();
    expect(sanitizeHttpUrl(null)).toBeNull();
  });

  it("decodes a PNG data URL synchronously into a binary PNG Blob", async () => {
    const blob = dataUrlToPngBlob(TINY_PNG_DATA_URL);
    expect(blob).toBeInstanceOf(Blob);
    expect(blob.type).toBe("image/png");
    expect(blob.size).toBeGreaterThan(20);

    const bytes = new Uint8Array(await blob.arrayBuffer());
    // PNG magic signature: 89 50 4E 47 0D 0A 1A 0A
    expect([...bytes.slice(0, 8)]).toEqual([137, 80, 78, 71, 13, 10, 26, 10]);
  });

  it("writes a PNG ClipboardItem via navigator.clipboard.write", async () => {
    const write = vi.fn().mockResolvedValue(undefined);
    class FakeClipboardItem {
      constructor(public items: Record<string, Blob>) {}
    }

    vi.stubGlobal("ClipboardItem", FakeClipboardItem);
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { write }
    });

    await copyPngDataUrlToClipboard(TINY_PNG_DATA_URL);
    expect(write).toHaveBeenCalledTimes(1);
    const [clipboardItems] = write.mock.calls[0] as [FakeClipboardItem[]];
    expect(clipboardItems).toHaveLength(1);
    expect(clipboardItems[0].items["image/png"]).toBeInstanceOf(Blob);
    expect(clipboardItems[0].items["image/png"].type).toBe("image/png");
  });

  it("normalizes both grouped multi-item records and legacy single-blob records", () => {
    const blob = dataUrlToPngBlob(TINY_PNG_DATA_URL);
    const legacy = normalizeStoredCutoutRecord({
      id: "legacy-1",
      createdAt: "2026-12-07T14:59:00.000Z",
      createdAtMs: 1796655540000,
      className: "dress",
      width: 300,
      height: 500,
      filename: "fitryon-dress-cutout.png",
      originalImageUrl: "https://shop.example/a.jpg",
      sourcePageUrl: null,
      byteSize: blob.size,
      blob
    });
    expect(legacy?.items).toHaveLength(1);
    expect(legacy?.items[0].className).toBe("dress");

    const grouped = normalizeStoredCutoutRecord({
      id: "group-1",
      createdAt: "2026-12-07T15:15:00.000Z",
      createdAtMs: 1796656500000,
      originalImageUrl: "https://shop.example/b.jpg",
      sourcePageUrl: "https://shop.example/p/1",
      byteSize: blob.size * 2,
      items: [
        { id: "i1", className: "dress", width: 300, height: 500, filename: "dress.png", byteSize: blob.size, blob },
        { id: "i2", className: "top", width: 200, height: 220, filename: "top.png", byteSize: blob.size, blob }
      ]
    });
    expect(grouped?.items).toHaveLength(2);
    expect(grouped?.items.map((item) => item.className)).toEqual(["dress", "top"]);
    expect(grouped?.byteSize).toBe(blob.size * 2);
  });

  it("computes 2-at-a-time visible pair offsets for multi-garment carousels", () => {
    expect(computeVisiblePairs(1)).toEqual([0]);
    expect(computeVisiblePairs(2)).toEqual([0]);
    expect(computeVisiblePairs(3)).toEqual([0, 1]);
    expect(computeVisiblePairs(4)).toEqual([0, 2]);
    expect(computeVisiblePairs(5)).toEqual([0, 2, 3]);
  });
});
