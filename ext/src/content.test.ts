// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { targetGeometry, targetSource, prepareBackground } from "./content-target";
import { detectSiteTheme } from "./content-theme";
// Content initializes on import; tests intentionally load that boundary after browser globals are installed.

const PORTAL_ID = "fitryon-portal-host";
let frames: FrameRequestCallback[];
let hits: Element[];
let messageListener: (message: unknown) => void;

function box(element: HTMLElement, left = 40, top = 80, width = 400, height = 220): void {
  element.getBoundingClientRect = () => ({ left, top, width, height, right: left + width, bottom: top + height, x: left, y: top, toJSON: () => ({}) });
  Object.defineProperties(element, {
    offsetWidth: { configurable: true, value: width }, offsetHeight: { configurable: true, value: height }
  });
}
function image(source = "https://shop.example/item.jpg"): HTMLImageElement {
  const img = document.createElement("img");
  img.src = source;
  box(img);
  Object.defineProperties(img, { naturalWidth: { configurable: true, value: 600 }, naturalHeight: { configurable: true, value: 600 } });
  document.body.appendChild(img);
  return img;
}
function buttons(): HTMLButtonElement[] {
  return [...document.getElementById(PORTAL_ID)!.shadowRoot!.querySelectorAll<HTMLButtonElement>(".fitryon-button")];
}
async function flush(): Promise<void> {
  await Promise.resolve();
  await Promise.resolve();
  for (let pass = 0; frames.length && pass < 20; pass++) {
    const pending = frames.splice(0);
    pending.forEach(callback => callback(performance.now()));
    await Promise.resolve();
    await Promise.resolve();
  }
  expect(frames).toHaveLength(0);
}
async function hover(element: Element): Promise<void> {
  hits = [element];
  element.dispatchEvent(new PointerEvent("pointerover", { bubbles: true, composed: true, clientX: 100, clientY: 120 }));
  await flush();
}

beforeEach(() => {
  vi.resetModules();
  document.documentElement.innerHTML = "<head></head><body></body>";
  frames = []; hits = [];
  vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => { frames.push(callback); return frames.length; });
  vi.stubGlobal("cancelAnimationFrame", vi.fn());
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  vi.stubGlobal("IntersectionObserver", class { observe() {} unobserve() {} disconnect() {} });
  Object.defineProperty(document, "elementsFromPoint", { configurable: true, value: () => hits });
  vi.stubGlobal("chrome", { runtime: {
    sendMessage: vi.fn().mockResolvedValue({ ok: true }),
    onMessage: { addListener: vi.fn(listener => { messageListener = listener; }), removeListener: vi.fn() }
  } });
});
afterEach(() => {
  (window as Window & { __fitryonPortalRuntime__?: { cleanup(): void } }).__fitryonPortalRuntime__?.cleanup();
  vi.restoreAllMocks(); vi.unstubAllGlobals();
});

describe("visible target geometry", () => {
  it("keeps cover source mapping separate from the clipped content box", () => {
    const img = image();
    img.style.objectFit = "cover";
    expect(targetGeometry(img)).toEqual({ render: { left: 40, top: -10, width: 400, height: 400 }, visible: { left: 40, top: 80, width: 400, height: 220 } });
  });
  it("clips to ancestors and viewport without changing source coordinates", () => {
    const img = image();
    const parent = document.createElement("div");
    parent.style.overflowX = "hidden"; parent.style.overflowY = "hidden";
    box(parent, 100, 100, 200, 150);
    document.body.appendChild(parent); parent.appendChild(img);
    expect(targetGeometry(img)).toEqual({ render: { left: 40, top: 80, width: 400, height: 220 }, visible: { left: 100, top: 100, width: 200, height: 150 } });
    parent.style.opacity = "0";
    expect(targetGeometry(img)).toBeNull();
  });
  it("supports pixel object positions and excludes borders and padding", () => {
    const img = image();
    img.style.cssText = "border: 10px solid; padding: 10px; object-fit: contain; object-position: 20px 0px";
    expect(targetGeometry(img)).toEqual({ render: { left: 80, top: 100, width: 180, height: 180 }, visible: { left: 80, top: 100, width: 180, height: 180 } });
  });
  it("supports axis-aligned compositor transforms but rejects perspective and rotations", () => {
    const img = image();
    img.style.transform = "matrix3d(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 20, 30, 0, 1)";
    expect(targetGeometry(img)?.visible).toEqual({ left: 40, top: 80, width: 400, height: 220 });
    img.style.transform = "matrix3d(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, -0.01, 0, 0, 0, 1)";
    expect(targetGeometry(img)).toBeNull();
    img.style.transform = "none";
    // Happy DOM does not yet expose individual transform properties on computed styles.
    const computedStyle = globalThis.getComputedStyle;
    vi.stubGlobal("getComputedStyle", (element: Element) => {
      const style = computedStyle(element);
      return element === img ? new Proxy(style, {
        get(target, key) {
          if (key === "rotate") return "30deg";
          const value = Reflect.get(target, key, target);
          return typeof value === "function" ? value.bind(target) : value;
        }
      }) : style;
    });
    expect(targetGeometry(img)).toBeNull();
  });
  it("allows benign inset clip-paths and ancestor perspective while still rejecting non-inset clips", () => {
    const wrapper = document.createElement("div");
    wrapper.style.perspective = "1000px";
    wrapper.style.clipPath = "inset(0px round 16px)";
    box(wrapper, 40, 80, 400, 220);
    const img = image();
    wrapper.appendChild(img);
    document.body.appendChild(wrapper);
    expect(targetGeometry(img)?.visible).toEqual({ left: 40, top: 80, width: 400, height: 220 });
    img.style.clipPath = "polygon(0 0, 100% 0, 50% 100%)";
    expect(targetGeometry(img)).toBeNull();
  });
  it("accepts a single non-repeating HTTP background and rejects ambiguous paint", () => {
    const target = document.createElement("div");
    target.style.cssText = 'background-image: url("https://shop.example/item.png"); background-repeat: no-repeat';
    document.body.appendChild(target);
    expect(targetSource(target)).toBe("https://shop.example/item.png");
    target.style.backgroundRepeat = "repeat";
    expect(prepareBackground(target, () => {})).toBe(false);
    target.style.backgroundRepeat = "no-repeat";
    target.style.backgroundImage = 'url("https://shop.example/a.png"), url("https://shop.example/b.png")';
    expect(targetSource(target)).toBe("");
  });
});

describe("portal interaction", () => {
  it("shows on intent, clamps cover placement, leaves linked-card layout untouched, and survives entering its control", async () => {
    const img = image(); img.style.objectFit = "cover";
    const link = document.createElement("a"); link.href = "/product";
    document.body.appendChild(link); link.appendChild(img);
    const markup = link.outerHTML;
    await import("./content"); await flush();
    expect(buttons()).toHaveLength(0);
    await hover(img);
    expect(link.outerHTML).toBe(markup);
    const button = buttons()[0];
    expect(button.style.visibility).toBe("");
    expect(button.style.top).toBe("90px");
    expect(button.style.left).toBe("50px");
    hits = [document.getElementById(PORTAL_ID)!, img];
    button.dispatchEvent(new PointerEvent("pointerover", { bubbles: true, composed: true, clientX: 70, clientY: 100 }));
    await flush();
    expect(button.style.visibility).toBe("");
    hits = [document.body]; await hover(document.body);
    expect(button.style.visibility).toBe("hidden");
  });
  it("rejects an invisible higher-resolution layer and suppresses controls under a modal", async () => {
    const visible = image(); const invisible = image("https://shop.example/high.jpg");
    invisible.style.opacity = "0";
    await import("./content");
    hits = [invisible, visible];
    invisible.dispatchEvent(new PointerEvent("pointerover", { bubbles: true, composed: true, clientX: 100, clientY: 120 }));
    await flush();
    expect(buttons()[0].dataset.targetSrc).toBe(visible.src);
    const modal = document.createElement("div"); document.body.appendChild(modal);
    hits = [modal, visible]; window.dispatchEvent(new Event("resize")); await flush();
    expect(buttons()[0].style.visibility).toBe("hidden");
  });
  it("supports linked-card focus and Tab into the portal without a pointer", async () => {
    const img = image(); const link = document.createElement("a"); link.href = "/product";
    document.body.appendChild(link); link.appendChild(img); hits = [img];
    await import("./content"); link.focus(); await flush();
    expect(buttons()[0].style.visibility).toBe("");
    link.dispatchEvent(new KeyboardEvent("keydown", { key: "Tab", bubbles: true, cancelable: true }));
    expect(document.getElementById(PORTAL_ID)!.shadowRoot!.activeElement).toBe(buttons()[0]);
  });
  it("retries descendant image discovery when focus scrolls an offscreen card into view", async () => {
    const img = image();
    box(img, 40, window.innerHeight + 100, 400, 220);
    const link = document.createElement("a"); link.href = "/product";
    document.body.appendChild(link); link.appendChild(img); hits = [img];
    await import("./content"); await flush();
    link.focus();
    expect(buttons()).toHaveLength(0);
    // Browser focus scrolling changes geometry after the focus event.
    box(img);
    window.dispatchEvent(new Event("scroll"));
    await flush();
    expect(buttons()[0].style.visibility).toBe("");
    link.dispatchEvent(new KeyboardEvent("keydown", { key: "Tab", bubbles: true, cancelable: true }));
    expect(document.getElementById(PORTAL_ID)!.shadowRoot!.activeElement).toBe(buttons()[0]);
  });
  it("invalidates stale in-flight scans after a source swap and removes detached controls", async () => {
    const img = image();
    let finish!: (value: unknown) => void;
    vi.mocked(chrome.runtime.sendMessage).mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    await import("./content"); await hover(img);
    buttons()[0].click();
    img.src = "https://shop.example/other.jpg"; await flush();
    finish({ ok: true, segmentation: { segmentationId: "stale", segments: [{ detectionSource: "full_image_fallback" }] } });
    await flush();
    expect(document.getElementById(PORTAL_ID)!.shadowRoot!.querySelector(".fitryon-notice")).toBeNull();
    expect(buttons()[0].dataset.targetSrc).toBe(img.src);
    img.remove(); await flush(); expect(buttons()).toHaveLength(0);
  });
  it("finds context-menu images in new open shadow roots even below auto thresholds", async () => {
    await import("./content");
    const host = document.createElement("div"); document.body.appendChild(host);
    const root = host.attachShadow({ mode: "open" });
    const img = image(); root.appendChild(img); box(img, 40, 80, 80, 80);
    hits = [host];
    Object.defineProperty(root, "elementsFromPoint", { value: () => [img] });
    vi.mocked(chrome.runtime.sendMessage).mockResolvedValue({ ok: true, segmentation: { segmentationId: "shadow", segments: [{ detectionSource: "full_image_fallback" }] } });
    messageListener({ type: "FITRYON_OPEN_PICKER", originalUrl: img.src }); await flush();
    expect(chrome.runtime.sendMessage).toHaveBeenCalledWith({ type: "GET_SEGMENTS", clothingImageUrl: img.src });
    expect(document.getElementById(PORTAL_ID)!.shadowRoot!.querySelector(".fitryon-notice")).not.toBeNull();
  });
  it("offers the unchanged original for no detection, never a garment picker or cutout request", async () => {
    const img = image();
    const original = { dataUrl: "data:image/webp;base64,AA==", filename: "original.webp", width: 600, height: 600 };
    vi.mocked(chrome.runtime.sendMessage).mockImplementation(async message => (message as { type?: string } | null | undefined)?.type === "GET_ORIGINAL_IMAGE" ? { ok: true, original } : { ok: true, segmentation: { segmentationId: "none", segments: [{ id: "fallback", detectionSource: "full_image_fallback" }] } });
    let downloaded: { href: string; filename: string } | undefined;
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) { downloaded = { href: this.href, filename: this.download }; });
    await import("./content"); await hover(img); buttons()[0].click(); await flush();
    const root = document.getElementById(PORTAL_ID)!.shadowRoot!;
    expect(root.querySelector(".fitryon-picker")).toBeNull();
    expect(root.querySelector(".fitryon-overlay")).toBeNull();
    const download = [...root.querySelectorAll("button")].find(button => button.textContent === "Download original")!;
    download.click(); await flush();
    expect(downloaded).toEqual({ href: original.dataUrl, filename: original.filename });
    expect(chrome.runtime.sendMessage).toHaveBeenCalledWith({ type: "GET_ORIGINAL_IMAGE", segmentationId: "none" });
    expect(vi.mocked(chrome.runtime.sendMessage).mock.calls.some(([message]) => (message as { type?: string } | null | undefined)?.type === "CREATE_LOCAL_CUTOUT")).toBe(false);
  });
  it("targets Pinterest-style cards through translucent hover scrims and keeps controls visible beside corner Save/Share buttons", async () => {
    const card = document.createElement("div");
    box(card, 40, 80, 200, 260);
    const img = image("https://i.pinimg.com/736x/pin.jpg");
    box(img, 40, 80, 200, 260);
    const scrim = document.createElement("div");
    scrim.style.backgroundColor = "rgba(0, 0, 0, 0.08)";
    box(scrim, 40, 80, 200, 260);
    const stretchedLink = document.createElement("a");
    stretchedLink.href = "/pin/123";
    box(stretchedLink, 40, 80, 200, 260);
    const saveButton = document.createElement("button");
    saveButton.textContent = "Save";
    saveButton.style.backgroundColor = "rgb(230, 0, 35)";
    box(saveButton, 180, 90, 52, 32);
    scrim.append(stretchedLink, saveButton);
    card.append(img, scrim);
    document.body.appendChild(card);

    Object.defineProperty(document, "elementsFromPoint", {
      configurable: true,
      value: (x: number, y: number) => {
        if (x >= 180 && y <= 122) return [saveButton, scrim, img, card];
        return [stretchedLink, scrim, img, card];
      }
    });

    await import("./content");
    stretchedLink.dispatchEvent(new PointerEvent("pointerover", { bubbles: true, composed: true, clientX: 120, clientY: 180 }));
    await flush();
    expect(buttons()).toHaveLength(1);
    expect(buttons()[0].dataset.targetSrc).toBe(img.src);
    expect(buttons()[0].style.visibility).toBe("");

    vi.mocked(chrome.runtime.sendMessage).mockResolvedValue({
      ok: true,
      segmentation: { segmentationId: "pin", segments: [{ id: "fallback", detectionSource: "full_image_fallback" }] }
    });
    buttons()[0].click();
    await flush();
    const root = document.getElementById(PORTAL_ID)!.shadowRoot!;
    const notice = root.querySelector<HTMLElement>(".fitryon-notice");
    expect(notice).not.toBeNull();
    expect(notice!.style.visibility).toBe("");

    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    await flush();
    expect(root.querySelector(".fitryon-notice")).toBeNull();
  });
  it("shifts the cutout button away from an occluded top-left badge to an unobstructed corner", async () => {
    const card = document.createElement("article");
    box(card, 40, 80, 300, 300);
    const img = image("https://shop.example/product.jpg");
    box(img, 40, 80, 300, 300);
    const badge = document.createElement("span");
    badge.textContent = "SALE";
    badge.style.backgroundColor = "rgb(0, 0, 0)";
    box(badge, 40, 80, 90, 45);
    card.append(img, badge);
    document.body.appendChild(card);

    Object.defineProperty(document, "elementsFromPoint", {
      configurable: true,
      value: (x: number, y: number) => {
        if (x <= 130 && y <= 125) return [badge, img, card];
        return [img, card];
      }
    });

    await import("./content");
    img.dispatchEvent(new PointerEvent("pointerover", { bubbles: true, composed: true, clientX: 190, clientY: 230 }));
    await flush();
    const button = buttons()[0];
    expect(button.style.visibility).toBe("");
    // Top-left (90px) is blocked by the SALE badge, so button moves to bottom-left.
    expect(parseFloat(button.style.top)).toBeGreaterThan(200);
    expect(button.style.left).toBe("50px");
  });
  it("orders overlapping garment cutouts smallest-area-on-top so nested items stay hoverable", async () => {
    const img = image("https://shop.example/layered.jpg");
    const mask = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO7+f9sAAAAASUVORK5CYII=";
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: true, blob: async () => new Blob([new Uint8Array([1])]) }));
    vi.stubGlobal("createImageBitmap", vi.fn().mockResolvedValue({ close: vi.fn() }));
    vi.stubGlobal("ImageData", class {
      constructor(public data: Uint8ClampedArray, public width: number, public height: number) {}
    });
    const mockContext = {
      drawImage: vi.fn(),
      getImageData: vi.fn((_x: number, _y: number, width: number, height: number) => ({ data: new Uint8ClampedArray(width * height * 4), width, height })),
      clearRect: vi.fn(),
      putImageData: vi.fn()
    };
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(mockContext as unknown as CanvasRenderingContext2D);
    vi.spyOn(HTMLCanvasElement.prototype, "toDataURL").mockReturnValue(mask);
    vi.mocked(chrome.runtime.sendMessage).mockImplementation(async (message) => {
      const type = (message as { type?: string } | null | undefined)?.type;
      if (type === "GET_SEGMENTS") {
        return {
          ok: true,
          segmentation: {
            segmentationId: "layered",
            imageWidth: 600,
            imageHeight: 600,
            segments: [
              { id: "vest", className: "top", confidence: 0.9, bbox: [200, 200, 320, 340], detectionSource: "yolo", maskDataUrl: mask },
              { id: "coat", className: "outerwear", confidence: 0.95, bbox: [100, 80, 500, 560], detectionSource: "yolo", maskDataUrl: mask }
            ]
          }
        };
      }
      if (type === "CREATE_LOCAL_CUTOUTS") {
        return {
          ok: true,
          cutouts: [
            { segmentId: "coat", className: "outerwear", cutout: { dataUrl: mask, width: 400, height: 480, filename: "fitryon-outerwear-cutout.png" } },
            { segmentId: "vest", className: "top", cutout: { dataUrl: mask, width: 120, height: 140, filename: "fitryon-top-cutout.png" } }
          ]
        };
      }
      return { ok: true };
    });

    await import("./content");
    await hover(img);
    buttons()[0].click();
    await new Promise(resolve => setTimeout(resolve, 0));
    await flush();

    const root = document.getElementById(PORTAL_ID)!.shadowRoot!;
    const segments = [...root.querySelectorAll<HTMLButtonElement>(".fitryon-picker-segment")];
    const coat = segments.find(el => el.getAttribute("aria-label")?.includes("outerwear"))!;
    const vest = segments.find(el => el.getAttribute("aria-label")?.includes("top"))!;
    expect(Number(vest.style.zIndex)).toBeGreaterThan(Number(coat.style.zIndex));
  });

  it("prompts to refresh the tab when the extension context is invalidated after a reload", async () => {
    const img = image("https://shop.example/reloaded.jpg");
    document.body.appendChild(img);
    vi.mocked(chrome.runtime.sendMessage).mockRejectedValueOnce(
      new Error("Extension context invalidated.")
    );

    await import("./content");
    await hover(img);
    buttons()[0].click();
    await new Promise(resolve => setTimeout(resolve, 0));
    await flush();

    const root = document.getElementById(PORTAL_ID)!.shadowRoot!;
    expect(root.querySelector(".fitryon-notice-text")?.textContent).toBe(
      "Extension updated — refresh this tab."
    );
  });

  it("keeps copy-all and download-all corner buttons for multi-garments, lifts hovered item via hit-test, and spawns individual tick + download on click", async () => {
    const img = image("https://shop.example/outfit.jpg");
    const mask =
      "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO7+f9sAAAAASUVORK5CYII=";
    const dressCutout = {
      dataUrl: mask,
      width: 300,
      height: 400,
      filename: "fitryon-dress-cutout.png"
    };
    const topCutout = {
      dataUrl: mask,
      width: 200,
      height: 220,
      filename: "fitryon-top-cutout.png"
    };
    const combinedCutout = {
      dataUrl: mask,
      width: 380,
      height: 500,
      filename: "fitryon-outfit-cutout.png"
    };
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        blob: async () => new Blob([new Uint8Array([1])])
      })
    );
    vi.stubGlobal("createImageBitmap", vi.fn().mockResolvedValue({ close: vi.fn() }));
    vi.stubGlobal(
      "ImageData",
      class {
        constructor(
          public data: Uint8ClampedArray,
          public width: number,
          public height: number
        ) {}
      }
    );
    const mockContext = {
      drawImage: vi.fn(),
      getImageData: vi.fn((_x: number, _y: number, width: number, height: number) => ({
        data: new Uint8ClampedArray(width * height * 4),
        width,
        height
      })),
      clearRect: vi.fn(),
      putImageData: vi.fn()
    };
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(
      mockContext as unknown as CanvasRenderingContext2D
    );
    vi.spyOn(HTMLCanvasElement.prototype, "toDataURL").mockReturnValue(mask);

    const clipboardWrite = vi.fn().mockResolvedValue(undefined);
    class FakeClipboardItem {
      constructor(public items: Record<string, Blob>) {}
    }
    vi.stubGlobal("ClipboardItem", FakeClipboardItem);
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { write: clipboardWrite }
    });

    let downloaded: { href: string; filename: string } | undefined;
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (
      this: HTMLAnchorElement
    ) {
      downloaded = { href: this.href, filename: this.download };
    });

    vi.mocked(chrome.runtime.sendMessage).mockImplementation(async (message) => {
      const type = (message as { type?: string } | null | undefined)?.type;
      if (type === "GET_SEGMENTS") {
        return {
          ok: true,
          segmentation: {
            segmentationId: "seg-outfit",
            imageWidth: 600,
            imageHeight: 600,
            segments: [
              {
                id: "seg-1",
                className: "dress",
                confidence: 0.94,
                bbox: [100, 60, 480, 560],
                detectionSource: "yolo",
                maskDataUrl: mask
              },
              {
                id: "seg-2",
                className: "top",
                confidence: 0.81,
                bbox: [150, 80, 400, 280],
                detectionSource: "yolo",
                maskDataUrl: mask
              }
            ]
          }
        };
      }
      if (type === "CREATE_LOCAL_CUTOUTS") {
        return {
          ok: true,
          cutouts: [
            { segmentId: "seg-1", className: "dress", cutout: dressCutout },
            { segmentId: "seg-2", className: "top", cutout: topCutout }
          ],
          combinedCutout
        };
      }
      return { ok: true };
    });

    await import("./content");
    await hover(img);
    buttons()[0].click();
    await new Promise((resolve) => setTimeout(resolve, 0));
    await flush();

    expect(chrome.runtime.sendMessage).toHaveBeenCalledWith(
      expect.objectContaining({
        type: "CREATE_LOCAL_CUTOUTS",
        segmentationId: "seg-outfit",
        segmentIds: ["seg-1", "seg-2"],
        originalImageUrl: "https://shop.example/outfit.jpg"
      })
    );

    const root = document.getElementById(PORTAL_ID)!.shadowRoot!;
    expect(root.querySelector(".fitryon-result-label")).toBeNull();
    expect(root.querySelector(".fitryon-item-switcher")).toBeNull();

    // Corner Copy-all & Download-all icon buttons appear immediately
    const allCopyBtn = buttons()[0];
    const allDownloadBtn = root.querySelector<HTMLButtonElement>(".fitryon-secondary-button")!;
    expect(allCopyBtn.style.display).toBe("");
    expect(allCopyBtn.dataset.mode).toBe("copy");
    expect(allCopyBtn.getAttribute("aria-label")).toBe("Copy all garments PNG");
    expect(allDownloadBtn.style.display).toBe("");
    expect(allDownloadBtn.getAttribute("aria-label")).toBe("Download all garments");

    allDownloadBtn.click();
    expect(downloaded).toEqual({
      href: combinedCutout.dataUrl,
      filename: combinedCutout.filename
    });

    // Individual controls stay hidden until one garment is clicked
    const itemCopyBtn = root.querySelector<HTMLButtonElement>(".fitryon-item-copy-button")!;
    const itemDownloadBtn = root.querySelector<HTMLButtonElement>(".fitryon-item-download-button")!;
    expect(itemCopyBtn.style.display).toBe("none");
    expect(itemDownloadBtn.style.display).toBe("none");

    // Hovering over the dress area (lower) then back onto the nested top switches cleanly
    const frame = root.querySelector<HTMLDivElement>(".fitryon-picker-frame")!;
    const dressSeg = root.querySelector<HTMLElement>('.fitryon-picker-segment[data-class-name="dress"]')!;
    const topSeg = root.querySelector<HTMLElement>('.fitryon-picker-segment[data-class-name="top"]')!;

    // Lower skirt point: src=(300, 450) -> renderBox=(40..440, 80..300) -> client=(240, 245)
    frame.dispatchEvent(new PointerEvent("pointermove", { bubbles: true, composed: true, clientX: 240, clientY: 245 }));
    expect(dressSeg.classList.contains("hovered")).toBe(true);
    expect(topSeg.classList.contains("hovered")).toBe(false);

    // Nested top point: src=(275, 180) -> client=(223, 146)
    frame.dispatchEvent(new PointerEvent("pointermove", { bubbles: true, composed: true, clientX: 223, clientY: 146 }));
    expect(topSeg.classList.contains("hovered")).toBe(true);
    expect(dressSeg.classList.contains("hovered")).toBe(false);

    // Clicking top auto-copies top, spawns tick + download over top, and keeps corner all-buttons visible
    frame.dispatchEvent(new MouseEvent("click", { bubbles: true, composed: true, clientX: 223, clientY: 146 }));
    await new Promise((resolve) => setTimeout(resolve, 0));
    await flush();

    expect(clipboardWrite).toHaveBeenCalledTimes(1);
    expect(allCopyBtn.style.display).toBe("");
    expect(allDownloadBtn.style.display).toBe("");
    expect(itemCopyBtn.style.display).toBe("");
    expect(itemDownloadBtn.style.display).toBe("");
    expect(itemCopyBtn.dataset.copyState).toBe("copied");
    expect(parseFloat(itemDownloadBtn.style.top)).toBeGreaterThan(parseFloat(itemCopyBtn.style.top));

    itemDownloadBtn.click();
    expect(downloaded).toEqual({ href: topCutout.dataUrl, filename: topCutout.filename });
  });

  it("renders a scissors icon instead of text for the cutout button and adapts to the site's theme color", async () => {
    const saveBtn = document.createElement("button");
    saveBtn.textContent = "Save";
    saveBtn.style.backgroundColor = "rgb(230, 0, 35)";
    box(saveBtn, 200, 40, 72, 36);
    document.body.appendChild(saveBtn);

    const img = image("https://i.pinimg.com/736x/pin.jpg");
    await import("./content");
    await hover(img);

    const button = buttons()[0];
    expect(button.dataset.mode).toBe("cutout");
    expect(button.textContent?.trim()).toBe("");
    expect(button.querySelector("svg")).not.toBeNull();
    expect(button.getAttribute("aria-label")).toBe("Cut out clothing");

    const host = document.getElementById(PORTAL_ID)!;
    expect(host.style.getPropertyValue("--fitryon-accent")).toBe("rgb(230, 0, 35)");
    expect(host.style.getPropertyValue("--fitryon-accent-fg")).toBe("#ffffff");

    // Verify monochrome dark site fallback (e.g., Zara)
    saveBtn.remove();
    const darkBtn = document.createElement("button");
    darkBtn.textContent = "Add";
    darkBtn.style.backgroundColor = "rgb(17, 17, 17)";
    box(darkBtn, 200, 40, 120, 40);
    document.body.appendChild(darkBtn);
    const darkTheme = detectSiteTheme(document, PORTAL_ID);
    expect(darkTheme.accentCss).toBe("rgb(17, 17, 17)");
    expect(darkTheme.isDarkAccent).toBe(true);
    expect(darkTheme.foregroundCss).toBe("#ffffff");
  });

  it("extracts a video frame, locks playback paused against autoplay and blob src swaps, and releases the lock on close", async () => {
    const video = document.createElement("video");
    video.src = "blob:https://uk.pinterest.com/test-stream";
    box(video, 40, 80, 300, 520);
    const pauseSpy = vi.fn();
    Object.defineProperties(video, {
      videoWidth: { configurable: true, value: 720 },
      videoHeight: { configurable: true, value: 1280 },
      readyState: { configurable: true, value: 4 },
      paused: { configurable: true, value: false },
      pause: { configurable: true, value: pauseSpy }
    });
    document.body.appendChild(video);

    const frameDataUrl = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAA==";
    const mask =
      "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO7+f9sAAAAASUVORK5CYII=";
    const cutout = {
      dataUrl: mask,
      width: 300,
      height: 500,
      filename: "fitryon-dress-cutout.png"
    };
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        blob: async () => new Blob([new Uint8Array([1])])
      })
    );
    vi.stubGlobal("createImageBitmap", vi.fn().mockResolvedValue({ close: vi.fn() }));
    vi.stubGlobal(
      "ImageData",
      class {
        constructor(
          public data: Uint8ClampedArray,
          public width: number,
          public height: number
        ) {}
      }
    );
    const mockContext = {
      drawImage: vi.fn(),
      getImageData: vi.fn((_x: number, _y: number, width: number, height: number) => ({
        data: new Uint8ClampedArray(width * height * 4),
        width,
        height
      })),
      clearRect: vi.fn(),
      putImageData: vi.fn()
    };
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(
      mockContext as unknown as CanvasRenderingContext2D
    );
    vi.spyOn(HTMLCanvasElement.prototype, "toDataURL").mockImplementation((type?: string) =>
      type === "image/jpeg" ? frameDataUrl : mask
    );

    vi.mocked(chrome.runtime.sendMessage).mockImplementation(async (message) => {
      const type = (message as { type?: string } | null | undefined)?.type;
      if (type === "GET_SEGMENTS") {
        return {
          ok: true,
          segmentation: {
            segmentationId: "seg-video",
            imageWidth: 720,
            imageHeight: 1280,
            segments: [
              {
                id: "seg-1",
                className: "dress",
                confidence: 0.9,
                bbox: [100, 120, 600, 1100],
                detectionSource: "yolo",
                maskDataUrl: mask
              }
            ]
          }
        };
      }
      if (type === "CREATE_LOCAL_CUTOUTS") {
        return {
          ok: true,
          cutouts: [{ segmentId: "seg-1", className: "dress", cutout }],
          combinedCutout: cutout
        };
      }
      return { ok: true };
    });

    await import("./content");
    await hover(video);
    expect(buttons()).toHaveLength(1);
    buttons()[0].click();
    await new Promise((resolve) => setTimeout(resolve, 0));
    await flush();

    expect(pauseSpy).toHaveBeenCalledTimes(1);
    expect(chrome.runtime.sendMessage).toHaveBeenCalledWith(
      expect.objectContaining({
        type: "GET_SEGMENTS",
        imageDataUrl: frameDataUrl
      })
    );
    const root = document.getElementById(PORTAL_ID)!.shadowRoot!;
    expect(root.querySelector(".fitryon-cutout-stage")).not.toBeNull();
    const frozenFrame = root.querySelector<HTMLImageElement>(".fitryon-frozen-frame");
    expect(frozenFrame?.src).toBe(frameDataUrl);

    // Site autoplay trying to resume playback gets re-paused immediately and keeps the cutout open
    video.dispatchEvent(new Event("play"));
    video.dispatchEvent(new Event("playing"));
    await flush();
    expect(pauseSpy).toHaveBeenCalledTimes(3);
    expect(root.querySelector(".fitryon-cutout-stage")).not.toBeNull();
    expect(buttons()[0].dataset.mode).toBe("copy");

    // Swapping an MSE blob: URL keeps the active frozen-frame overlay open and re-pauses
    const callsBeforeSwap = pauseSpy.mock.calls.length;
    video.src = "blob:https://uk.pinterest.com/test-stream-hd";
    window.dispatchEvent(new Event("scroll"));
    await flush();
    expect(pauseSpy.mock.calls.length).toBeGreaterThan(callsBeforeSwap);
    expect(root.querySelector(".fitryon-cutout-stage")).not.toBeNull();
    expect(buttons()[0].dataset.mode).toBe("copy");

    // Closing the overlay releases the pause lock so normal playback can resume
    const closeButton = root.querySelector<HTMLButtonElement>(".fitryon-close");
    expect(closeButton).not.toBeNull();
    closeButton!.click();
    await flush();
    expect(root.querySelector(".fitryon-cutout-stage")).toBeNull();
    expect(buttons()[0].dataset.mode).toBe("cutout");

    const callsAfterClose = pauseSpy.mock.calls.length;
    video.dispatchEvent(new Event("play"));
    await flush();
    expect(pauseSpy).toHaveBeenCalledTimes(callsAfterClose);
  });

  it("closes an open overlay only after the target completely leaves the viewport for 2 seconds, cancelling if scrolled back", async () => {
    vi.useFakeTimers();
    try {
      const img = image("https://shop.example/scroll.jpg");
      const mask =
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO7+f9sAAAAASUVORK5CYII=";
      const cutout = {
        dataUrl: mask,
        width: 300,
        height: 400,
        filename: "fitryon-dress-cutout.png"
      };
      vi.stubGlobal(
        "fetch",
        vi.fn().mockResolvedValue({
          ok: true,
          blob: async () => new Blob([new Uint8Array([1])])
        })
      );
      vi.stubGlobal("createImageBitmap", vi.fn().mockResolvedValue({ close: vi.fn() }));
      vi.stubGlobal(
        "ImageData",
        class {
          constructor(
            public data: Uint8ClampedArray,
            public width: number,
            public height: number
          ) {}
        }
      );
      const mockContext = {
        drawImage: vi.fn(),
        getImageData: vi.fn((_x: number, _y: number, width: number, height: number) => ({
          data: new Uint8ClampedArray(width * height * 4),
          width,
          height
        })),
        clearRect: vi.fn(),
        putImageData: vi.fn()
      };
      vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(
        mockContext as unknown as CanvasRenderingContext2D
      );
      vi.spyOn(HTMLCanvasElement.prototype, "toDataURL").mockReturnValue(mask);
      vi.mocked(chrome.runtime.sendMessage).mockImplementation(async (message) => {
        const type = (message as { type?: string } | null | undefined)?.type;
        if (type === "GET_SEGMENTS") {
          return {
            ok: true,
            segmentation: {
              segmentationId: "seg-scroll",
              imageWidth: 600,
              imageHeight: 600,
              segments: [
                {
                  id: "seg-1",
                  className: "dress",
                  confidence: 0.9,
                  bbox: [100, 60, 480, 560],
                  detectionSource: "yolo",
                  maskDataUrl: mask
                }
              ]
            }
          };
        }
        if (type === "CREATE_LOCAL_CUTOUTS") {
          return {
            ok: true,
            cutouts: [{ segmentId: "seg-1", className: "dress", cutout }],
            combinedCutout: cutout
          };
        }
        return { ok: true };
      });

      await import("./content");
      await hover(img);
      buttons()[0].click();
      await vi.advanceTimersByTimeAsync(10);
      await flush();

      const root = document.getElementById(PORTAL_ID)!.shadowRoot!;
      expect(root.querySelector(".fitryon-cutout-stage")).not.toBeNull();

      // Halfway scrolled out of view -> overlay stays open even after 3 seconds
      box(img, 40, -110, 400, 220);
      window.dispatchEvent(new Event("scroll"));
      await flush();
      await vi.advanceTimersByTimeAsync(3000);
      expect(root.querySelector(".fitryon-cutout-stage")).not.toBeNull();

      // Completely scrolled out of view -> still open at 1.5s, cancelled when scrolled back!
      box(img, 40, -300, 400, 220);
      window.dispatchEvent(new Event("scroll"));
      await flush();
      await vi.advanceTimersByTimeAsync(1500);
      expect(root.querySelector(".fitryon-cutout-stage")).not.toBeNull();

      box(img, 40, 80, 400, 220);
      window.dispatchEvent(new Event("scroll"));
      await flush();
      await vi.advanceTimersByTimeAsync(1500);
      expect(root.querySelector(".fitryon-cutout-stage")).not.toBeNull();

      // Completely scrolled out of view for full 2 seconds -> overlay closes cleanly
      box(img, 40, -300, 400, 220);
      window.dispatchEvent(new Event("scroll"));
      await flush();
      await vi.advanceTimersByTimeAsync(2050);
      await flush();
      expect(root.querySelector(".fitryon-cutout-stage")).toBeNull();
      expect(buttons()[0].dataset.mode).toBe("cutout");
    } finally {
      vi.useRealTimers();
    }
  });
});
