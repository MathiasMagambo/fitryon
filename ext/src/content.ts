import type { PlasmoCSConfig } from "plasmo";

import { MIN_IMAGE_AREA, MIN_IMAGE_HEIGHT, MIN_IMAGE_WIDTH } from "./shared/constants";
import { copyPngDataUrlToClipboard } from "./shared/cutout-history";
import { clipBoxForFixedChrome, elementsStackAt, isBenignCardOverlay, paintedAt, parentElementAcrossRoots, prepareBackground, targetGeometry, targetSource } from "./content-target";
import { buildSiteTheme, detectSiteTheme, FALLBACK_ACCENT } from "./content-theme";
import type { RgbColor, SiteTheme } from "./content-theme";
import type {
  BackgroundRequest,
  LocalClothingSegment,
  LocalCutout,
  LocalErrorCode,
  LocalSegmentCutout,
  LocalSegmentation,
  RuntimeResult
} from "./shared/local-types";

export const config: PlasmoCSConfig & {
  match_about_blank: boolean;
  match_origin_as_fallback: boolean;
} = {
  matches: ["<all_urls>"],
  run_at: "document_idle",
  all_frames: true,
  match_about_blank: true,
  match_origin_as_fallback: true
};

const BUTTON_CLASS = "fitryon-button";
const SECONDARY_BUTTON_CLASS = "fitryon-secondary-button";
const ITEM_COPY_BUTTON_CLASS = "fitryon-item-copy-button";
const ITEM_DOWNLOAD_BUTTON_CLASS = "fitryon-item-download-button";
const CUTOUT_STAGE_CLASS = "fitryon-cutout-stage";
const FROZEN_FRAME_CLASS = "fitryon-frozen-frame";
const PICKER_CUTOUT_CLASS = "fitryon-picker-cutout";
const OVERLAY_CLASS = "fitryon-overlay";
const BBOX_CLASS = "fitryon-result-bbox";
const CLOSE_CLASS = "fitryon-close";
const NOTICE_CLASS = "fitryon-notice";
const NOTICE_TEXT_CLASS = "fitryon-notice-text";
const NOTICE_ACTIONS_CLASS = "fitryon-notice-actions";
const NOTICE_ACTION_BUTTON_CLASS = "fitryon-notice-action";
const PORTAL_HOST_ID = "fitryon-portal-host";
const PICKER_CLASS = "fitryon-picker";
const PICKER_FRAME_CLASS = "fitryon-picker-frame";
const PICKER_SEGMENT_CLASS = "fitryon-picker-segment";
const PICKER_SEGMENT_CLIP_CLASS = "fitryon-picker-segment-clip";
const PICKER_OUTLINE_CLASS = "fitryon-picker-outline";
const PICKER_BUBBLE_CLASS = "fitryon-picker-bubble";
const PICKER_BUSY_CLASS = "busy";
const PICKER_ACTIVE_SEGMENT_CLASS = "active";
const PICKER_HOVERED_SEGMENT_CLASS = "hovered";
const PICKER_HAS_HOVER_CLASS = "has-hover";
const STYLE_ID = "fitryon-style";
const SEGMENT_OUTLINE_SCREEN_PX = 3;
const SEGMENT_OUTLINE_SOURCE_PAD_PX = 8;
const SEGMENT_OUTLINE_MAX_CANVAS_EDGE_PX = 700;
const VIDEO_FRAME_MAX_EDGE_PX = 1920;
const OUT_OF_VIEW_CLOSE_MS = 2000;
const FULL_IMAGE_FALLBACK_SOURCE = "full_image_fallback";

type CutoutButtonMode = "cutout" | "copy";

type RenderBox = {
  left: number;
  top: number;
  width: number;
  height: number;
};

type SegmentBox = {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
};

type SegmentMaskAsset = {
  outlineUrl: string;
  overlayUrl: string;
  sourcePad: number;
  box: SegmentBox;
  cacheKey: string;
  hitMask: Uint8Array;
  hitWidth: number;
  hitHeight: number;
  hitPad: number;
  hasHitPixels: boolean;
};

type PickerSegmentLayout = {
  box: SegmentBox;
  wrapperLeft: number;
  wrapperTop: number;
  wrapperWidth: number;
  wrapperHeight: number;
};

type PickerSegmentNodes = {
  root: HTMLButtonElement;
  clip: HTMLDivElement;
  outline: HTMLImageElement | null;
  bubble: HTMLDivElement;
  segment: LocalClothingSegment;
  asset: SegmentMaskAsset | null;
};

type ImageBinding = {
  img: HTMLElement;
  button: HTMLButtonElement;
  source: string;
  uiNodes: Set<HTMLElement>;
  layout: (() => void) | null;
  outOfViewTimer: number | null;
  videoCleanup: (() => void) | null;
  outlineCacheKeys: Set<string>;
};

type PortalRuntime = {
  host: HTMLDivElement;
  root: ShadowRoot;
  bindings: Map<HTMLElement, ImageBinding>;
  resizeObserver: ResizeObserver;
  mutationObserver: MutationObserver;
  intersectionObserver: IntersectionObserver;
  cleanup: () => void;
};

const RUNTIME_KEY = "__fitryonPortalRuntime__";
const runtimeWindow = window as Window & {
  [RUNTIME_KEY]?: PortalRuntime;
};

const SCISSORS_ICON_SVG =
  '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="6" cy="6" r="3"></circle><circle cx="6" cy="18" r="3"></circle><line x1="20" y1="4" x2="8.12" y2="15.88"></line><line x1="14.47" y1="14.48" x2="20" y2="20"></line><line x1="8.12" y1="8.12" x2="12" y2="12"></line></svg>';
const SPINNER_ICON_SVG =
  '<svg class="fitryon-spinner" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" aria-hidden="true"><path d="M21 12a9 9 0 1 1-6.219-8.56"></path></svg>';
const COPY_ICON_SVG =
  '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>';
const CHECK_ICON_SVG =
  '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"></polyline></svg>';
const DOWNLOAD_ICON_SVG =
  '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="7 10 12 15 17 10"></polyline><line x1="12" y1="15" x2="12" y2="3"></line></svg>';
const ERROR_ICON_SVG =
  '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>';

const LOCAL_ERROR_MESSAGES: Record<LocalErrorCode, string> = {
  LOCAL_INVALID_REQUEST: "Couldn't scan this image. Try again.",
  LOCAL_SEGMENT_SOURCE_FETCH_FAILED: "Couldn't load this image.",
  LOCAL_SEGMENT_SOURCE_TOO_LARGE: "Image is over 12 MB.",
  LOCAL_SEGMENT_IMAGE_TOO_LARGE: "Image is over 8 megapixels.",
  LOCAL_SEGMENT_DECODE_FAILED: "Couldn't read this image. Try again.",
  LOCAL_SEGMENT_MODEL_INIT_FAILED: "Couldn't start the scanner. Try again.",
  LOCAL_SEGMENT_INFERENCE_FAILED: "Couldn't scan this image. Try again.",
  UNSUPPORTED_MODEL_OUTPUT: "Scanner is out of date. Reinstall the extension.",
  LOCAL_SEGMENT_POSTPROCESS_FAILED: "Couldn't create cutout. Try again.",
  LOCAL_SEGMENT_RESULT_TOO_LARGE: "Cutout is too large to process.",
  LOCAL_SEGMENT_EXPIRED: "Scan expired. Try again.",
  LOCAL_CUTOUT_TOO_LARGE: "Cutout is over 12 MB."
};

const segmentOutlineCache = new Map<
  string,
  Promise<SegmentMaskAsset | null>
>();
const buttonCutouts = new WeakMap<HTMLButtonElement, LocalCutout>();
const buttonFeedbackTimers = new WeakMap<HTMLButtonElement, number>();
const boundImages = new Map<HTMLElement, ImageBinding>();
const layoutBindings = new Set<ImageBinding>();
let hoveredBinding: ImageBinding | undefined;
let focusedBinding: ImageBinding | undefined;
let pointerPosition: { x: number; y: number } | null = null;
const observedRoots = new Set<Document | ShadowRoot>();
let observeRoot: (root: Document | ShadowRoot) => void;
let focusOrigin: HTMLElement | null = null;
let portalRoot: ShadowRoot;
let portalHost: HTMLDivElement | null = null;
let layoutFrame = 0;
let prewarmPromise: Promise<void> | null = null;
let currentTheme: SiteTheme = buildSiteTheme(FALLBACK_ACCENT, "fallback");
let lastThemeCheckAt = 0;
let lastThemeHref = "";

function applyThemeToPortal(theme: SiteTheme): void {
  if (!portalHost) return;
  portalHost.style.setProperty("--fitryon-accent", theme.accentCss);
  portalHost.style.setProperty("--fitryon-accent-fg", theme.foregroundCss);
  portalHost.dataset.darkAccent = theme.isDarkAccent ? "1" : "0";
}

function refreshSiteTheme(force = false): SiteTheme {
  const now = Date.now();
  const href = window.location.href;
  if (force || href !== lastThemeHref || now - lastThemeCheckAt > 1500) {
    lastThemeCheckAt = now;
    lastThemeHref = href;
    currentTheme = detectSiteTheme(document, PORTAL_HOST_ID);
    applyThemeToPortal(currentTheme);
  }
  return currentTheme;
}

function prewarmLocalModel(): void {
  if (prewarmPromise) return;
  prewarmPromise = sendRuntimeMessage<unknown>({ type: "PREWARM" }).then(
    () => undefined,
    () => undefined
  );
}


function isFullImageFallbackSegment(segment: LocalClothingSegment): boolean {
  return segment.detectionSource === FULL_IMAGE_FALLBACK_SOURCE;
}

function ensureStyles(root: ShadowRoot): void {
  if (root.getElementById(STYLE_ID)) return;

  const style = document.createElement("style");
  style.id = STYLE_ID;
  style.textContent = `
    :host {
      all: initial;
      position: fixed;
      inset: 0;
      z-index: 2147483647;
      pointer-events: none;
      contain: layout style;
      --fitryon-accent: #D7812A;
      --fitryon-accent-fg: #fff;
    }
    @keyframes fitryon-spin {
      from { transform: rotate(0deg); }
      to { transform: rotate(360deg); }
    }
    .fitryon-spinner {
      animation: fitryon-spin .75s linear infinite;
    }
    .${BUTTON_CLASS} {
      position: fixed;
      pointer-events: auto;
      left: 10px;
      top: 10px;
      z-index: 2147483646;
      width: 36px;
      height: 36px;
      padding: 0;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      border: 1.5px solid rgba(255,255,255,.26);
      border-radius: 999px;
      background: var(--fitryon-accent);
      color: var(--fitryon-accent-fg);
      box-shadow: 0 8px 18px rgba(0,0,0,0.24);
      cursor: pointer;
      transition: transform .12s ease, opacity .2s ease, background .2s ease;
    }
    .${BUTTON_CLASS}:hover {
      transform: translateY(-1px);
    }
    .${BUTTON_CLASS}[data-loading="1"] {
      pointer-events: none;
      opacity: .82;
    }
    .${SECONDARY_BUTTON_CLASS} {
      position: fixed;
      pointer-events: auto;
      left: 10px;
      top: 52px;
      z-index: 2147483646;
      width: 36px;
      height: 36px;
      padding: 0;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      border: 1px solid rgba(24,24,27,.14);
      border-radius: 999px;
      background: rgba(255,255,255,.96);
      color: #18181b;
      box-shadow: 0 8px 18px rgba(0,0,0,0.18);
      cursor: pointer;
      opacity: 0;
      transition: transform .12s ease, opacity .2s ease, background .15s ease;
    }
    .${SECONDARY_BUTTON_CLASS}.visible {
      opacity: 1;
    }
    .${SECONDARY_BUTTON_CLASS}:hover {
      background: #fff;
      transform: translateY(-1px);
    }
    .${ITEM_COPY_BUTTON_CLASS},
    .${ITEM_DOWNLOAD_BUTTON_CLASS} {
      position: fixed;
      pointer-events: auto;
      z-index: 2147483647;
      width: 34px;
      height: 34px;
      padding: 0;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      border-radius: 999px;
      cursor: pointer;
      opacity: 0;
      transition: transform .12s ease, opacity .18s ease, background .15s ease;
    }
    .${ITEM_COPY_BUTTON_CLASS} {
      border: 2px solid rgba(255,255,255,.92);
      background: var(--fitryon-accent);
      color: var(--fitryon-accent-fg);
      box-shadow: 0 8px 20px rgba(0,0,0,0.3);
    }
    .${ITEM_DOWNLOAD_BUTTON_CLASS} {
      border: 1px solid rgba(24,24,27,.16);
      background: rgba(255,255,255,.97);
      color: #18181b;
      box-shadow: 0 8px 18px rgba(0,0,0,0.24);
    }
    .${ITEM_COPY_BUTTON_CLASS}.visible,
    .${ITEM_DOWNLOAD_BUTTON_CLASS}.visible {
      opacity: 1;
    }
    .${ITEM_COPY_BUTTON_CLASS}:hover,
    .${ITEM_DOWNLOAD_BUTTON_CLASS}:hover {
      transform: translateY(-1px);
    }
    .${ITEM_COPY_BUTTON_CLASS}[data-loading="1"] {
      pointer-events: none;
      opacity: .72;
    }
    .${OVERLAY_CLASS},
    .${BBOX_CLASS} {
      position: fixed;
      z-index: 2147483645;
      pointer-events: none;
      opacity: 0;
      transition: opacity .2s ease;
    }
    .${OVERLAY_CLASS}.visible,
    .${BBOX_CLASS}.visible {
      opacity: 1;
    }
    .${BBOX_CLASS} {
      box-shadow: inset 0 0 0 3px var(--fitryon-accent);
    }
    .${CLOSE_CLASS} {
      position: fixed;
      top: 8px;
      right: auto;
      z-index: 2147483647;
      pointer-events: auto;
      width: 30px;
      height: 30px;
      padding: 0;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      border: 0;
      border-radius: 999px;
      background: rgba(24,24,27,.72);
      color: #fff;
      cursor: pointer;
      opacity: 0;
      transition: opacity .2s ease, background .15s ease;
    }
    .${CLOSE_CLASS}.visible {
      opacity: 1;
    }
    .${NOTICE_CLASS} {
      position: fixed;
      pointer-events: none;
      z-index: 2147483646;
      display: grid;
      gap: 10px;
      padding: 12px;
      border-radius: 16px;
      background: rgba(24,24,27,.92);
      color: #fff;
      box-shadow: 0 10px 24px rgba(0,0,0,.28);
      opacity: 0;
      transform: translateY(6px);
      transition: opacity .2s ease, transform .2s ease;
    }
    .${NOTICE_CLASS}.visible {
      opacity: 1;
      transform: translateY(0);
    }
    .${NOTICE_TEXT_CLASS} {
      font-size: 12px;
      line-height: 1.45;
      white-space: pre-wrap;
    }
    .${NOTICE_ACTIONS_CLASS} {
      display: flex;
      gap: 8px;
      justify-content: flex-end;
      flex-wrap: wrap;
    }
    .${NOTICE_ACTION_BUTTON_CLASS} {
      pointer-events: auto;
      border: 0;
      border-radius: 999px;
      padding: 8px 12px;
      background: #fff;
      color: #18181b;
      font-size: 12px;
      font-weight: 700;
      cursor: pointer;
    }
    .${PICKER_CLASS},
    .${CUTOUT_STAGE_CLASS} {
      position: fixed;
      inset: 0;
      z-index: 2147483645;
      pointer-events: none;
    }
    .${PICKER_FRAME_CLASS} {
      position: fixed;
      overflow: visible;
      pointer-events: none;
      isolation: isolate;
    }
    .${FROZEN_FRAME_CLASS} {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      object-fit: fill;
      pointer-events: none;
      z-index: 0;
    }
    .${CUTOUT_STAGE_CLASS}.interactive .${PICKER_FRAME_CLASS} {
      pointer-events: auto;
    }
    .${PICKER_CLASS}.${PICKER_BUSY_CLASS} .${PICKER_SEGMENT_CLASS}:not(.${PICKER_ACTIVE_SEGMENT_CLASS}) {
      opacity: .38;
    }
    .${PICKER_SEGMENT_CLASS} {
      position: absolute;
      border: 0;
      padding: 0;
      background: transparent;
      pointer-events: none;
      overflow: visible;
      transform-origin: center center;
      transition: transform .18s cubic-bezier(.22, 1, .36, 1), opacity .18s ease;
    }
    .${PICKER_SEGMENT_CLASS}:focus-visible {
      outline: none;
    }
    .${PICKER_SEGMENT_CLASS}[disabled] {
      cursor: wait;
    }
    .${CUTOUT_STAGE_CLASS}.${PICKER_HAS_HOVER_CLASS} .${PICKER_SEGMENT_CLASS}:not(.${PICKER_HOVERED_SEGMENT_CLASS}) {
      opacity: .55;
    }
    .${PICKER_SEGMENT_CLASS}.${PICKER_ACTIVE_SEGMENT_CLASS} {
      z-index: 60 !important;
    }
    .${PICKER_SEGMENT_CLASS}.${PICKER_HOVERED_SEGMENT_CLASS} {
      z-index: 80 !important;
      transform: scale(var(--fitryon-hover-scale, 1.05));
    }
    .${PICKER_SEGMENT_CLIP_CLASS} {
      position: absolute;
      inset: 0;
      overflow: visible;
      pointer-events: none;
      background: transparent;
    }
    .${PICKER_CUTOUT_CLASS} {
      position: absolute;
      pointer-events: none;
      opacity: 0;
      filter: drop-shadow(0 10px 22px rgba(0, 0, 0, 0.36));
      transition: opacity .16s ease;
    }
    .${PICKER_SEGMENT_CLASS}.${PICKER_HOVERED_SEGMENT_CLASS} .${PICKER_CUTOUT_CLASS} {
      opacity: 1;
    }
    .${PICKER_OUTLINE_CLASS} {
      position: absolute;
      left: 0;
      top: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
    }
    :host([data-dark-accent="1"]) .${PICKER_OUTLINE_CLASS} {
      filter: drop-shadow(0 0 1.25px rgba(255, 255, 255, 0.85));
    }
    .${PICKER_BUBBLE_CLASS} {
      position: absolute;
      left: 50%;
      top: 6px;
      z-index: 2;
      padding: 7px 10px;
      border-radius: 999px;
      background: rgba(24,24,27,.94);
      color: #fff;
      font-size: 12px;
      font-weight: 700;
      line-height: 1;
      letter-spacing: .01em;
      white-space: nowrap;
      box-shadow: 0 12px 24px rgba(0,0,0,.24);
      opacity: 0;
      pointer-events: none;
      transform: translateX(-50%) translateY(6px);
      transition: opacity .16s ease, transform .16s ease;
    }
    .${PICKER_BUBBLE_CLASS}::after {
      content: "";
      position: absolute;
      left: 50%;
      top: 100%;
      width: 10px;
      height: 10px;
      background: inherit;
      transform: translate(-50%, -55%) rotate(45deg);
      border-radius: 2px;
    }
    .${PICKER_SEGMENT_CLASS}:hover .${PICKER_BUBBLE_CLASS},
    .${PICKER_SEGMENT_CLASS}:focus-visible .${PICKER_BUBBLE_CLASS},
    .${PICKER_SEGMENT_CLASS}.${PICKER_ACTIVE_SEGMENT_CLASS} .${PICKER_BUBBLE_CLASS} {
      opacity: 1;
      transform: translateX(-50%) translateY(0);
    }
  `;
  root.appendChild(style);
}

async function sendRuntimeMessage<T>(message: BackgroundRequest): Promise<T> {
  const response: T = await chrome.runtime.sendMessage(message);
  return response;
}

function imageSource(img: HTMLElement): string {
  return targetSource(img);
}

function isEligibleImage(img: HTMLElement): boolean {
  const source = imageSource(img);
  const rect = img.getBoundingClientRect();
  if (
    rect.width < MIN_IMAGE_WIDTH ||
    rect.height < MIN_IMAGE_HEIGHT ||
    rect.width * rect.height < MIN_IMAGE_AREA
  ) {
    return false;
  }
  if (img instanceof HTMLVideoElement) {
    return (
      Boolean(source) &&
      img.readyState >= 2 &&
      img.videoWidth >= MIN_IMAGE_WIDTH &&
      img.videoHeight >= MIN_IMAGE_HEIGHT
    );
  }
  if (!/^https?:\/\//i.test(source)) return false;
  return (
    !(img instanceof HTMLImageElement) ||
    (img.naturalWidth >= MIN_IMAGE_WIDTH &&
      img.naturalHeight >= MIN_IMAGE_HEIGHT)
  );
}

function isElementInViewport(element: HTMLElement): boolean {
  if (!element.isConnected) return false;
  const r = element.getBoundingClientRect();
  if (r.width <= 0 || r.height <= 0) return false;
  const viewport = window.visualViewport;
  const vx = viewport?.offsetLeft || 0;
  const vy = viewport?.offsetTop || 0;
  const vw = viewport?.width || window.innerWidth;
  const vh = viewport?.height || window.innerHeight;
  return r.right > vx && r.left < vx + vw && r.bottom > vy && r.top < vy + vh;
}

function cancelOutOfViewClose(binding: ImageBinding): void {
  if (binding.outOfViewTimer !== null) {
    window.clearTimeout(binding.outOfViewTimer);
    binding.outOfViewTimer = null;
  }
}

function scheduleOutOfViewClose(binding: ImageBinding): void {
  if (binding.uiNodes.size === 0 || binding.button.dataset.loading === "1") {
    cancelOutOfViewClose(binding);
    return;
  }
  if (binding.outOfViewTimer !== null) return;
  binding.outOfViewTimer = window.setTimeout(() => {
    binding.outOfViewTimer = null;
    if (!binding.img.isConnected) return;
    if (
      !isElementInViewport(binding.img) &&
      binding.uiNodes.size > 0 &&
      binding.button.dataset.loading !== "1"
    ) {
      clearBindingUi(binding);
      scheduleLayout();
    }
  }, OUT_OF_VIEW_CLOSE_MS);
}

function captureVideoFrameDataUrl(video: HTMLVideoElement): string {
  const srcWidth = video.videoWidth;
  const srcHeight = video.videoHeight;
  if (srcWidth <= 0 || srcHeight <= 0 || video.readyState < 2) {
    throw new Error("Video frame is not ready yet.");
  }
  const maxEdge = Math.max(srcWidth, srcHeight);
  const scale = maxEdge > VIDEO_FRAME_MAX_EDGE_PX ? VIDEO_FRAME_MAX_EDGE_PX / maxEdge : 1;
  const width = Math.max(1, Math.round(srcWidth * scale));
  const height = Math.max(1, Math.round(srcHeight * scale));
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("Couldn't capture video frame.");
  }
  ctx.drawImage(video, 0, 0, width, height);
  try {
    return canvas.toDataURL("image/jpeg", 0.92);
  } catch {
    throw new Error("This site blocks frame capture on this video.");
  }
}

function clearOutlineCache(binding: ImageBinding): void {
  for (const key of binding.outlineCacheKeys) {
    segmentOutlineCache.delete(key);
  }
  binding.outlineCacheKeys.clear();
}

function trackUiNode(binding: ImageBinding, node: HTMLElement): void {
  binding.uiNodes.add(node);
  node.style.visibility = "hidden";
  portalRoot.appendChild(node);
}

function videoHistorySourceUrl(video: HTMLVideoElement): string {
  const anchor = video.closest<HTMLAnchorElement>("a[href]");
  if (anchor?.href && /^https?:\/\//i.test(anchor.href)) {
    return anchor.href;
  }
  return window.location.href;
}

function lockVideoPause(binding: ImageBinding): void {
  if (!(binding.img instanceof HTMLVideoElement)) return;
  binding.videoCleanup?.();
  const video = binding.img;
  const lockedVideos = new Set<HTMLVideoElement>();
  let enforcing = false;

  const enforcePause = (target: HTMLVideoElement) => {
    if (enforcing) return;
    enforcing = true;
    try {
      target.pause();
    } catch {
      // Ignore pause failures if playback controls are restricted.
    } finally {
      enforcing = false;
    }
  };

  const listeners = new Map<HTMLVideoElement, () => void>();
  const attachVideoLock = (target: HTMLVideoElement) => {
    if (lockedVideos.has(target)) return;
    lockedVideos.add(target);
    const handler = () => enforcePause(target);
    listeners.set(target, handler);
    enforcePause(target);
    target.addEventListener("play", handler);
    target.addEventListener("playing", handler);
    target.addEventListener("loadeddata", handler);
    target.addEventListener("canplay", handler);
  };

  attachVideoLock(video);

  const cardHost =
    video.closest<HTMLElement>("[data-test-id='pin'], article, figure") ||
    video.parentElement;
  let cardObserver: MutationObserver | null = null;
  if (cardHost && typeof MutationObserver !== "undefined") {
    cardObserver = new MutationObserver(() => {
      for (const candidate of cardHost.querySelectorAll("video")) {
        attachVideoLock(candidate);
      }
    });
    cardObserver.observe(cardHost, { childList: true, subtree: true });
  }

  binding.videoCleanup = () => {
    cardObserver?.disconnect();
    for (const [target, handler] of listeners) {
      target.removeEventListener("play", handler);
      target.removeEventListener("playing", handler);
      target.removeEventListener("loadeddata", handler);
      target.removeEventListener("canplay", handler);
    }
    listeners.clear();
    lockedVideos.clear();
  };
}

function getClipBorderRadius(img: HTMLElement, box: RenderBox): string {
  const imgRect = img.getBoundingClientRect();
  let current: Element | null = img;
  for (let depth = 0; current && depth < 12; depth += 1) {
    const css = getComputedStyle(current);
    const tl = css.borderTopLeftRadius;
    const tr = css.borderTopRightRadius;
    const br = css.borderBottomRightRadius;
    const bl = css.borderBottomLeftRadius;
    const hasRadius = [tl, tr, br, bl].some((r) => Boolean(r) && r !== "0px");
    if (hasRadius) {
      const isClipped =
        current === img ||
        css.overflow !== "visible" ||
        css.overflowX !== "visible" ||
        css.overflowY !== "visible";
      if (isClipped) {
        const rect = current.getBoundingClientRect();
        if (
          Math.abs(rect.left - imgRect.left) <= 4 &&
          Math.abs(rect.top - imgRect.top) <= 4 &&
          Math.abs(rect.width - imgRect.width) <= 8 &&
          Math.abs(rect.height - imgRect.height) <= 8
        ) {
          const topClipped = box.top > rect.top + 1;
          const bottomClipped = box.top + box.height < rect.bottom - 1;
          const leftClipped = box.left > rect.left + 1;
          const rightClipped = box.left + box.width < rect.right - 1;
          return `${topClipped || leftClipped ? "0px" : tl} ${topClipped || rightClipped ? "0px" : tr} ${bottomClipped || rightClipped ? "0px" : br} ${bottomClipped || leftClipped ? "0px" : bl}`;
        }
      }
    }
    current = parentElementAcrossRoots(current);
  }
  return "";
}

function clearBindingUi(
  binding: ImageBinding,
  resetButton = true,
  preserveVideoLock = false
): void {
  cancelOutOfViewClose(binding);
  if (!preserveVideoLock) {
    binding.videoCleanup?.();
    binding.videoCleanup = null;
  }
  binding.layout = null;
  for (const node of binding.uiNodes) node.remove();
  binding.uiNodes.clear();
  clearOutlineCache(binding);
  binding.button.style.display = "";
  if (resetButton) resetCutoutButton(binding.button);
}

function removeBinding(binding: ImageBinding): void {
  clearBindingUi(binding);
  binding.button.remove();
  boundImages.delete(binding.img);
  layoutBindings.delete(binding);
  runtimeWindow[RUNTIME_KEY]?.intersectionObserver.unobserve(binding.img);
  runtimeWindow[RUNTIME_KEY]?.resizeObserver.unobserve(binding.img);
}

function bindingHasActiveUi(binding: ImageBinding): boolean {
  return (
    binding.uiNodes.size > 0 ||
    binding.button.dataset.loading === "1" ||
    binding.button.dataset.mode === "copy" ||
    buttonCutouts.has(binding.button)
  );
}


function resolveFocusedTarget(origin: HTMLElement | null): ImageBinding | undefined {
  const previousPointer = pointerPosition;
  pointerPosition = null;
  try {
    const binding = resolveTarget(origin);
    if (binding || !origin) return binding;
    const roots: Array<HTMLElement | ShadowRoot> = [origin];
    if (origin.shadowRoot) roots.push(origin.shadowRoot);
    for (const root of roots) {
      for (const media of root.querySelectorAll("img, video")) {
        const target = resolveTarget(media);
        if (target) return target;
      }
    }
    return undefined;
  } finally {
    pointerPosition = previousPointer;
  }
}

function isTargetVisible(img: HTMLElement, box: RenderBox): boolean {
  const cx = box.left + box.width / 2;
  const cy = box.top + box.height / 2;
  if (paintedAt(img, cx, cy, PORTAL_HOST_ID)) return true;

  const samples: Array<[number, number]> = [
    [box.left + box.width * 0.2, box.top + box.height * 0.2],
    [box.left + box.width * 0.8, box.top + box.height * 0.2],
    [box.left + box.width * 0.2, box.top + box.height * 0.8],
    [box.left + box.width * 0.8, box.top + box.height * 0.8]
  ];
  let visibleCount = 0;
  for (const [px, py] of samples) {
    if (paintedAt(img, px, py, PORTAL_HOST_ID)) {
      visibleCount += 1;
      if (visibleCount >= 2) return true;
    }
  }
  return false;
}

function chooseButtonPosition(
  img: HTMLElement,
  box: RenderBox,
  width: number,
  height: number
): { left: number; top: number } {
  const pad = 10;
  const maxLeft = Math.max(box.left, box.left + box.width - width);
  const maxTop = Math.max(box.top, box.top + box.height - height);
  const clamp = (left: number, top: number) => ({
    left: Math.max(box.left, Math.min(left, maxLeft)),
    top: Math.max(box.top, Math.min(top, maxTop))
  });

  const candidates = [
    clamp(box.left + pad, box.top + pad),
    clamp(box.left + pad, box.top + box.height - height - pad),
    clamp(box.left + box.width - width - pad, box.top + pad),
    clamp(box.left + box.width - width - pad, box.top + box.height - height - pad)
  ];

  for (const pos of candidates) {
    const sampleX = pos.left + Math.min(width / 2, box.width / 2);
    const sampleY = pos.top + Math.min(height / 2, box.height / 2);
    if (paintedAt(img, sampleX, sampleY, PORTAL_HOST_ID)) {
      return pos;
    }
  }
  return candidates[0];
}

function clearOtherActiveUis(activeBinding: ImageBinding): void {
  for (const other of boundImages.values()) {
    if (other === activeBinding) continue;
    if (other.uiNodes.size > 0 && other.button.dataset.loading !== "1") {
      clearBindingUi(other);
    }
  }
}

function scheduleLayout(): void {
  if (layoutFrame) return;
  layoutFrame = window.requestAnimationFrame(() => {
    layoutFrame = 0;
    if (pointerPosition) {
      const top = document.elementsFromPoint(pointerPosition.x, pointerPosition.y)[0];
      if (top?.id !== PORTAL_HOST_ID) hoveredBinding = resolveTargetAt(pointerPosition.x, pointerPosition.y);
    }
    if (!focusedBinding && focusOrigin?.matches(":focus")) {
      focusedBinding = resolveFocusedTarget(focusOrigin);
    }
    for (const binding of layoutBindings) {
      if (!binding.img.isConnected) { removeBinding(binding); continue; }
      refreshBindingSource(binding);
      const inViewport = isElementInViewport(binding.img);
      if (binding.uiNodes.size > 0 && binding.button.dataset.loading !== "1") {
        if (!inViewport) scheduleOutOfViewClose(binding);
        else cancelOutOfViewClose(binding);
      }
      const geometry = targetGeometry(binding.img);
      if (binding === hoveredBinding && !isEligibleImage(binding.img) && !bindingHasActiveUi(binding)) hoveredBinding = undefined;
      let visible = Boolean(geometry && (binding === hoveredBinding || binding === focusedBinding || bindingHasActiveUi(binding)));
      if (geometry && visible) {
        const box = clipBoxForFixedChrome(binding.img, geometry.visible, PORTAL_HOST_ID);
        visible = box.width > 0 && box.height > 0 && isTargetVisible(binding.img, box);
        if (visible) {
          binding.layout?.();
          const secondaryButton = [...binding.uiNodes].find((node) =>
            node.classList.contains(SECONDARY_BUTTON_CLASS)
          );
          let primaryPos: { left: number; top: number } | null = null;
          let primaryHeight = 36;
          for (const node of [binding.button, ...binding.uiNodes]) {
            if (node === binding.button) {
              node.style.maxWidth = `${box.width}px`;
              node.style.maxHeight = `${box.height}px`;
              const width = node.offsetWidth || 36;
              const height = node.offsetHeight || 36;
              primaryHeight = height;
              const secondaryVisible =
                Boolean(secondaryButton) && secondaryButton!.style.display !== "none";
              const secondaryWidth = secondaryVisible ? secondaryButton!.offsetWidth || 36 : 0;
              const secondaryHeight = secondaryVisible ? secondaryButton!.offsetHeight || 36 : 0;
              const stackWidth = Math.max(width, secondaryWidth);
              const stackHeight = secondaryVisible ? height + 6 + secondaryHeight : height;
              const pos = chooseButtonPosition(binding.img, box, stackWidth, stackHeight);
              primaryPos = pos;
              node.style.left = `${pos.left}px`;
              node.style.top = `${pos.top}px`;
            } else if (node === secondaryButton && primaryPos) {
              node.style.maxWidth = `${box.width}px`;
              node.style.maxHeight = `${box.height}px`;
              const secondaryWidth = node.offsetWidth || 36;
              const secondaryHeight = node.offsetHeight || 36;
              const left = Math.max(
                box.left,
                Math.min(primaryPos.left, box.left + box.width - secondaryWidth)
              );
              const top = Math.max(
                box.top,
                Math.min(primaryPos.top + primaryHeight + 6, box.top + box.height - secondaryHeight)
              );
              node.style.left = `${left}px`;
              node.style.top = `${top}px`;
            } else if (node.classList.contains(CLOSE_CLASS) || node.classList.contains(NOTICE_CLASS)) {
              const right = node.classList.contains(CLOSE_CLASS);
              node.style.maxWidth = `${box.width}px`;
              node.style.maxHeight = `${box.height}px`;
              const width = node.offsetWidth || (right ? 30 : 72);
              const height = node.offsetHeight || 33;
              const left = right ? box.left + box.width - width - 8 : parseFloat(node.style.left);
              const top = parseFloat(node.style.top);
              node.style.left = `${Math.max(box.left, Math.min(Number.isFinite(left) ? left : box.left, box.left + box.width - width))}px`;
              node.style.top = `${Math.max(box.top, Math.min(Number.isFinite(top) ? top : box.top, box.top + box.height - height))}px`;
            }
            if (
              node.classList.contains(OVERLAY_CLASS) ||
              node.classList.contains(BBOX_CLASS) ||
              node.classList.contains(PICKER_CLASS) ||
              node.classList.contains(CUTOUT_STAGE_CLASS)
            ) {
              const rect = node.getBoundingClientRect();
              const radius =
                node.dataset.hasFrozenFrame === "1"
                  ? getClipBorderRadius(binding.img, box)
                  : "";
              const roundSuffix = radius ? ` round ${radius}` : "";
              // Clip visual mask/picker layers in screen space without altering the source-to-render transform.
              node.style.clipPath = `inset(${Math.max(0, box.top - rect.top)}px ${Math.max(0, rect.right - box.left - box.width)}px ${Math.max(0, rect.bottom - box.top - box.height)}px ${Math.max(0, box.left - rect.left)}px${roundSuffix})`;
            }
          }
        }
      }
      binding.button.style.visibility = visible ? "" : "hidden";
      for (const node of binding.uiNodes) node.style.visibility = visible ? "" : "hidden";
    }
  });
}

function createBinding(img: HTMLElement): ImageBinding {
  refreshSiteTheme();
  const button = document.createElement("button");
  button.type = "button";
  button.className = BUTTON_CLASS;
  button.style.visibility = "hidden";
  resetCutoutButton(button);
  button.dataset.targetSrc = imageSource(img);
  portalRoot.appendChild(button);
  button.addEventListener("pointerenter", prewarmLocalModel, { once: true });
  button.addEventListener("focus", prewarmLocalModel, { once: true });

  const binding: ImageBinding = {
    img,
    button,
    source: imageSource(img),
    uiNodes: new Set<HTMLElement>(),
    layout: null,
    outOfViewTimer: null,
    videoCleanup: null,
    outlineCacheKeys: new Set<string>()
  };
  boundImages.set(img, binding);
  layoutBindings.add(binding);
  bindImageButton(binding);
  runtimeWindow[RUNTIME_KEY]?.resizeObserver.observe(img);
  runtimeWindow[RUNTIME_KEY]?.intersectionObserver.observe(img);
  scheduleLayout();
  return binding;
}

function getBinding(img: HTMLElement): ImageBinding | undefined {
  return boundImages.get(img);
}

function ensureBinding(img: HTMLElement): ImageBinding {
  return getBinding(img) || createBinding(img);
}

function clearButtonFeedbackTimer(button: HTMLButtonElement): void {
  const timer = buttonFeedbackTimers.get(button);
  if (timer !== undefined) {
    window.clearTimeout(timer);
    buttonFeedbackTimers.delete(button);
  }
}

function setButtonMode(
  button: HTMLButtonElement,
  mode: CutoutButtonMode,
  copyLabel = "Copy PNG"
): void {
  button.dataset.mode = mode;
  delete button.dataset.copyState;
  if (mode === "copy") {
    button.dataset.idleLabel = copyLabel;
    button.innerHTML = COPY_ICON_SVG;
    button.title = copyLabel;
    button.setAttribute("aria-label", copyLabel);
  } else {
    delete button.dataset.idleLabel;
    button.innerHTML = SCISSORS_ICON_SVG;
    button.title = "Cut out clothing";
    button.setAttribute("aria-label", "Cut out clothing");
  }
}

function resetCutoutButton(button: HTMLButtonElement): void {
  clearButtonFeedbackTimer(button);
  button.dataset.loading = "0";
  buttonCutouts.delete(button);
  setButtonMode(button, "cutout");
}

function setCopyButton(
  button: HTMLButtonElement,
  cutout: LocalCutout,
  copyLabel = "Copy PNG"
): void {
  clearButtonFeedbackTimer(button);
  button.dataset.loading = "0";
  buttonCutouts.set(button, cutout);
  setButtonMode(button, "copy", copyLabel);
}

function triggerCutoutDownload(cutout: LocalCutout): void {
  const anchor = document.createElement("a");
  anchor.href = cutout.dataUrl;
  anchor.download = cutout.filename;
  portalRoot.appendChild(anchor);
  anchor.click();
  anchor.remove();
}

async function copyCutoutWithFeedback(
  button: HTMLButtonElement,
  cutout: LocalCutout,
  idleLabel = "Copy PNG"
): Promise<void> {
  clearButtonFeedbackTimer(button);
  button.dataset.loading = "1";
  try {
    await copyPngDataUrlToClipboard(cutout.dataUrl);
    if (buttonCutouts.get(button) !== cutout) return;
    button.dataset.loading = "0";
    button.dataset.copyState = "copied";
    button.innerHTML = CHECK_ICON_SVG;
    button.title = "Copied!";
    button.setAttribute("aria-label", "Copied PNG");
    const timer = window.setTimeout(() => {
      buttonFeedbackTimers.delete(button);
      if (buttonCutouts.get(button) === cutout) {
        delete button.dataset.copyState;
        button.innerHTML = COPY_ICON_SVG;
        button.title = idleLabel;
        button.setAttribute("aria-label", idleLabel);
      }
    }, 1800);
    buttonFeedbackTimers.set(button, timer);
  } catch {
    if (buttonCutouts.get(button) !== cutout) return;
    button.dataset.loading = "0";
    button.dataset.copyState = "failed";
    button.innerHTML = ERROR_ICON_SVG;
    button.title = "Copy failed";
    button.setAttribute("aria-label", "Copy failed");
    const timer = window.setTimeout(() => {
      buttonFeedbackTimers.delete(button);
      if (buttonCutouts.get(button) === cutout) {
        delete button.dataset.copyState;
        button.innerHTML = COPY_ICON_SVG;
        button.title = idleLabel;
        button.setAttribute("aria-label", idleLabel);
      }
    }, 1800);
    buttonFeedbackTimers.set(button, timer);
  }
}

function isInvalidatedContextError(error: unknown): boolean {
  const message =
    typeof error === "string"
      ? error
      : error && typeof error === "object" && "message" in error && typeof (error as { message?: unknown }).message === "string"
        ? (error as { message: string }).message
        : "";
  return /extension context invalidated/i.test(message);
}

function localErrorMessage(error: unknown): string {
  if (isInvalidatedContextError(error)) {
    return "Extension updated — refresh this tab.";
  }

  if (
    error instanceof Error &&
    (error.message === "This site blocks frame capture on this video." ||
      error.message === "Video frame is not ready yet.")
  ) {
    return error.message;
  }

  if (!error || typeof error !== "object") {
    return "Couldn't scan this image. Try again.";
  }

  const candidate = error as {
    code?: unknown;
    error?: { code?: unknown };
  };
  const code = candidate.error?.code ?? candidate.code;
  if (
    typeof code === "string" &&
    Object.prototype.hasOwnProperty.call(LOCAL_ERROR_MESSAGES, code)
  ) {
    return LOCAL_ERROR_MESSAGES[code as LocalErrorCode];
  }
  if (
    error instanceof Error &&
    (error.message === "This site blocks frame capture on this video." ||
      error.message === "Video frame is not ready yet.")
  ) {
    return error.message;
  }
  return "Couldn't scan this image. Try again.";
}

function showErrorNotice(img: HTMLElement, error: unknown): void {
  const message = localErrorMessage(error);
  const binding = getBinding(img);
  if (!binding) {
    window.alert(message);
    return;
  }

  clearBindingUi(binding);
  binding.button.style.display = "none";

  const notice = document.createElement("div");
  notice.className = NOTICE_CLASS;

  const text = document.createElement("div");
  text.className = NOTICE_TEXT_CLASS;
  text.textContent = message;
  notice.appendChild(text);

  const actions = document.createElement("div");
  actions.className = NOTICE_ACTIONS_CLASS;

  const close = document.createElement("button");
  close.type = "button";
  close.className = NOTICE_ACTION_BUTTON_CLASS;
  close.textContent = "Close";
  close.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    binding.uiNodes.delete(notice);
    notice.remove();
    binding.button.style.display = "";
  });
  actions.appendChild(close);

  notice.appendChild(actions);
  trackUiNode(binding, notice);
  binding.layout = () => {
    const box = targetGeometry(img)?.visible || getRenderedImageBox(img);
    notice.style.left = `${box.left + 10}px`;
    notice.style.top = `${Math.max(box.top + 10, box.top + box.height - notice.offsetHeight - 10)}px`;
    notice.style.width = `${Math.max(0, box.width - 44)}px`;
  };
  scheduleLayout();

  requestAnimationFrame(() => {
    notice.classList.add("visible");
  });
}

function showNoGarmentNotice(binding: ImageBinding, segmentation: LocalSegmentation): void {
  clearBindingUi(binding);
  binding.button.style.display = "none";
  const source = binding.source;
  const notice = document.createElement("div");
  notice.className = `${NOTICE_CLASS} visible`;
  notice.setAttribute("role", "status");
  const text = document.createElement("div");
  text.className = NOTICE_TEXT_CLASS;
  text.textContent = "No clothing found.";
  notice.appendChild(text);
  const actions = document.createElement("div");
  actions.className = NOTICE_ACTIONS_CLASS;
  const download = document.createElement("button");
  download.type = "button";
  download.className = NOTICE_ACTION_BUTTON_CLASS;
  download.textContent = "Download original";
  download.addEventListener("click", async () => {
    download.disabled = true;
    try {
      const response = await sendRuntimeMessage<RuntimeResult<{ original: LocalCutout }>>({
        type: "GET_ORIGINAL_IMAGE", segmentationId: segmentation.segmentationId
      });
      if (!response?.ok) throw response;
      if (!notice.isConnected || imageSource(binding.img) !== source) return;
      const anchor = document.createElement("a");
      anchor.href = response.original.dataUrl;
      anchor.download = response.original.filename;
      portalRoot.appendChild(anchor);
      anchor.click();
      anchor.remove();
    } catch (error) {
      if (notice.isConnected) text.textContent = localErrorMessage(error);
    } finally { download.disabled = false; }
  });
  const close = document.createElement("button");
  close.type = "button";
  close.className = NOTICE_ACTION_BUTTON_CLASS;
  close.textContent = "Close";
  close.addEventListener("click", () => { clearBindingUi(binding); scheduleLayout(); });
  actions.append(download, close);
  notice.appendChild(actions);
  trackUiNode(binding, notice);
  binding.layout = () => {
    const box = targetGeometry(binding.img)?.visible;
    if (!box) return;
    notice.style.boxSizing = "border-box";
    notice.style.width = `${Math.max(0, box.width - 16)}px`;
    notice.style.left = `${box.left + 8}px`;
    notice.style.top = `${Math.max(box.top + 8, box.top + box.height - notice.offsetHeight - 8)}px`;
    notice.style.overflow = "auto";
  };
  scheduleLayout();
}

function getRenderedImageBox(img: HTMLElement): RenderBox {
  return targetGeometry(img)?.render || { left: 0, top: 0, width: 0, height: 0 };
}

function applyRenderBox(
  node: HTMLElement,
  img: HTMLElement
): RenderBox {
  const box = getRenderedImageBox(img);
  node.style.left = `${box.left}px`;
  node.style.top = `${box.top}px`;
  node.style.width = `${box.width}px`;
  node.style.height = `${box.height}px`;
  return box;
}

function normalizeSegmentBox(
  segment: LocalClothingSegment,
  segmentation: LocalSegmentation
): SegmentBox {
  const imageWidth =
    Number.isSafeInteger(segmentation.imageWidth) && segmentation.imageWidth > 0
      ? segmentation.imageWidth
      : 1;
  const imageHeight =
    Number.isSafeInteger(segmentation.imageHeight) && segmentation.imageHeight > 0
      ? segmentation.imageHeight
      : 1;
  const fallback = {
    x1: 0,
    y1: 0,
    x2: imageWidth,
    y2: imageHeight
  };

  if (
    !Array.isArray(segment.bbox) ||
    segment.bbox.length !== 4 ||
    segment.bbox.some((value) => !Number.isSafeInteger(value))
  ) {
    return fallback;
  }

  let [x1, y1, x2, y2] = segment.bbox;
  x1 = Math.max(0, Math.min(x1, imageWidth));
  x2 = Math.max(0, Math.min(x2, imageWidth));
  y1 = Math.max(0, Math.min(y1, imageHeight));
  y2 = Math.max(0, Math.min(y2, imageHeight));

  if (x2 <= x1 || y2 <= y1) {
    return fallback;
  }

  return { x1, y1, x2, y2 };
}

async function decodeDataUrlBitmap(dataUrl: string): Promise<ImageBitmap> {
  if (!dataUrl.startsWith("data:")) {
    throw new Error("Mask preview must be a data URL");
  }

  const response = await fetch(dataUrl);
  if (!response.ok) {
    throw new Error("Failed to read local mask preview");
  }
  return createImageBitmap(await response.blob());
}

function createMaskAssetImageData(
  maskImageData: ImageData,
  width: number,
  height: number,
  edgeRadiusPx: number,
  accent: RgbColor
): { outline: ImageData; overlay: ImageData; hitMask: Uint8Array; hasHitPixels: boolean } {
  const source = maskImageData.data;
  const totalPixels = width * height;
  const outline = new Uint8ClampedArray(totalPixels * 4);
  const overlay = new Uint8ClampedArray(totalPixels * 4);
  const edgePx = Math.max(1, Math.round(edgeRadiusPx));
  const edgeRadiusSq = edgePx * edgePx;

  // Pass 1: extract 1-byte mask flags & fill translucent interior overlay in one linear pass.
  const isMask = new Uint8Array(totalPixels);
  let hasHitPixels = false;
  for (let index = 0; index < totalPixels; index += 1) {
    const p = index * 4;
    const r = source[p];
    const g = source[p + 1];
    const b = source[p + 2];
    const maxVal = r > g ? (r > b ? r : b) : g > b ? g : b;
    if (maxVal > 127) {
      isMask[index] = 1;
      hasHitPixels = true;
      overlay[p] = accent.r;
      overlay[p + 1] = accent.g;
      overlay[p + 2] = accent.b;
      overlay[p + 3] = 64;
    }
  }

  // Precompute circular disk offsets once instead of evaluating dx^2 + dy^2 per pixel.
  const diskDx: number[] = [];
  const diskDy: number[] = [];
  for (let dy = -edgePx; dy <= edgePx; dy += 1) {
    const dySq = dy * dy;
    for (let dx = -edgePx; dx <= edgePx; dx += 1) {
      if (dx * dx + dySq <= edgeRadiusSq) {
        diskDx.push(dx);
        diskDy.push(dy);
      }
    }
  }
  const diskLen = diskDx.length;

  // Pass 2: stamp the outline disk ONLY from 1-pixel mask/non-mask boundary transitions
  // (O((W+H)*r^2) instead of O(W*H*r^2) — ~100x faster on high-res garments).
  const isEdge = new Uint8Array(totalPixels);
  for (let y = 0; y < height; y += 1) {
    const row = y * width;
    for (let x = 0; x < width; x += 1) {
      const idx = row + x;
      const m = isMask[idx];
      if (m === 1) {
        const atBorder =
          x === 0 ||
          y === 0 ||
          x === width - 1 ||
          y === height - 1;
        const touchesOutside =
          atBorder ||
          isMask[idx - 1] === 0 ||
          isMask[idx + 1] === 0 ||
          isMask[idx - width] === 0 ||
          isMask[idx + width] === 0;
        if (!touchesOutside) continue;
        isEdge[idx] = 1;
        for (let k = 0; k < diskLen; k += 1) {
          const nx = x + diskDx[k];
          const ny = y + diskDy[k];
          if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
          const nIdx = ny * width + nx;
          if (isMask[nIdx] === 0 || atBorder) {
            isEdge[nIdx] = 1;
          }
        }
      } else {
        const touchesInside =
          (x > 0 && isMask[idx - 1] === 1) ||
          (x < width - 1 && isMask[idx + 1] === 1) ||
          (y > 0 && isMask[idx - width] === 1) ||
          (y < height - 1 && isMask[idx + width] === 1);
        if (!touchesInside) continue;
        for (let k = 0; k < diskLen; k += 1) {
          const nx = x + diskDx[k];
          const ny = y + diskDy[k];
          if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
          const nIdx = ny * width + nx;
          if (isMask[nIdx] === 1) {
            isEdge[nIdx] = 1;
          }
        }
      }
    }
  }

  for (let index = 0; index < totalPixels; index += 1) {
    if (isEdge[index] === 0) continue;
    const p = index * 4;
    outline[p] = accent.r;
    outline[p + 1] = accent.g;
    outline[p + 2] = accent.b;
    outline[p + 3] = 255;
    overlay[p] = accent.r;
    overlay[p + 1] = accent.g;
    overlay[p + 2] = accent.b;
    overlay[p + 3] = 255;
  }

  return {
    outline: new ImageData(outline, width, height),
    overlay: new ImageData(overlay, width, height),
    hitMask: isMask,
    hasHitPixels
  };
}

async function getSegmentOutlineAsset(
  segmentation: LocalSegmentation,
  segment: LocalClothingSegment,
  renderBox: RenderBox,
  accent: RgbColor
): Promise<SegmentMaskAsset | null> {
  if (!segment.maskDataUrl) {
    return null;
  }

  const sourceImageWidth = Math.max(1, segmentation.imageWidth);
  const sourceImageHeight = Math.max(1, segmentation.imageHeight);
  const displayScale = Math.max(
    0.01,
    renderBox.width / sourceImageWidth,
    renderBox.height / sourceImageHeight
  );
  const box = normalizeSegmentBox(segment, segmentation);
  const cropWidth = Math.max(1, box.x2 - box.x1);
  const cropHeight = Math.max(1, box.y2 - box.y1);
  const edgeRadiusSource =
    SEGMENT_OUTLINE_SCREEN_PX / 2 / displayScale;
  const sourcePad = Math.max(
    SEGMENT_OUTLINE_SOURCE_PAD_PX,
    edgeRadiusSource
  );
  const maxCanvasScale =
    (SEGMENT_OUTLINE_MAX_CANVAS_EDGE_PX - 4) /
    Math.max(
      cropWidth + sourcePad * 2,
      cropHeight + sourcePad * 2
    );
  const canvasScale = Math.max(
    Number.EPSILON,
    Math.min(maxCanvasScale, Math.max(1, displayScale))
  );
  const canvasCropWidth = Math.max(1, Math.floor(cropWidth * canvasScale));
  const canvasCropHeight = Math.max(1, Math.floor(cropHeight * canvasScale));
  const edgeRadiusPx = Math.max(
    1,
    Math.round(edgeRadiusSource * canvasScale)
  );
  const canvasPad = Math.max(
    edgeRadiusPx + 1,
    Math.floor(SEGMENT_OUTLINE_SOURCE_PAD_PX * canvasScale)
  );
  const cacheKey = [
    segmentation.segmentationId,
    segment.id,
    canvasCropWidth,
    canvasCropHeight,
    edgeRadiusPx,
    canvasPad,
    accent.r,
    accent.g,
    accent.b
  ].join(":");
  let pendingAsset = segmentOutlineCache.get(cacheKey);

  if (!pendingAsset) {
    pendingAsset = (async () => {
      const bitmap = await decodeDataUrlBitmap(segment.maskDataUrl as string);

      try {
        const canvas = document.createElement("canvas");
        canvas.width = canvasCropWidth + canvasPad * 2;
        canvas.height = canvasCropHeight + canvasPad * 2;

        const context = canvas.getContext("2d", { willReadFrequently: true });
        if (!context) {
          throw new Error("Canvas is unavailable");
        }

        context.drawImage(
          bitmap,
          canvasPad,
          canvasPad,
          canvasCropWidth,
          canvasCropHeight
        );

        const maskImageData = context.getImageData(
          0,
          0,
          canvas.width,
          canvas.height
        );
        const imageData = createMaskAssetImageData(
          maskImageData,
          canvas.width,
          canvas.height,
          edgeRadiusPx,
          accent
        );

        context.clearRect(0, 0, canvas.width, canvas.height);
        context.putImageData(imageData.outline, 0, 0);
        const outlineUrl = canvas.toDataURL("image/png");
        context.clearRect(0, 0, canvas.width, canvas.height);
        context.putImageData(imageData.overlay, 0, 0);

        return {
          outlineUrl,
          overlayUrl: canvas.toDataURL("image/png"),
          sourcePad: SEGMENT_OUTLINE_SOURCE_PAD_PX,
          box,
          cacheKey,
          hitMask: imageData.hitMask,
          hitWidth: canvas.width,
          hitHeight: canvas.height,
          hitPad: canvasPad,
          hasHitPixels: imageData.hasHitPixels
        };
      } finally {
        bitmap.close();
      }
    })();

    segmentOutlineCache.set(cacheKey, pendingAsset);
    void pendingAsset.catch(() => {
      if (segmentOutlineCache.get(cacheKey) === pendingAsset) {
        segmentOutlineCache.delete(cacheKey);
      }
    });
  }

  return pendingAsset;
}

type ReadyCutoutEntry = {
  segment: LocalClothingSegment;
  asset: SegmentMaskAsset | null;
  cutout: LocalCutout;
};

function showCutoutOverlay(
  img: HTMLElement,
  segmentation: LocalSegmentation,
  entries: ReadyCutoutEntry[],
  allCutout: LocalCutout,
  frozenFrameUrl?: string
): void {
  const binding = getBinding(img);
  if (!binding || entries.length === 0) return;

  clearBindingUi(binding, true, Boolean(frozenFrameUrl));
  if (img instanceof HTMLVideoElement && !binding.videoCleanup) {
    lockVideoPause(binding);
  }
  const isMulti = entries.length > 1;

  const stage = document.createElement("div");
  stage.className = isMulti ? `${CUTOUT_STAGE_CLASS} interactive` : CUTOUT_STAGE_CLASS;
  if (frozenFrameUrl) {
    stage.dataset.hasFrozenFrame = "1";
  }
  trackUiNode(binding, stage);

  const frame = document.createElement("div");
  frame.className = PICKER_FRAME_CLASS;
  stage.appendChild(frame);

  if (frozenFrameUrl) {
    const frozenImg = document.createElement("img");
    frozenImg.className = FROZEN_FRAME_CLASS;
    frozenImg.alt = "";
    frozenImg.src = frozenFrameUrl;
    frozenImg.decoding = "sync";
    frozenImg.draggable = false;
    frame.appendChild(frozenImg);
  }

  // Corner Copy + Download buttons: single garment for 1 item, ALL cutout garments for multi-garment.
  const allCopyLabel = isMulti ? "Copy all garments PNG" : "Copy PNG";
  const allDownloadLabel = isMulti ? "Download all garments" : "Download to device";
  binding.button.style.display = "";
  setCopyButton(binding.button, allCutout, allCopyLabel);

  const downloadButton = document.createElement("button");
  downloadButton.type = "button";
  downloadButton.className = SECONDARY_BUTTON_CLASS;
  downloadButton.innerHTML = DOWNLOAD_ICON_SVG;
  downloadButton.title = allDownloadLabel;
  downloadButton.setAttribute("aria-label", allDownloadLabel);
  downloadButton.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    try {
      triggerCutoutDownload(allCutout);
    } catch {
      window.alert("Download failed");
    }
  });
  trackUiNode(binding, downloadButton);

  // Individual per-garment controls (multi-garment only; spawned when the user clicks one garment).
  let itemCopyButton: HTMLButtonElement | null = null;
  let itemDownloadButton: HTMLButtonElement | null = null;
  if (isMulti) {
    itemCopyButton = document.createElement("button");
    itemCopyButton.type = "button";
    itemCopyButton.className = ITEM_COPY_BUTTON_CLASS;
    itemCopyButton.innerHTML = COPY_ICON_SVG;
    itemCopyButton.style.display = "none";
    itemCopyButton.title = "Copy garment PNG";
    itemCopyButton.setAttribute("aria-label", "Copy garment PNG");
    trackUiNode(binding, itemCopyButton);

    itemDownloadButton = document.createElement("button");
    itemDownloadButton.type = "button";
    itemDownloadButton.className = ITEM_DOWNLOAD_BUTTON_CLASS;
    itemDownloadButton.innerHTML = DOWNLOAD_ICON_SVG;
    itemDownloadButton.style.display = "none";
    itemDownloadButton.title = "Download garment to device";
    itemDownloadButton.setAttribute("aria-label", "Download garment to device");
    trackUiNode(binding, itemDownloadButton);
  }

  const close = document.createElement("button");
  close.type = "button";
  close.className = CLOSE_CLASS;
  close.innerHTML = ERROR_ICON_SVG;
  close.title = "Close";
  close.setAttribute("aria-label", "Close");
  trackUiNode(binding, close);

  for (const entry of entries) {
    if (entry.asset) binding.outlineCacheKeys.add(entry.asset.cacheKey);
  }

  const segmentNodes: Array<{
    root: HTMLDivElement;
    cutoutImg: HTMLImageElement;
    outlineImg: HTMLImageElement | null;
    entry: ReadyCutoutEntry;
  }> = entries.map((entry, index) => {
    const root = document.createElement("div");
    root.className = PICKER_SEGMENT_CLASS;
    root.dataset.segmentId = entry.segment.id;
    root.dataset.className = entry.segment.className;
    root.setAttribute("aria-label", `Select ${entry.segment.className} cutout`);
    root.style.zIndex = String(index + 1);

    const clip = document.createElement("div");
    clip.className = PICKER_SEGMENT_CLIP_CLASS;
    root.appendChild(clip);

    const cutoutImg = document.createElement("img");
    cutoutImg.className = PICKER_CUTOUT_CLASS;
    cutoutImg.alt = "";
    cutoutImg.src = entry.cutout.dataUrl;
    cutoutImg.decoding = "async";
    cutoutImg.draggable = false;
    clip.appendChild(cutoutImg);

    let outlineImg: HTMLImageElement | null = null;
    if (entry.asset) {
      outlineImg = document.createElement("img");
      outlineImg.className = PICKER_OUTLINE_CLASS;
      outlineImg.alt = "";
      outlineImg.src = isMulti ? entry.asset.outlineUrl : entry.asset.overlayUrl;
      outlineImg.decoding = "async";
      outlineImg.draggable = false;
      clip.appendChild(outlineImg);
    }

    frame.appendChild(root);
    return { root, cutoutImg, outlineImg, entry };
  });

  let selectedIndex: number | null = null;
  let hoveredIndex: number | null = null;

  const hitTestSegmentAt = (clientX: number, clientY: number): number | null => {
    const renderBox = getRenderedImageBox(img);
    if (renderBox.width <= 0 || renderBox.height <= 0) return null;
    const srcX =
      ((clientX - renderBox.left) / renderBox.width) *
      Math.max(1, segmentation.imageWidth);
    const srcY =
      ((clientY - renderBox.top) / renderBox.height) *
      Math.max(1, segmentation.imageHeight);

    // Check from smallest-area garment (highest index) to largest-area garment (0).
    for (let index = entries.length - 1; index >= 0; index -= 1) {
      const entry = entries[index];
      const box = entry.asset?.box || normalizeSegmentBox(entry.segment, segmentation);
      if (srcX < box.x1 || srcX > box.x2 || srcY < box.y1 || srcY > box.y2) {
        continue;
      }
      const asset = entry.asset;
      if (asset && asset.hasHitPixels && asset.hitWidth > 0 && asset.hitHeight > 0) {
        const cropW = Math.max(1, box.x2 - box.x1);
        const cropH = Math.max(1, box.y2 - box.y1);
        const innerW = Math.max(1, asset.hitWidth - asset.hitPad * 2);
        const innerH = Math.max(1, asset.hitHeight - asset.hitPad * 2);
        const hx = Math.max(
          0,
          Math.min(
            asset.hitWidth - 1,
            Math.floor(asset.hitPad + ((srcX - box.x1) / cropW) * innerW)
          )
        );
        const hy = Math.max(
          0,
          Math.min(
            asset.hitHeight - 1,
            Math.floor(asset.hitPad + ((srcY - box.y1) / cropH) * innerH)
          )
        );
        if (asset.hitMask[hy * asset.hitWidth + hx] === 1) {
          return index;
        }
        continue;
      }
      return index;
    }
    return null;
  };

  const syncSegmentVisuals = () => {
    stage.classList.toggle(PICKER_HAS_HOVER_CLASS, isMulti && hoveredIndex !== null);
    segmentNodes.forEach((node, idx) => {
      const isHovered = isMulti && idx === hoveredIndex;
      const isSelected = isMulti && idx === selectedIndex;
      node.root.classList.toggle(PICKER_HOVERED_SEGMENT_CLASS, isHovered);
      node.root.classList.toggle(PICKER_ACTIVE_SEGMENT_CLASS, isSelected);
      if (node.outlineImg && node.entry.asset) {
        node.outlineImg.src =
          !isMulti || isSelected
            ? node.entry.asset.overlayUrl
            : node.entry.asset.outlineUrl;
      }
    });
  };

  const selectIndividualEntry = (index: number) => {
    if (!isMulti || index < 0 || index >= entries.length) return;
    if (!itemCopyButton || !itemDownloadButton) return;
    selectedIndex = index;
    const active = entries[selectedIndex];
    buttonCutouts.set(itemCopyButton, active.cutout);
    itemCopyButton.style.display = "";
    itemDownloadButton.style.display = "";
    itemCopyButton.classList.add("visible");
    itemDownloadButton.classList.add("visible");
    syncSegmentVisuals();
    scheduleLayout();
    void copyCutoutWithFeedback(itemCopyButton, active.cutout, "Copy garment PNG");
  };

  if (isMulti) {
    frame.addEventListener("pointermove", (event) => {
      const hit = hitTestSegmentAt(event.clientX, event.clientY);
      frame.style.cursor = hit !== null ? "pointer" : "";
      if (hit !== hoveredIndex) {
        hoveredIndex = hit;
        syncSegmentVisuals();
      }
    });

    frame.addEventListener("pointerleave", () => {
      frame.style.cursor = "";
      if (hoveredIndex !== null) {
        hoveredIndex = null;
        syncSegmentVisuals();
      }
    });

    frame.addEventListener("click", (event) => {
      const hit = hitTestSegmentAt(event.clientX, event.clientY);
      if (hit === null) return;
      event.preventDefault();
      event.stopPropagation();
      selectIndividualEntry(hit);
    });

    itemCopyButton?.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      if (selectedIndex === null || !itemCopyButton) return;
      const active = entries[selectedIndex];
      if (!active) return;
      void copyCutoutWithFeedback(itemCopyButton, active.cutout, "Copy garment PNG");
    });

    itemDownloadButton?.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      if (selectedIndex === null) return;
      const active = entries[selectedIndex];
      if (!active) return;
      try {
        triggerCutoutDownload(active.cutout);
      } catch {
        window.alert("Download failed");
      }
    });
  }

  close.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    clearBindingUi(binding);
  });

  binding.layout = () => {
    const renderBox = applyRenderBox(frame, img);
    const scaleX = renderBox.width / Math.max(1, segmentation.imageWidth);
    const scaleY = renderBox.height / Math.max(1, segmentation.imageHeight);

    segmentNodes.forEach((node) => {
      const layout = buildSegmentLayout(
        segmentation,
        renderBox,
        node.entry.segment,
        node.entry.asset
      );
      node.root.style.left = `${layout.wrapperLeft}px`;
      node.root.style.top = `${layout.wrapperTop}px`;
      node.root.style.width = `${layout.wrapperWidth}px`;
      node.root.style.height = `${layout.wrapperHeight}px`;

      // Scale gracefully by ~7px per edge regardless of garment size so huge dresses stay crisp
      const maxEdge = Math.max(layout.wrapperWidth, layout.wrapperHeight, 1);
      const hoverScale = Math.min(1.08, Math.max(1.025, 1 + 14 / maxEdge));
      node.root.style.setProperty("--fitryon-hover-scale", hoverScale.toFixed(4));

      const padX =
        Math.max(node.entry.asset?.sourcePad || 0, SEGMENT_OUTLINE_SOURCE_PAD_PX) *
        scaleX;
      const padY =
        Math.max(node.entry.asset?.sourcePad || 0, SEGMENT_OUTLINE_SOURCE_PAD_PX) *
        scaleY;
      node.cutoutImg.style.left = `${padX}px`;
      node.cutoutImg.style.top = `${padY}px`;
      node.cutoutImg.style.width = `${Math.max(1, layout.wrapperWidth - padX * 2)}px`;
      node.cutoutImg.style.height = `${Math.max(1, layout.wrapperHeight - padY * 2)}px`;
    });

    if (
      isMulti &&
      selectedIndex !== null &&
      itemCopyButton &&
      itemDownloadButton &&
      itemCopyButton.style.display !== "none"
    ) {
      const active = entries[selectedIndex];
      const box = active.asset?.box || normalizeSegmentBox(active.segment, segmentation);
      const visible = targetGeometry(img)?.visible || renderBox;
      const centerX = renderBox.left + ((box.x1 + box.x2) / 2) * scaleX;
      const centerY = renderBox.top + ((box.y1 + box.y2) / 2) * scaleY;
      const btnSize = 34;
      const gap = 6;
      const stackH = btnSize * 2 + gap;
      const pad = 8;
      const minLeft = visible.left + pad;
      const maxLeft = Math.max(minLeft, visible.left + visible.width - btnSize - pad);
      const minTop = visible.top + pad;
      const maxTop = Math.max(minTop, visible.top + visible.height - stackH - pad);
      const left = Math.max(minLeft, Math.min(centerX - btnSize / 2, maxLeft));
      const top = Math.max(minTop, Math.min(centerY - stackH / 2, maxTop));
      itemCopyButton.style.left = `${left}px`;
      itemCopyButton.style.top = `${top}px`;
      itemDownloadButton.style.left = `${left}px`;
      itemDownloadButton.style.top = `${top + btnSize + gap}px`;
    }

    close.style.left = `${renderBox.left + renderBox.width - 38}px`;
    close.style.top = `${renderBox.top + 8}px`;
  };

  syncSegmentVisuals();
  scheduleLayout();

  requestAnimationFrame(() => {
    downloadButton.classList.add("visible");
    close.classList.add("visible");
  });
}

function buildSegmentLayout(
  segmentation: LocalSegmentation,
  renderBox: RenderBox,
  segment: LocalClothingSegment,
  asset: SegmentMaskAsset | null
): PickerSegmentLayout {
  const box = asset?.box || normalizeSegmentBox(segment, segmentation);
  const sourceImageWidth = Math.max(1, segmentation.imageWidth || 1);
  const sourceImageHeight = Math.max(1, segmentation.imageHeight || 1);
  const scaleX = renderBox.width / sourceImageWidth;
  const scaleY = renderBox.height / sourceImageHeight;
  const sourcePad = Math.max(asset?.sourcePad || 0, SEGMENT_OUTLINE_SOURCE_PAD_PX);
  const padX = sourcePad * scaleX;
  const padY = sourcePad * scaleY;
  const left = box.x1 * scaleX;
  const top = box.y1 * scaleY;
  const width = Math.max(1, (box.x2 - box.x1) * scaleX);
  const height = Math.max(1, (box.y2 - box.y1) * scaleY);

  return {
    box,
    wrapperLeft: left - padX,
    wrapperTop: top - padY,
    wrapperWidth: width + padX * 2,
    wrapperHeight: height + padY * 2
  };
}

async function showInstantCutouts(
  img: HTMLElement,
  segmentation: LocalSegmentation,
  sourceAtOpen: string,
  historySourceUrl: string,
  frozenFrameUrl?: string
): Promise<void> {
  const binding = getBinding(img);
  if (!binding) return;
  if (segmentation.segments.some(isFullImageFallbackSegment)) {
    showNoGarmentNotice(binding, segmentation);
    return;
  }

  const segments = segmentation.segments
    .filter(
      (segment) =>
        Boolean(segment.id) &&
        !isFullImageFallbackSegment(segment) &&
        Boolean(segment.maskDataUrl)
    )
    .sort((a, b) => {
      const boxA = normalizeSegmentBox(a, segmentation);
      const boxB = normalizeSegmentBox(b, segmentation);
      const areaA = (boxA.x2 - boxA.x1) * (boxA.y2 - boxA.y1);
      const areaB = (boxB.x2 - boxB.x1) * (boxB.y2 - boxB.y1);
      return areaB - areaA;
    });

  if (segments.length === 0) {
    throw new Error("No clothing segments found for this image.");
  }

  const theme = refreshSiteTheme(true);
  const initialRenderBox = getRenderedImageBox(img);
  const [cutoutsResponse, assets] = await Promise.all([
    sendRuntimeMessage<
      RuntimeResult<{ cutouts: LocalSegmentCutout[]; combinedCutout?: LocalCutout }>
    >({
      type: "CREATE_LOCAL_CUTOUTS",
      segmentationId: segmentation.segmentationId,
      segmentIds: segments.map((segment) => segment.id),
      originalImageUrl: historySourceUrl,
      sourcePageUrl: window.location.href
    }),
    Promise.all(
      segments.map((segment) =>
        getSegmentOutlineAsset(segmentation, segment, initialRenderBox, theme.accent)
      )
    )
  ]);

  if (!cutoutsResponse?.ok) {
    throw cutoutsResponse;
  }
  const sourceStale = !(img instanceof HTMLVideoElement) && imageSource(img) !== sourceAtOpen;
  if (!img.isConnected || sourceStale) {
    binding.videoCleanup?.();
    binding.videoCleanup = null;
    for (const asset of assets) {
      if (asset) segmentOutlineCache.delete(asset.cacheKey);
    }
    return;
  }

  const cutoutBySegmentId = new Map<string, LocalCutout>();
  for (const item of cutoutsResponse.cutouts) {
    cutoutBySegmentId.set(item.segmentId, item.cutout);
  }

  const entries: ReadyCutoutEntry[] = [];
  segments.forEach((segment, index) => {
    const cutout = cutoutBySegmentId.get(segment.id);
    if (!cutout) return;
    entries.push({
      segment,
      asset: assets[index] ?? null,
      cutout
    });
  });

  if (entries.length === 0) {
    throw new Error("Failed to create clothing cutouts.");
  }

  const allCutout = cutoutsResponse.combinedCutout ?? entries[0].cutout;
  showCutoutOverlay(img, segmentation, entries, allCutout, frozenFrameUrl);
}

async function openPickerForImage(binding: ImageBinding): Promise<void> {
  const { img, button } = binding;
  const src = imageSource(img);
  if (!src) return;

  refreshSiteTheme(true);
  clearOtherActiveUis(binding);
  clearBindingUi(binding);
  button.dataset.targetSrc = src;
  button.dataset.loading = "1";
  button.innerHTML = SPINNER_ICON_SVG;

  try {
    let response: RuntimeResult<{ segmentation: LocalSegmentation }>;
    let historySourceUrl = src;
    let frozenFrameUrl: string | undefined;

    if (img instanceof HTMLVideoElement) {
      lockVideoPause(binding);
      const frameDataUrl = captureVideoFrameDataUrl(img);
      frozenFrameUrl = frameDataUrl;
      historySourceUrl = videoHistorySourceUrl(img);
      response = await sendRuntimeMessage<
        RuntimeResult<{ segmentation: LocalSegmentation }>
      >({
        type: "GET_SEGMENTS",
        imageDataUrl: frameDataUrl,
        clothingImageUrl: historySourceUrl
      });
    } else {
      response = await sendRuntimeMessage<
        RuntimeResult<{ segmentation: LocalSegmentation }>
      >({
        type: "GET_SEGMENTS",
        clothingImageUrl: src
      });
    }

    if (!response?.ok) throw response;
    const sourceStale = !(img instanceof HTMLVideoElement) && imageSource(img) !== src;
    if (!img.isConnected || sourceStale) {
      binding.videoCleanup?.();
      binding.videoCleanup = null;
      return;
    }
    await showInstantCutouts(img, response.segmentation, src, historySourceUrl, frozenFrameUrl);
  } catch (error) {
    const sourceStale = !(img instanceof HTMLVideoElement) && imageSource(img) !== src;
    if (!img.isConnected || sourceStale) {
      binding.videoCleanup?.();
      binding.videoCleanup = null;
      return;
    }
    resetCutoutButton(button);
    showErrorNotice(img, error);
  }
}

function bindImageButton(binding: ImageBinding): void {
  const { button } = binding;
  button.addEventListener("click", async (event) => {
    event.preventDefault();
    event.stopPropagation();
    if (button.dataset.loading === "1") return;

    if (button.dataset.mode === "copy") {
      const cutout = buttonCutouts.get(button);
      if (!cutout) {
        resetCutoutButton(button);
        return;
      }
      const idleLabel = button.dataset.idleLabel || "Copy PNG";
      await copyCutoutWithFeedback(button, cutout, idleLabel);
      return;
    }

    if (!binding.img.isConnected) {
      removeBinding(binding);
      return;
    }
    await openPickerForImage(binding);
  });
}

function refreshBindingSource(binding: ImageBinding): void {
  const nextSource = imageSource(binding.img);
  if (binding.source === nextSource) return;
  binding.source = nextSource;
  binding.button.dataset.targetSrc = nextSource;
  // MSE video players frequently swap blob: URLs on quality/loop changes; keep an active frozen-frame scan/overlay intact.
  if (binding.img instanceof HTMLVideoElement && bindingHasActiveUi(binding)) {
    try {
      binding.img.pause();
    } catch {
      // Ignore pause failures if playback controls are restricted.
    }
    return;
  }
  clearBindingUi(binding);
}

function resolveCandidateElement(
  candidate: Element,
  overlaysAbove: readonly Element[],
  point: { x: number; y: number } | null
): ImageBinding | undefined {
  if (!(candidate instanceof HTMLElement)) return undefined;
  if (candidate.shadowRoot) observeRoot(candidate.shadowRoot);
  if (!(candidate instanceof HTMLImageElement) && !(candidate instanceof HTMLVideoElement)) {
    const rect = candidate.getBoundingClientRect();
    if (
      rect.width < MIN_IMAGE_WIDTH ||
      rect.height < MIN_IMAGE_HEIGHT ||
      rect.width * rect.height < MIN_IMAGE_AREA ||
      !prepareBackground(candidate, scheduleLayout)
    ) {
      return undefined;
    }
  }
  if (!isEligibleImage(candidate)) return undefined;
  const geometry = targetGeometry(candidate);
  if (!geometry) return undefined;
  if (overlaysAbove.some((overlay) => !isBenignCardOverlay(overlay, candidate))) {
    return undefined;
  }
  if (!point && !isTargetVisible(candidate, geometry.visible)) {
    return undefined;
  }
  const binding = ensureBinding(candidate);
  layoutBindings.add(binding);
  return binding;
}

function resolveTargetAt(x: number, y: number): ImageBinding | undefined {
  const stack = elementsStackAt(document, x, y, PORTAL_HOST_ID);
  const overlaysAbove: Element[] = [];
  const point = { x, y };

  for (const candidate of stack) {
    if (candidate.shadowRoot) observeRoot(candidate.shadowRoot);

    const direct = resolveCandidateElement(candidate, overlaysAbove, point);
    if (direct) return direct;

    if (candidate !== document.body && candidate !== document.documentElement) {
      const descendants = candidate.querySelectorAll("img, video");
      if (
        descendants.length > 0 &&
        (candidate.matches("a, [role='link'], [role='button'], figure, article, picture") ||
          descendants.length <= 4)
      ) {
        for (const media of [...descendants].reverse()) {
          if (getComputedStyle(media).pointerEvents !== "none") continue;
          const geometry = targetGeometry(media as HTMLElement);
          if (!geometry) continue;
          const box = geometry.visible;
          if (x < box.left || x > box.left + box.width || y < box.top || y > box.top + box.height) continue;
          const nested = resolveCandidateElement(media, overlaysAbove, point);
          if (nested) return nested;
        }
      }
    }

    overlaysAbove.push(candidate);
  }
  return undefined;
}

function resolveTarget(start: Element | undefined | null): ImageBinding | undefined {
  if (!start || start.id === PORTAL_HOST_ID) return undefined;
  for (let element: Element | null = start; element; element = parentElementAcrossRoots(element)) {
    const binding = resolveCandidateElement(element, [], null);
    if (binding) return binding;
  }
  return undefined;
}

function scanAddedSubtree(node: Node): void {
  if (!(node instanceof Element) || node.id === PORTAL_HOST_ID) return;
  if (node.shadowRoot) observeRoot(node.shadowRoot);
  for (const element of node.querySelectorAll("*")) {
    if (element.shadowRoot) observeRoot(element.shadowRoot);
  }
}

function findImageByUrl(url: string): HTMLImageElement | undefined {
  let normalizedTarget: string;
  try { normalizedTarget = new URL(url, document.baseURI).href; }
  catch { return undefined; }
  scanAddedSubtree(document.documentElement);
  for (const root of observedRoots) {
    for (const img of root.querySelectorAll("img")) {
      if ([img.currentSrc, img.src].some(source => source === normalizedTarget)) return img;
    }
  }
  return undefined;
}

function initializePortal(): void {
  runtimeWindow[RUNTIME_KEY]?.cleanup();
  document.getElementById(PORTAL_HOST_ID)?.remove();

  const host = document.createElement("div");
  host.id = PORTAL_HOST_ID;
  host.style.cssText = "all: initial !important; display: block !important; position: fixed !important; inset: 0 !important; z-index: 2147483647 !important; pointer-events: none !important; contain: layout style !important;";
  portalHost = host;
  portalRoot = host.attachShadow({ mode: "open" });
  ensureStyles(portalRoot);
  document.documentElement.appendChild(host);
  refreshSiteTheme(true);

  const resizeObserver = new ResizeObserver(scheduleLayout);
  const intersectionObserver = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      const binding = boundImages.get(entry.target as HTMLElement);
      if (!binding) continue;
      if (entry.isIntersecting) {
        layoutBindings.add(binding);
        cancelOutOfViewClose(binding);
      } else {
        layoutBindings.delete(binding);
        binding.button.style.visibility = "hidden";
        for (const node of binding.uiNodes) node.style.visibility = "hidden";
        scheduleOutOfViewClose(binding);
      }
    }
    scheduleLayout();
  });
  const mutationOptions: MutationObserverInit = {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ["src", "srcset", "sizes", "media", "class", "style", "hidden", "open", "width", "height"]
  };
  const detachRootListeners = (root: Document | ShadowRoot) => {
    root.removeEventListener("load", loadListener, true);
    root.removeEventListener("scroll", scheduleLayout, true);
    root.removeEventListener("transitionend", scheduleLayout, true);
    root.removeEventListener("animationend", scheduleLayout, true);
  };
  const mutationObserver = new MutationObserver((mutations) => {
    for (const mutation of mutations) {
      if (mutation.type === "childList") mutation.addedNodes.forEach(scanAddedSubtree);
    }
    if (mutations.some(mutation => mutation.removedNodes.length > 0)) {
      let removedRoot = false;
      for (const root of observedRoots) {
        if (root instanceof ShadowRoot && !root.host.isConnected) {
          detachRootListeners(root);
          observedRoots.delete(root);
          removedRoot = true;
        }
      }
      if (removedRoot) {
        mutationObserver.disconnect();
        for (const root of observedRoots) mutationObserver.observe(root, mutationOptions);
      }
      if (focusOrigin && !focusOrigin.isConnected) focusOrigin = null;
      if (focusedBinding && !focusedBinding.img.isConnected) focusedBinding = undefined;
      if (hoveredBinding && !hoveredBinding.img.isConnected) hoveredBinding = undefined;
    }
    for (const binding of boundImages.values()) {
      if (!binding.img.isConnected) removeBinding(binding);
      else {
        refreshBindingSource(binding);
        if (
          !(binding.img instanceof HTMLImageElement) &&
          !(binding.img instanceof HTMLVideoElement)
        ) {
          prepareBackground(binding.img, scheduleLayout);
        }
      }
    }
    scheduleLayout();
  });

  const messageListener = (message: { type?: string; originalUrl?: unknown }) => {
    if (message?.type !== "FITRYON_OPEN_PICKER") return;
    const target = typeof message.originalUrl === "string"
      ? findImageByUrl(message.originalUrl)
      : undefined;
    if (!target) {
      window.alert("This image is no longer available on the page.");
      return;
    }
    const binding = ensureBinding(target);
    binding.source = imageSource(target);
    binding.button.dataset.targetSrc = binding.source;
    void openPickerForImage(binding);
  };

  const loadListener = () => scheduleLayout();
  const pointerListener = (event: PointerEvent) => {
    pointerPosition = { x: event.clientX, y: event.clientY };
    const path = event.composedPath();
    if (!path.includes(host)) hoveredBinding = resolveTargetAt(event.clientX, event.clientY);
    scheduleLayout();
  };
  const outsidePointerDownListener = (event: PointerEvent) => {
    if (event.composedPath().includes(host)) return;
    let dismissed = false;
    for (const binding of boundImages.values()) {
      const hasDismissibleUi = [...binding.uiNodes].some(
        (node) =>
          (node.classList.contains(PICKER_CLASS) && !node.classList.contains(PICKER_BUSY_CLASS)) ||
          node.classList.contains(NOTICE_CLASS)
      );
      if (hasDismissibleUi && binding.button.dataset.loading !== "1") {
        clearBindingUi(binding);
        dismissed = true;
      }
    }
    if (dismissed) scheduleLayout();
  };
  const leaveListener = () => { pointerPosition = null; hoveredBinding = undefined; scheduleLayout(); };
  const focusListener = (event: FocusEvent) => {
    const path = event.composedPath();
    if (path.includes(host)) {
      focusedBinding = [...boundImages.values()].find(binding => path.includes(binding.button) || [...binding.uiNodes].some(node => path.includes(node)));
    } else {
      focusOrigin = path.find(node => node instanceof HTMLElement) as HTMLElement | undefined || null;
      focusedBinding = resolveFocusedTarget(focusOrigin);
    }
    scheduleLayout();
  };
  const blurListener = (event: FocusEvent) => {
    if (!event.relatedTarget) { focusedBinding = undefined; scheduleLayout(); }
  };
  const keyListener = (event: KeyboardEvent) => {
    if (event.key === "Escape") {
      let dismissed = false;
      for (const binding of boundImages.values()) {
        if (binding.uiNodes.size > 0 && binding.button.dataset.loading !== "1") {
          clearBindingUi(binding);
          dismissed = true;
        }
      }
      if (dismissed) scheduleLayout();
      return;
    }
    if (event.key !== "Tab" || !focusedBinding || focusedBinding.button.style.visibility === "hidden") return;
    if (!event.shiftKey && !event.composedPath().includes(host)) {
      event.preventDefault(); focusedBinding.button.focus();
    } else if (event.composedPath().includes(focusedBinding.button) && focusOrigin?.isConnected) {
      if (event.shiftKey) event.preventDefault();
      // Forward Tab continues naturally from the page card, not the portal at document end.
      focusOrigin.focus();
    }
  };
  observeRoot = (root) => {
    if (root === portalRoot || observedRoots.has(root)) return;
    observedRoots.add(root);
    mutationObserver.observe(root, mutationOptions);
    root.addEventListener("load", loadListener, true);
    root.addEventListener("scroll", scheduleLayout, true);
    root.addEventListener("transitionend", scheduleLayout, true);
    root.addEventListener("animationend", scheduleLayout, true);
    for (const element of root.querySelectorAll("*")) {
      if (element.id !== PORTAL_HOST_ID && element.shadowRoot) observeRoot(element.shadowRoot);
    }
  };

  const visualViewport = window.visualViewport;
  const cleanup = () => {
    mutationObserver.disconnect();
    intersectionObserver.disconnect();
    for (const root of observedRoots) detachRootListeners(root);
    observedRoots.clear();
    document.removeEventListener("pointermove", pointerListener, true);
    document.removeEventListener("pointerover", pointerListener, true);
    document.removeEventListener("pointerdown", outsidePointerDownListener, true);
    document.removeEventListener("pointerleave", leaveListener);
    document.removeEventListener("focusin", focusListener, true);
    document.removeEventListener("focusout", blurListener, true);
    document.removeEventListener("keydown", keyListener, true);
    hoveredBinding = focusedBinding = undefined;
    pointerPosition = null;
    resizeObserver.disconnect();
    window.removeEventListener("resize", scheduleLayout);
    window.removeEventListener("scroll", scheduleLayout, true);
    document.removeEventListener("load", loadListener, true);
    visualViewport?.removeEventListener("resize", scheduleLayout);
    visualViewport?.removeEventListener("scroll", scheduleLayout);
    chrome.runtime.onMessage.removeListener(messageListener);
    if (layoutFrame) window.cancelAnimationFrame(layoutFrame);
    layoutFrame = 0;
    for (const binding of Array.from(boundImages.values())) removeBinding(binding);
    boundImages.clear();
    segmentOutlineCache.clear();
    host.remove();
    if (portalHost === host) {
      portalHost = null;
    }
    if (runtimeWindow[RUNTIME_KEY]?.host === host) {
      delete runtimeWindow[RUNTIME_KEY];
    }
  };

  runtimeWindow[RUNTIME_KEY] = {
    host,
    root: portalRoot,
    bindings: boundImages,
    resizeObserver,
    mutationObserver,
    intersectionObserver,
    cleanup
  };

  chrome.runtime.onMessage.addListener(messageListener);
  window.addEventListener("resize", scheduleLayout);
  window.addEventListener("scroll", scheduleLayout, true);
  document.addEventListener("load", loadListener, true);
  visualViewport?.addEventListener("resize", scheduleLayout);
  visualViewport?.addEventListener("scroll", scheduleLayout);
  document.addEventListener("pointermove", pointerListener, true);
  document.addEventListener("pointerover", pointerListener, true);
  document.addEventListener("pointerdown", outsidePointerDownListener, true);
  document.addEventListener("pointerleave", leaveListener);
  document.addEventListener("focusin", focusListener, true);
  document.addEventListener("focusout", blurListener, true);
  document.addEventListener("keydown", keyListener, true);
  observeRoot(document);
  scheduleLayout();
}

initializePortal();
