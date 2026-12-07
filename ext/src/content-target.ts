export type RenderBox = { left: number; top: number; width: number; height: number };
export type TargetGeometry = { render: RenderBox; visible: RenderBox };
type BackgroundAsset = { source: string; image: HTMLImageElement };
const backgrounds = new WeakMap<HTMLElement, BackgroundAsset>();

export function parentElementAcrossRoots(element: Element): Element | null {
  return element.assignedSlot || element.parentElement || (element.getRootNode() instanceof ShadowRoot ? (element.getRootNode() as ShadowRoot).host : null);
}

export function intersectBoxes(a: RenderBox, b: RenderBox): RenderBox {
  const left = Math.max(a.left, b.left);
  const top = Math.max(a.top, b.top);
  return { left, top, width: Math.max(0, Math.min(a.left + a.width, b.left + b.width) - left), height: Math.max(0, Math.min(a.top + a.height, b.top + b.height) - top) };
}

function backgroundSource(element: HTMLElement): string {
  const style = getComputedStyle(element);
  const match = /^url\((?:"([^"\n]+)"|'([^'\n]+)'|([^()\s]+))\)$/.exec(style.backgroundImage);
  if (!match || !/^no-repeat(?: no-repeat)?$/.test(style.backgroundRepeat) || !['', 'scroll'].includes(style.backgroundAttachment) || !['', 'normal'].includes(style.backgroundBlendMode)) return '';
  if (!['', 'border-box', 'padding-box', 'content-box'].includes(style.backgroundOrigin) ||
      !['', 'border-box', 'padding-box', 'content-box'].includes(style.backgroundClip)) return '';
  try {
    const url = new URL(match[1] || match[2] || match[3], document.baseURI);
    return /^https?:$/.test(url.protocol) ? url.href : '';
  } catch { return ''; }
}

export function targetSource(element: HTMLElement): string {
  if (element instanceof HTMLImageElement) return element.currentSrc || element.src;
  if (element instanceof HTMLVideoElement) return element.currentSrc || element.src || element.poster || '';
  return backgroundSource(element);
}

export function prepareBackground(element: HTMLElement, changed: () => void): boolean {
  const source = backgroundSource(element);
  if (!source) return false;
  if (backgrounds.get(element)?.source !== source) {
    const image = new Image();
    backgrounds.set(element, { source, image });
    image.onload = changed;
    image.onerror = changed;
    image.src = source;
  }
  return true;
}

function length(token: string, reference: number, scale = 1): number | null {
  if (/^-?\d*\.?\d+%$/.test(token)) return parseFloat(token) * reference / 100;
  if (/^-?\d*\.?\d+px$/.test(token) || token === '0') return parseFloat(token) * scale;
  return null;
}

function position(value: string, freeX: number, freeY: number, scaleX: number, scaleY: number): [number, number] | null {
  let tokens = value.trim().split(/\s+/);
  if (tokens.length === 1) tokens = /^(top|bottom)$/.test(tokens[0]) ? ['center', tokens[0]] : [tokens[0], 'center'];
  if (tokens.length !== 2) return null;
  if (/^(top|bottom)$/.test(tokens[0]) || /^(left|right)$/.test(tokens[1])) tokens.reverse();
  const axis = (token: string, free: number, start: string, end: string, scale: number) => token === start ? 0 : token === end ? free : token === 'center' ? free / 2 : length(token, free, scale);
  const x = axis(tokens[0], freeX, 'left', 'right', scaleX);
  const y = axis(tokens[1], freeY, 'top', 'bottom', scaleY);
  return x === null || y === null ? null : [x, y];
}

function insetBox(element: HTMLElement, style: CSSStyleDeclaration, padding: boolean): RenderBox {
  const rect = element.getBoundingClientRect();
  const sx = element.offsetWidth ? rect.width / element.offsetWidth : 1;
  const sy = element.offsetHeight ? rect.height / element.offsetHeight : 1;
  const value = (name: string) => parseFloat(style.getPropertyValue(name)) || 0;
  const l = (value('border-left-width') + (padding ? value('padding-left') : 0)) * sx;
  const r = (value('border-right-width') + (padding ? value('padding-right') : 0)) * sx;
  const t = (value('border-top-width') + (padding ? value('padding-top') : 0)) * sy;
  const b = (value('border-bottom-width') + (padding ? value('padding-bottom') : 0)) * sy;
  return { left: rect.left + l, top: rect.top + t, width: Math.max(0, rect.width - l - r), height: Math.max(0, rect.height - t - b) };
}

export function targetGeometry(element: HTMLElement): TargetGeometry | null {
  if (!element.isConnected) return null;
  const style = getComputedStyle(element);
  const isImage = element instanceof HTMLImageElement;
  const isVideo = element instanceof HTMLVideoElement;
  const isMedia = isImage || isVideo;
  let naturalWidth = 0;
  let naturalHeight = 0;
  if (isImage) {
    naturalWidth = element.naturalWidth;
    naturalHeight = element.naturalHeight;
  } else if (isVideo) {
    naturalWidth = element.videoWidth;
    naturalHeight = element.videoHeight;
  } else {
    const bg = backgrounds.get(element);
    if (!bg || bg.source !== backgroundSource(element)) return null;
    naturalWidth = bg.image.naturalWidth;
    naturalHeight = bg.image.naturalHeight;
  }
  if (!naturalWidth || !naturalHeight) return null;
  const rect = element.getBoundingClientRect();
  const scaleX = element.offsetWidth ? rect.width / element.offsetWidth : 1;
  const scaleY = element.offsetHeight ? rect.height / element.offsetHeight : 1;
  const content = insetBox(element, style, true);
  const backgroundBox = (kind: string) => kind === 'border-box' ? element.getBoundingClientRect() : insetBox(element, style, kind === 'content-box');
  const origin = isMedia ? content : backgroundBox(style.backgroundOrigin || 'padding-box');
  let clip = isMedia ? content : backgroundBox(style.backgroundClip || 'border-box');
  let width = origin.width;
  let height = origin.height;
  const fit = isMedia ? style.objectFit || (isVideo ? 'contain' : 'fill') : style.backgroundSize || 'auto';
  if (fit === 'contain' || fit === 'cover' || fit === 'scale-down') {
    let scale = (fit === 'cover' ? Math.max : Math.min)(width / (naturalWidth * scaleX), height / (naturalHeight * scaleY));
    if (fit === 'scale-down') scale = Math.min(1, scale);
    width = naturalWidth * scale * scaleX;
    height = naturalHeight * scale * scaleY;
  } else if (fit === 'none') {
    width = naturalWidth * scaleX; height = naturalHeight * scaleY;
  } else if (!isMedia) {
    const tokens = fit.split(/\s+/);
    if (tokens.length > 2) return null;
    const w = tokens[0] === 'auto' ? null : length(tokens[0], width, scaleX);
    const h = !tokens[1] || tokens[1] === 'auto' ? null : length(tokens[1], height, scaleY);
    if ((w === null && tokens[0] !== 'auto') || (h === null && tokens[1] && tokens[1] !== 'auto')) return null;
    width = w ?? (h === null ? naturalWidth * scaleX : h * naturalWidth / naturalHeight * scaleX / scaleY);
    height = h ?? width * naturalHeight / naturalWidth * scaleY / scaleX;
  } else if (fit !== 'fill') return null;
  const offset = position(isMedia ? style.objectPosition || '50% 50%' : style.backgroundPosition || '0% 0%', origin.width - width, origin.height - height, scaleX, scaleY);
  if (!offset || width <= 0 || height <= 0) return null;
  const render = { left: origin.left + offset[0], top: origin.top + offset[1], width, height };
  clip = intersectBoxes(clip, render);
  for (let current: Element | null = element; current; current = parentElementAcrossRoots(current)) {
    const css = getComputedStyle(current);
    if (css.display === 'none' || css.visibility === 'hidden' || css.visibility === 'collapse' || (css.opacity !== '' && Number(css.opacity) <= 0) || css.contentVisibility === 'hidden') return null;
    // Arbitrary non-rectangular clips, image masks on the target, and rotated/skewed transforms cannot be represented by a rectangular source mapping.
    if (css.clipPath && css.clipPath !== 'none' && !/^inset\(/i.test(css.clipPath.trim())) return null;
    if (current === element && css.maskImage && css.maskImage !== 'none' && /url\(/i.test(css.maskImage)) return null;
    if (css.rotate && css.rotate !== 'none' && !/^(?:(?:x|y|z)\s+)?0(?:deg|rad|turn)?$/.test(css.rotate)) return null;
    if (css.scale && css.scale !== 'none' && css.scale.split(/\s+/).some(value => !Number.isFinite(parseFloat(value)) || parseFloat(value) <= 0)) return null;
    if (css.transform && css.transform !== 'none') {
      const matrix = /^matrix(3d)?\(([^)]+)\)$/.exec(css.transform);
      if (!matrix) return null;
      const values = matrix[2].split(',').map(Number);
      if (values.some(value => !Number.isFinite(value))) return null;
      if (matrix[1]) {
        if (values.length !== 16 || [1, 2, 3, 4, 6, 7, 8, 9, 11].some(index => values[index] !== 0) ||
            values[0] <= 0 || values[5] <= 0 || values[10] <= 0 || values[15] !== 1) return null;
      } else if (values.length !== 6 || values[1] !== 0 || values[2] !== 0 || values[0] <= 0 || values[3] <= 0) return null;
    }
    if (current !== element && current instanceof HTMLElement) {
      const ancestor = insetBox(current, css, false);
      const x = /^(hidden|clip|scroll|auto)$/.test(css.overflowX) || /\b(paint|strict|content)\b/.test(css.contain);
      const y = /^(hidden|clip|scroll|auto)$/.test(css.overflowY) || /\b(paint|strict|content)\b/.test(css.contain);
      clip = intersectBoxes(clip, { left: x ? ancestor.left : clip.left, top: y ? ancestor.top : clip.top, width: x ? ancestor.width : clip.width, height: y ? ancestor.height : clip.height });
    }
  }
  const viewport = window.visualViewport;
  const visible = intersectBoxes(clip, { left: viewport?.offsetLeft || 0, top: viewport?.offsetTop || 0, width: viewport?.width || window.innerWidth, height: viewport?.height || window.innerHeight });
  return visible.width > 0 && visible.height > 0 ? { render, visible } : null;
}

function isInvisibleElement(element: Element): boolean {
  for (let current: Element | null = element; current; current = parentElementAcrossRoots(current)) {
    const css = getComputedStyle(current);
    if (
      (css.opacity !== '' && Number(css.opacity) <= 0) ||
      css.visibility === 'hidden' ||
      css.visibility === 'collapse' ||
      css.display === 'none' ||
      css.contentVisibility === 'hidden'
    ) {
      return true;
    }
  }
  return false;
}

function colorAlpha(color: string): number {
  const value = color.trim().toLowerCase();
  if (!value || value === 'transparent' || value === 'none') return 0;
  const slash = /\/\s*([0-9.]+)(%?)\s*\)$/.exec(value);
  if (slash) {
    const parsed = parseFloat(slash[1]);
    return Number.isFinite(parsed) ? Math.max(0, Math.min(1, slash[2] ? parsed / 100 : parsed)) : 1;
  }
  const comma = /^(?:rgba|hsla)\([^,]+,[^,]+,[^,]+,\s*([0-9.]+)(%?)\s*\)$/.exec(value);
  if (comma) {
    const parsed = parseFloat(comma[1]);
    return Number.isFinite(parsed) ? Math.max(0, Math.min(1, comma[2] ? parsed / 100 : parsed)) : 1;
  }
  return 1;
}

function isOpaquePaint(element: Element, css: CSSStyleDeclaration): boolean {
  if (
    element instanceof HTMLImageElement ||
    element instanceof HTMLVideoElement ||
    element instanceof HTMLCanvasElement ||
    element instanceof HTMLIFrameElement
  ) {
    return true;
  }
  if (colorAlpha(css.backgroundColor) >= 0.65) return true;
  if (css.backgroundImage && css.backgroundImage !== 'none' && /url\(/i.test(css.backgroundImage)) return true;
  const backdrop = css.getPropertyValue('backdrop-filter') || css.getPropertyValue('-webkit-backdrop-filter');
  if (backdrop && backdrop !== 'none') return true;
  return false;
}

function containsAcrossRoots(ancestor: Element, descendant: Element): boolean {
  for (let current: Element | null = descendant; current; current = parentElementAcrossRoots(current)) {
    if (current === ancestor) return true;
  }
  return false;
}

function hasExternalOverlayLayer(overlay: Element, target: HTMLElement): boolean {
  for (let current: Element | null = overlay; current; current = parentElementAcrossRoots(current)) {
    if (current === document.body || current === document.documentElement) break;
    if (containsAcrossRoots(current, target)) return false;
    if (current.matches("dialog, [role='dialog'], [aria-modal='true']")) return true;
    const position = getComputedStyle(current).position;
    if (position === 'fixed' || position === 'sticky') return true;
  }
  return false;
}

function sharesBoundedCardAncestor(overlay: Element, target: HTMLElement): boolean {
  const targetAncestors = new Set<Element>();
  let depth = 0;
  for (let current = parentElementAcrossRoots(target); current && depth < 6; current = parentElementAcrossRoots(current), depth += 1) {
    if (current === document.body || current === document.documentElement) break;
    targetAncestors.add(current);
  }
  if (targetAncestors.size === 0) return false;
  depth = 0;
  for (let current: Element | null = overlay; current && depth < 8; current = parentElementAcrossRoots(current), depth += 1) {
    if (current === document.body || current === document.documentElement) break;
    if (targetAncestors.has(current)) return true;
  }
  return false;
}

export function isBenignCardOverlay(overlay: Element, target: HTMLElement): boolean {
  if (overlay === target || containsAcrossRoots(target, overlay)) return true;
  const css = getComputedStyle(overlay);
  if (isOpaquePaint(overlay, css)) return false;
  if (hasExternalOverlayLayer(overlay, target)) return false;
  if (containsAcrossRoots(overlay, target)) return true;

  // Interactive sibling buttons/inputs (e.g. Pinterest Save/Share, wishlist hearts, carousel arrows) are never pierced.
  for (let current: Element | null = overlay; current; current = parentElementAcrossRoots(current)) {
    if (current === document.body || current === document.documentElement || containsAcrossRoots(current, target)) break;
    if (current.matches("button, input, select, textarea, summary, [role='button']")) return false;
  }

  const overlayRect = overlay.getBoundingClientRect();
  const targetRect = target.getBoundingClientRect();
  if (
    overlayRect.width <= 0 ||
    overlayRect.height <= 0 ||
    targetRect.width <= 0 ||
    targetRect.height <= 0
  ) {
    return false;
  }

  const maxOverlayWidth = Math.max(targetRect.width * 1.75, targetRect.width + 120);
  const maxOverlayHeight = Math.max(targetRect.height * 1.75, targetRect.height + 180);
  if (overlayRect.width > maxOverlayWidth || overlayRect.height > maxOverlayHeight) {
    return false;
  }

  const overlap = intersectBoxes(
    { left: overlayRect.left, top: overlayRect.top, width: overlayRect.width, height: overlayRect.height },
    { left: targetRect.left, top: targetRect.top, width: targetRect.width, height: targetRect.height }
  );
  if (overlap.width <= 0 || overlap.height <= 0) return false;

  if (sharesBoundedCardAncestor(overlay, target)) return true;

  return (
    overlayRect.width <= targetRect.width * 1.5 &&
    overlayRect.height <= targetRect.height * 1.5
  );
}

export function elementsStackAt(
  root: Document | ShadowRoot,
  x: number,
  y: number,
  portalId: string
): Element[] {
  const stack: Element[] = [];
  const seen = new Set<Element>();
  const portalRoot = document.getElementById(portalId)?.shadowRoot;

  const visit = (currentRoot: Document | ShadowRoot) => {
    for (const candidate of currentRoot.elementsFromPoint(x, y)) {
      if (seen.has(candidate)) continue;
      seen.add(candidate);
      if (candidate.id === portalId || candidate.getRootNode() === portalRoot) continue;
      if (isInvisibleElement(candidate)) continue;
      if (candidate.shadowRoot && candidate.shadowRoot !== currentRoot) {
        visit(candidate.shadowRoot);
      }
      stack.push(candidate);
    }
  };

  visit(root);
  return stack;
}

export function paintedElementAt(root: Document | ShadowRoot, x: number, y: number, portalId: string): Element | undefined {
  return elementsStackAt(root, x, y, portalId)[0];
}

export function paintedAt(element: HTMLElement, x: number, y: number, portalId: string): boolean {
  const stack = elementsStackAt(document, x, y, portalId);
  for (const candidate of stack) {
    if (candidate === element || containsAcrossRoots(element, candidate)) return true;
    if (containsAcrossRoots(candidate, element) && getComputedStyle(element).pointerEvents === 'none') return true;
    if (isBenignCardOverlay(candidate, element)) continue;
    return false;
  }
  return false;
}

function findExternalFixedChrome(element: HTMLElement, x: number, y: number, portalId: string): Element | null {
  const stack = elementsStackAt(document, x, y, portalId);
  for (const candidate of stack) {
    if (candidate === element || containsAcrossRoots(element, candidate)) return null;
    if (containsAcrossRoots(candidate, element) && getComputedStyle(element).pointerEvents === 'none') return null;
    for (let current: Element | null = candidate; current; current = parentElementAcrossRoots(current)) {
      if (current === document.body || current === document.documentElement || containsAcrossRoots(current, element)) break;
      const pos = getComputedStyle(current).position;
      if (pos === 'fixed' || pos === 'sticky') {
        const css = getComputedStyle(current);
        if (colorAlpha(css.backgroundColor) >= 0.5 || isOpaquePaint(candidate, getComputedStyle(candidate))) {
          return current;
        }
      }
    }
    if (!isBenignCardOverlay(candidate, element)) return null;
  }
  return null;
}

export function clipBoxForFixedChrome(element: HTMLElement, box: RenderBox, portalId: string): RenderBox {
  let { left, top, width, height } = box;
  if (width <= 0 || height <= 0) return box;
  const cx = left + width / 2;

  // Clip top edge below an external fixed/sticky header bar (e.g. Pinterest search header).
  const topChrome = findExternalFixedChrome(element, cx, top + Math.min(4, height / 4), portalId);
  if (topChrome) {
    const rect = topChrome.getBoundingClientRect();
    if (rect.height > 0 && rect.bottom > top && rect.bottom < top + height) {
      const nextTop = rect.bottom;
      height = Math.max(0, top + height - nextTop);
      top = nextTop;
    }
  }

  // Clip bottom edge above an external fixed/sticky footer/toolbar.
  if (height > 0) {
    const bottomChrome = findExternalFixedChrome(element, cx, top + height - Math.min(4, height / 4), portalId);
    if (bottomChrome) {
      const rect = bottomChrome.getBoundingClientRect();
      if (rect.height > 0 && rect.top > top && rect.top < top + height) {
        height = Math.max(0, rect.top - top);
      }
    }
  }

  return { left, top, width, height };
}
