export type RgbColor = {
  r: number;
  g: number;
  b: number;
};

export type SiteTheme = {
  accent: RgbColor;
  accentCss: string;
  foregroundCss: string;
  isDarkAccent: boolean;
  source: "meta" | "dom" | "fallback";
};

export const FALLBACK_ACCENT: RgbColor = { r: 215, g: 129, b: 42 }; // #D7812A

export function parseCssColor(value: string | null | undefined): (RgbColor & { a: number }) | null {
  if (!value || typeof value !== "string") return null;
  const trimmed = value.trim().toLowerCase();
  if (!trimmed || trimmed === "transparent" || trimmed === "none" || trimmed === "inherit") {
    return null;
  }

  // #RGB or #RRGGBB or #RRGGBBAA
  const hexMatch = trimmed.match(/^#([0-9a-f]{3,4}|[0-9a-f]{6}|[0-9a-f]{8})$/i);
  if (hexMatch) {
    const hex = hexMatch[1];
    if (hex.length === 3 || hex.length === 4) {
      const r = parseInt(hex[0] + hex[0], 16);
      const g = parseInt(hex[1] + hex[1], 16);
      const b = parseInt(hex[2] + hex[2], 16);
      const a = hex.length === 4 ? parseInt(hex[3] + hex[3], 16) / 255 : 1;
      return { r, g, b, a };
    }
    const r = parseInt(hex.slice(0, 2), 16);
    const g = parseInt(hex.slice(2, 4), 16);
    const b = parseInt(hex.slice(4, 6), 16);
    const a = hex.length === 8 ? parseInt(hex.slice(6, 8), 16) / 255 : 1;
    return { r, g, b, a };
  }

  // rgb(r, g, b) / rgba(r, g, b, a) / rgb(r g b / a)
  const rgbMatch = trimmed.match(
    /^rgba?\(\s*([0-9.]+)\s*[,\s]\s*([0-9.]+)\s*[,\s]\s*([0-9.]+)(?:\s*[,/]\s*([0-9.]+%?))?\s*\)$/
  );
  if (rgbMatch) {
    const r = Math.max(0, Math.min(255, Math.round(Number(rgbMatch[1]))));
    const g = Math.max(0, Math.min(255, Math.round(Number(rgbMatch[2]))));
    const b = Math.max(0, Math.min(255, Math.round(Number(rgbMatch[3]))));
    let a = 1;
    if (rgbMatch[4] !== undefined) {
      a = rgbMatch[4].endsWith("%")
        ? Number(rgbMatch[4].slice(0, -1)) / 100
        : Number(rgbMatch[4]);
    }
    if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b) || !Number.isFinite(a)) {
      return null;
    }
    return { r, g, b, a: Math.max(0, Math.min(1, a)) };
  }

  return null;
}

export function relativeLuminance({ r, g, b }: RgbColor): number {
  const toLinear = (channel: number) => {
    const s = channel / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * toLinear(r) + 0.7152 * toLinear(g) + 0.0722 * toLinear(b);
}

export function rgbSaturation({ r, g, b }: RgbColor): number {
  const max = Math.max(r, g, b) / 255;
  const min = Math.min(r, g, b) / 255;
  const delta = max - min;
  if (delta === 0) return 0;
  const l = (max + min) / 2;
  return delta / (1 - Math.abs(2 * l - 1));
}

export function isUsableAccentColor(color: RgbColor & { a: number }): boolean {
  if (color.a < 0.85) return false;
  const lum = relativeLuminance(color);
  // Reject near-white / washed-out light greys that disappear against light sites or white cards.
  if (lum > 0.82) return false;
  return true;
}

export function isSaturatedBrandColor(color: RgbColor): boolean {
  const sat = rgbSaturation(color);
  const lum = relativeLuminance(color);
  return sat >= 0.28 && lum >= 0.03 && lum <= 0.78;
}

export function buildSiteTheme(
  accent: RgbColor,
  source: SiteTheme["source"]
): SiteTheme {
  const lum = relativeLuminance(accent);
  return {
    accent,
    accentCss: `rgb(${accent.r}, ${accent.g}, ${accent.b})`,
    foregroundCss: lum < 0.42 ? "#ffffff" : "#18181b",
    isDarkAccent: lum < 0.14,
    source
  };
}

function quantizeBucketKey({ r, g, b }: RgbColor): string {
  return `${Math.round(r / 12) * 12},${Math.round(g / 12) * 12},${Math.round(b / 12) * 12}`;
}

export function detectSiteTheme(
  doc: Document,
  portalHostId: string
): SiteTheme {
  // 1. Check <meta name="theme-color"> if it's a real brand color (not white/light-grey chrome).
  const metaTags = doc.querySelectorAll<HTMLMetaElement>('meta[name="theme-color"]');
  for (const meta of metaTags) {
    const parsed = parseCssColor(meta.content);
    if (parsed && isUsableAccentColor(parsed) && isSaturatedBrandColor(parsed)) {
      return buildSiteTheme({ r: parsed.r, g: parsed.g, b: parsed.b }, "meta");
    }
  }

  // 2. Sample visible interactive CTA buttons & links on the page to detect the real site primary color.
  const saturatedBuckets = new Map<string, { score: number; color: RgbColor }>();
  const neutralDarkBuckets = new Map<string, { score: number; color: RgbColor }>();

  const candidates = doc.querySelectorAll<HTMLElement>(
    'button, [role="button"], a[class*="btn"], a[class*="button"], input[type="submit"], header a, nav a'
  );
  const maxInspect = Math.min(candidates.length, 100);

  for (let i = 0; i < maxInspect; i += 1) {
    const el = candidates[i];
    if (el.id === portalHostId || el.closest(`#${portalHostId}`)) continue;
    const rect = el.getBoundingClientRect();
    if (rect.width < 24 || rect.height < 20 || rect.width > 600 || rect.height > 120) {
      continue;
    }

    const style = getComputedStyle(el);
    const opacity = style.opacity === "" ? 1 : Number(style.opacity);
    if (style.display === "none" || style.visibility === "hidden" || opacity === 0) {
      continue;
    }

    const bg = parseCssColor(style.backgroundColor);
    if (!bg || !isUsableAccentColor(bg)) continue;

    const rgb: RgbColor = { r: bg.r, g: bg.g, b: bg.b };
    const areaWeight = Math.min(3, Math.max(1, (rect.width * rect.height) / 3000));
    const inViewportBonus =
      rect.top >= 0 && rect.top < (doc.defaultView?.innerHeight ?? 900) ? 1.5 : 1;
    const weight = areaWeight * inViewportBonus;
    const key = quantizeBucketKey(rgb);

    if (isSaturatedBrandColor(rgb)) {
      const satBoost = 1 + rgbSaturation(rgb);
      const prev = saturatedBuckets.get(key);
      if (prev) prev.score += weight * satBoost;
      else saturatedBuckets.set(key, { score: weight * satBoost, color: rgb });
    } else if (relativeLuminance(rgb) < 0.16) {
      // Crisp black / charcoal CTA button (e.g., Zara, SSENSE, COS, ASOS)
      const prev = neutralDarkBuckets.get(key);
      if (prev) prev.score += weight;
      else neutralDarkBuckets.set(key, { score: weight, color: rgb });
    }
  }

  let bestSaturated: { score: number; color: RgbColor } | null = null;
  for (const entry of saturatedBuckets.values()) {
    if (!bestSaturated || entry.score > bestSaturated.score) {
      bestSaturated = entry;
    }
  }
  if (bestSaturated && bestSaturated.score >= 1.5) {
    return buildSiteTheme(bestSaturated.color, "dom");
  }

  // Check CSS custom properties for an explicit brand color before settling on monochrome dark.
  const rootStyle = doc.documentElement ? getComputedStyle(doc.documentElement) : null;
  if (rootStyle) {
    for (const prop of [
      "--color-primary",
      "--primary-color",
      "--brand-color",
      "--accent-color",
      "--theme-color"
    ]) {
      const parsed = parseCssColor(rootStyle.getPropertyValue(prop));
      if (parsed && isUsableAccentColor(parsed) && isSaturatedBrandColor(parsed)) {
        return buildSiteTheme({ r: parsed.r, g: parsed.g, b: parsed.b }, "dom");
      }
    }
  }

  let bestDark: { score: number; color: RgbColor } | null = null;
  for (const entry of neutralDarkBuckets.values()) {
    if (!bestDark || entry.score > bestDark.score) {
      bestDark = entry;
    }
  }
  if (bestDark && bestDark.score >= 1.5) {
    return buildSiteTheme(bestDark.color, "dom");
  }

  // Fallback to meta theme-color if it's a usable dark neutral (e.g. #000000).
  for (const meta of metaTags) {
    const parsed = parseCssColor(meta.content);
    if (parsed && isUsableAccentColor(parsed)) {
      return buildSiteTheme({ r: parsed.r, g: parsed.g, b: parsed.b }, "meta");
    }
  }

  return buildSiteTheme(FALLBACK_ACCENT, "fallback");
}
