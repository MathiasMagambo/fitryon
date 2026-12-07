export const MAX_IMAGE_BYTES = 12 * 1024 * 1024
export const MIN_IMAGE_WIDTH = 140
export const MIN_IMAGE_HEIGHT = 140
export const MIN_IMAGE_AREA = 28_000
export const MAX_DECODED_PIXELS = 8_388_608
export const MAX_GENERATED_PNG_BYTES = 12 * 1024 * 1024
export const MAX_RUNTIME_RESULT_BYTES = 48 * 1024 * 1024
export const MODEL_INPUT_SIZE = 768
export const CONFIDENCE_THRESHOLD = 0.2
export const MAX_LOCAL_SEGMENTS = 5
export const LOCAL_SEGMENT_TTL_MS = 300_000
export const MAX_RETAINED_SEGMENTATIONS = 2
export const OFFSCREEN_IDLE_MS = 1_800_000
export const OFFSCREEN_TARGET = "fitryon-offscreen"
export const BACKGROUND_TARGET = "fitryon-background"
export const CUTOUT_HISTORY_CHANNEL = "fitryon-cutout-history"

export function humanBytes(n: number): string {
  const units = ["B", "KB", "MB", "GB"]
  let value = Math.max(0, n)
  let index = 0
  while (value >= 1024 && index < units.length - 1) {
    value /= 1024
    index += 1
  }
  return `${value.toFixed(index === 0 ? 0 : 1)} ${units[index]}`
}

export function formatDateLine(iso: string | null): string {
  if (!iso) return "-"
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return "-"
  return new Intl.DateTimeFormat("en-US", {
    month: "short",
    day: "2-digit",
    year: "numeric"
  }).format(date)
}

export function formatTimeLine(iso: string | null): string {
  if (!iso) return "-"
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return "-"
  return new Intl.DateTimeFormat("en-US", {
    hour: "numeric",
    minute: "2-digit"
  }).format(date)
}
