import { CUTOUT_HISTORY_CHANNEL } from "./constants";
import type {
  LocalCutout,
  SavedCutoutItem,
  SavedCutoutRecord
} from "./local-types";

const DB_NAME = "fitryon-cutout-history";
const DB_VERSION = 1;
const STORE_NAME = "cutouts";
const CREATED_AT_INDEX = "createdAtMs";

export type SaveCutoutItemInput = {
  cutout: LocalCutout;
  className?: string;
};

export type SaveCutoutInput = {
  cutout: LocalCutout;
  originalImageUrl: string;
  sourcePageUrl?: string | null;
  className?: string;
  confidence?: number | null;
};

export type SaveCutoutGroupInput = {
  items: SaveCutoutItemInput[];
  originalImageUrl: string;
  sourcePageUrl?: string | null;
};

export type CutoutHistorySnapshot = {
  items: SavedCutoutRecord[];
  totalBytes: number;
};

let dbPromise: Promise<IDBDatabase> | null = null;

export function sanitizeHttpUrl(value: unknown): string | null {
  if (typeof value !== "string") return null;
  const trimmed = value.trim();
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return null;
    }
    return parsed.href;
  } catch {
    return null;
  }
}

export function dataUrlToPngBlob(dataUrl: string): Blob {
  const commaIndex = dataUrl.indexOf(",");
  if (commaIndex === -1 || !dataUrl.startsWith("data:")) {
    throw new Error("Cutout image must be a valid data URL.");
  }

  const header = dataUrl.slice(5, commaIndex);
  const payload = dataUrl.slice(commaIndex + 1);
  const isBase64 = /;base64(?:;|$)/i.test(header);
  const mimeMatch = header.match(/^([^;,]+)/);
  const mimeType = mimeMatch?.[1]?.trim() || "image/png";

  if (!isBase64) {
    const decoded = decodeURIComponent(payload);
    const bytes = new Uint8Array(decoded.length);
    for (let index = 0; index < decoded.length; index += 1) {
      bytes[index] = decoded.charCodeAt(index) & 0xff;
    }
    return new Blob([bytes], { type: mimeType });
  }

  const binary = atob(payload);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return new Blob([bytes], { type: mimeType });
}

export async function copyPngBlobToClipboard(blob: Blob): Promise<void> {
  if (
    typeof navigator === "undefined" ||
    !navigator.clipboard ||
    typeof navigator.clipboard.write !== "function" ||
    typeof ClipboardItem === "undefined"
  ) {
    throw new Error("Clipboard PNG copy is unavailable in this context.");
  }

  const pngBlob =
    blob.type === "image/png" ? blob : new Blob([blob], { type: "image/png" });
  await navigator.clipboard.write([
    new ClipboardItem({
      "image/png": pngBlob
    })
  ]);
}

export async function copyPngDataUrlToClipboard(dataUrl: string): Promise<void> {
  const blob = dataUrlToPngBlob(dataUrl);
  await copyPngBlobToClipboard(blob);
}

export function downloadBlobToDevice(blob: Blob, filename: string): void {
  const objectUrl = URL.createObjectURL(blob);
  try {
    const anchor = document.createElement("a");
    anchor.href = objectUrl;
    anchor.download = filename || "fitryon-cutout.png";
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
  } finally {
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
  }
}

export function isCutoutHistorySupported(): boolean {
  return typeof indexedDB !== "undefined";
}

function openDatabase(): Promise<IDBDatabase> {
  if (!isCutoutHistorySupported()) {
    return Promise.reject(new Error("IndexedDB is unavailable."));
  }
  if (dbPromise) return dbPromise;

  dbPromise = new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, DB_VERSION);

    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        const store = db.createObjectStore(STORE_NAME, { keyPath: "id" });
        store.createIndex(CREATED_AT_INDEX, CREATED_AT_INDEX, { unique: false });
      }
    };

    request.onsuccess = () => {
      const db = request.result;
      db.onversionchange = () => {
        db.close();
        if (dbPromise) dbPromise = null;
      };
      resolve(db);
    };

    request.onerror = () => {
      dbPromise = null;
      reject(request.error ?? new Error("Could not open cutout history database."));
    };
  });

  return dbPromise;
}

export function notifyCutoutHistoryChanged(): void {
  if (typeof BroadcastChannel === "function") {
    try {
      const channel = new BroadcastChannel(CUTOUT_HISTORY_CHANNEL);
      channel.postMessage({ type: "CUTOUT_HISTORY_UPDATED", at: Date.now() });
      channel.close();
    } catch {
      // Ignore broadcast failures in restricted test environments.
    }
  }
}

export function subscribeCutoutHistoryChanges(onChange: () => void): () => void {
  if (typeof BroadcastChannel !== "function") {
    return () => undefined;
  }

  let channel: BroadcastChannel | null = null;
  try {
    channel = new BroadcastChannel(CUTOUT_HISTORY_CHANNEL);
    channel.onmessage = () => {
      onChange();
    };
  } catch {
    return () => undefined;
  }

  return () => {
    channel?.close();
  };
}

function buildRecordId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `cutout-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

function inferClassNameFromFilename(filename: string): string {
  const match = filename.match(/^fitryon-([a-z0-9-]+?)-cutout\./i);
  if (match?.[1]) {
    return match[1].replace(/-/g, " ");
  }
  return "garment";
}

export async function saveCutoutGroupRecord(
  input: SaveCutoutGroupInput
): Promise<SavedCutoutRecord> {
  if (!input.items.length) {
    throw new Error("At least one cutout item is required.");
  }

  const db = await openDatabase();
  const nowMs = Date.now();
  const savedItems: SavedCutoutItem[] = input.items.map((entry, index) => {
    const blob = dataUrlToPngBlob(entry.cutout.dataUrl);
    return {
      id: `${buildRecordId()}-${index}`,
      className:
        typeof entry.className === "string" && entry.className.trim()
          ? entry.className.trim()
          : inferClassNameFromFilename(entry.cutout.filename),
      width: entry.cutout.width,
      height: entry.cutout.height,
      filename: entry.cutout.filename || "fitryon-cutout.png",
      byteSize: blob.size,
      blob
    };
  });

  const totalByteSize = savedItems.reduce((sum, item) => sum + item.byteSize, 0);
  const record: SavedCutoutRecord = {
    id: buildRecordId(),
    createdAt: new Date(nowMs).toISOString(),
    createdAtMs: nowMs,
    originalImageUrl: sanitizeHttpUrl(input.originalImageUrl) ?? "",
    sourcePageUrl: sanitizeHttpUrl(input.sourcePageUrl),
    byteSize: totalByteSize,
    items: savedItems
  };

  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    tx.objectStore(STORE_NAME).put(record);
    tx.oncomplete = () => resolve();
    tx.onerror = () =>
      reject(tx.error ?? new Error("Failed to save cutout to browser history."));
    tx.onabort = () =>
      reject(tx.error ?? new Error("Cutout history save was aborted."));
  });

  notifyCutoutHistoryChanged();
  return record;
}

export async function saveCutoutRecord(
  input: SaveCutoutInput
): Promise<SavedCutoutRecord> {
  return saveCutoutGroupRecord({
    items: [
      {
        cutout: input.cutout,
        className: input.className
      }
    ],
    originalImageUrl: input.originalImageUrl,
    sourcePageUrl: input.sourcePageUrl
  });
}

type LegacyStoredRecord = {
  id?: unknown;
  createdAt?: unknown;
  createdAtMs?: unknown;
  className?: unknown;
  width?: unknown;
  height?: unknown;
  filename?: unknown;
  originalImageUrl?: unknown;
  sourcePageUrl?: unknown;
  byteSize?: unknown;
  blob?: unknown;
  items?: unknown;
};

export function normalizeStoredCutoutRecord(
  raw: unknown
): SavedCutoutRecord | null {
  if (!raw || typeof raw !== "object") return null;
  const candidate = raw as LegacyStoredRecord;
  if (typeof candidate.id !== "string" || !candidate.id) return null;

  const createdAt =
    typeof candidate.createdAt === "string"
      ? candidate.createdAt
      : new Date().toISOString();
  const createdAtMs =
    typeof candidate.createdAtMs === "number" && Number.isFinite(candidate.createdAtMs)
      ? candidate.createdAtMs
      : Date.parse(createdAt) || 0;
  const originalImageUrl =
    typeof candidate.originalImageUrl === "string" ? candidate.originalImageUrl : "";
  const sourcePageUrl =
    typeof candidate.sourcePageUrl === "string" ? candidate.sourcePageUrl : null;

  if (Array.isArray(candidate.items) && candidate.items.length > 0) {
    const validItems: SavedCutoutItem[] = [];
    for (const item of candidate.items) {
      if (!item || typeof item !== "object") continue;
      const entry = item as Partial<SavedCutoutItem>;
      if (!(entry.blob instanceof Blob)) continue;
      const filename =
        typeof entry.filename === "string" && entry.filename
          ? entry.filename
          : "fitryon-cutout.png";
      validItems.push({
        id: typeof entry.id === "string" && entry.id ? entry.id : buildRecordId(),
        className:
          typeof entry.className === "string" && entry.className.trim()
            ? entry.className.trim()
            : inferClassNameFromFilename(filename),
        width:
          typeof entry.width === "number" && entry.width > 0 ? entry.width : 1,
        height:
          typeof entry.height === "number" && entry.height > 0 ? entry.height : 1,
        filename,
        byteSize:
          typeof entry.byteSize === "number" && entry.byteSize >= 0
            ? entry.byteSize
            : entry.blob.size,
        blob: entry.blob
      });
    }
    if (!validItems.length) return null;
    const byteSize = validItems.reduce((sum, item) => sum + item.byteSize, 0);
    return {
      id: candidate.id,
      createdAt,
      createdAtMs,
      originalImageUrl,
      sourcePageUrl,
      byteSize,
      items: validItems
    };
  }

  // Normalize legacy single-cutout record cleanly without data loss.
  if (candidate.blob instanceof Blob) {
    const filename =
      typeof candidate.filename === "string" && candidate.filename
        ? candidate.filename
        : "fitryon-cutout.png";
    const byteSize =
      typeof candidate.byteSize === "number" && candidate.byteSize >= 0
        ? candidate.byteSize
        : candidate.blob.size;
    return {
      id: candidate.id,
      createdAt,
      createdAtMs,
      originalImageUrl,
      sourcePageUrl,
      byteSize,
      items: [
        {
          id: candidate.id,
          className:
            typeof candidate.className === "string" && candidate.className.trim()
              ? candidate.className.trim()
              : inferClassNameFromFilename(filename),
          width:
            typeof candidate.width === "number" && candidate.width > 0
              ? candidate.width
              : 1,
          height:
            typeof candidate.height === "number" && candidate.height > 0
              ? candidate.height
              : 1,
          filename,
          byteSize,
          blob: candidate.blob
        }
      ]
    };
  }

  return null;
}

export async function listCutoutRecords(): Promise<CutoutHistorySnapshot> {
  if (!isCutoutHistorySupported()) {
    return { items: [], totalBytes: 0 };
  }

  const db = await openDatabase();
  const items = await new Promise<SavedCutoutRecord[]>((resolve, reject) => {
    const results: SavedCutoutRecord[] = [];
    const tx = db.transaction(STORE_NAME, "readonly");
    const index = tx.objectStore(STORE_NAME).index(CREATED_AT_INDEX);
    const request = index.openCursor(null, "prev");

    request.onsuccess = () => {
      const cursor = request.result;
      if (!cursor) {
        resolve(results);
        return;
      }
      const normalized = normalizeStoredCutoutRecord(cursor.value);
      if (normalized) {
        results.push(normalized);
      }
      cursor.continue();
    };

    request.onerror = () => {
      reject(request.error ?? new Error("Failed to read cutout history."));
    };
  });

  let totalBytes = 0;
  for (const item of items) {
    totalBytes += item.byteSize;
  }

  return { items, totalBytes };
}

export async function deleteCutoutRecord(id: string): Promise<void> {
  if (!isCutoutHistorySupported()) return;
  const db = await openDatabase();

  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    tx.objectStore(STORE_NAME).delete(id);
    tx.oncomplete = () => resolve();
    tx.onerror = () =>
      reject(tx.error ?? new Error("Failed to delete cutout from history."));
  });

  notifyCutoutHistoryChanged();
}

export async function clearCutoutRecords(): Promise<void> {
  if (!isCutoutHistorySupported()) return;
  const db = await openDatabase();

  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    tx.objectStore(STORE_NAME).clear();
    tx.oncomplete = () => resolve();
    tx.onerror = () =>
      reject(tx.error ?? new Error("Failed to clear cutout history."));
  });

  notifyCutoutHistoryChanged();
}
