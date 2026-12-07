import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { formatDateLine, formatTimeLine, humanBytes } from "../shared/constants";
import CutoutCard, { useBlobObjectUrl } from "../shared/CutoutCard";
import {
  clearCutoutRecords,
  copyPngBlobToClipboard,
  deleteCutoutRecord,
  downloadBlobToDevice,
  listCutoutRecords,
  subscribeCutoutHistoryChanges
} from "../shared/cutout-history";
import { CheckIcon, CopyIcon, DownloadIcon, ErrorIcon } from "../shared/Icons";
import type { SavedCutoutRecord } from "../shared/local-types";

const CARDS_PER_PAGE = 8;

function CutoutPreviewModal({
  record,
  initialIndex,
  onClose
}: {
  record: SavedCutoutRecord;
  initialIndex: number;
  onClose: () => void;
}) {
  const [activeIndex, setActiveIndex] = useState(initialIndex);
  const safeIndex = Math.min(activeIndex, Math.max(0, record.items.length - 1));
  const activeItem = record.items[safeIndex];
  const imageUrl = useBlobObjectUrl(activeItem?.blob);
  const [copyPhase, setCopyPhase] = useState<"idle" | "copied" | "failed">("idle");
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    setActiveIndex(initialIndex);
    setCopyPhase("idle");
  }, [record.id, initialIndex]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, [onClose]);

  if (!activeItem) return null;

  async function handleCopy() {
    if (!activeItem) return;
    try {
      await copyPngBlobToClipboard(activeItem.blob);
      setCopyPhase("copied");
    } catch {
      setCopyPhase("failed");
    }
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(() => {
      setCopyPhase("idle");
      timerRef.current = null;
    }, 1500);
  }

  return (
    <div className="modal-scrim" onClick={onClose} role="dialog" aria-modal="true">
      <div className="modal-card" onClick={(event) => event.stopPropagation()}>
        <div className="modal-head">
          <div className="modal-title-group">
            <strong className="modal-title">{activeItem.className}</strong>
            <span className="modal-subtitle">
              {activeItem.width}×{activeItem.height} · {humanBytes(activeItem.byteSize)} ·{" "}
              {formatDateLine(record.createdAt)}, {formatTimeLine(record.createdAt)}
            </span>
          </div>
          <button
            type="button"
            className="link-btn modal-close-link"
            onClick={onClose}
          >
            Close
          </button>
        </div>

        {record.items.length > 1 ? (
          <div className="modal-tabs" role="tablist" aria-label="Items in photo">
            {record.items.map((item, index) => (
              <button
                key={item.id}
                type="button"
                role="tab"
                aria-selected={index === safeIndex}
                className={`filter-tab ${index === safeIndex ? "active" : ""}`}
                onPointerEnter={() => {
                  setActiveIndex(index);
                  setCopyPhase("idle");
                }}
                onClick={() => {
                  setActiveIndex(index);
                  setCopyPhase("idle");
                }}
              >
                {item.className}
              </button>
            ))}
          </div>
        ) : null}

        <div className="modal-body">
          {imageUrl ? (
            <img src={imageUrl} alt={activeItem.className} />
          ) : (
            <div className="history-image-empty">…</div>
          )}
        </div>

        <div className="modal-foot">
          <div className="modal-foot-links">
            {record.originalImageUrl ? (
              <a
                href={record.originalImageUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="link-btn"
              >
                Source ↗
              </a>
            ) : null}
          </div>

          <div className="modal-foot-actions">
            <button
              type="button"
              className="pill-btn icon-action-btn modal-icon-btn"
              onClick={() => void handleCopy()}
              title={
                copyPhase === "copied"
                  ? "Copied"
                  : copyPhase === "failed"
                    ? "Copy failed"
                    : "Copy"
              }
              aria-label={
                copyPhase === "copied"
                  ? "Copied"
                  : copyPhase === "failed"
                    ? "Copy failed"
                    : "Copy"
              }
            >
              {copyPhase === "copied" ? (
                <CheckIcon size={15} />
              ) : copyPhase === "failed" ? (
                <ErrorIcon size={15} />
              ) : (
                <CopyIcon size={15} />
              )}
            </button>
            <button
              type="button"
              className="secondary-pill-btn icon-action-btn modal-icon-btn"
              onClick={() => downloadBlobToDevice(activeItem.blob, activeItem.filename)}
              title="Download"
              aria-label="Download"
            >
              <DownloadIcon size={15} />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

export default function HistoryStudio() {
  const [items, setItems] = useState<SavedCutoutRecord[]>([]);
  const [totalBytes, setTotalBytes] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [activeClass, setActiveClass] = useState<string>("all");
  const [page, setPage] = useState(0);
  const [confirmClear, setConfirmClear] = useState(false);
  const [previewState, setPreviewState] = useState<{
    record: SavedCutoutRecord;
    index: number;
  } | null>(null);

  const loadHistory = useCallback(async () => {
    try {
      const snapshot = await listCutoutRecords();
      setItems(snapshot.items);
      setTotalBytes(snapshot.totalBytes);
      setError(null);
    } catch (loadError) {
      setError(
        loadError instanceof Error ? loadError.message : "Couldn't load history."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadHistory();
    return subscribeCutoutHistoryChanges(() => {
      void loadHistory();
    });
  }, [loadHistory]);

  useEffect(() => {
    if (!confirmClear) return;
    const timer = window.setTimeout(() => setConfirmClear(false), 4000);
    return () => window.clearTimeout(timer);
  }, [confirmClear]);

  const classCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const record of items) {
      const seenInCard = new Set<string>();
      for (const garment of record.items) {
        if (seenInCard.has(garment.className)) continue;
        seenInCard.add(garment.className);
        counts.set(garment.className, (counts.get(garment.className) ?? 0) + 1);
      }
    }
    return [...counts.entries()].sort((a, b) => b[1] - a[1]);
  }, [items]);

  const filteredItems = useMemo(() => {
    if (activeClass === "all") return items;
    return items.filter((record) =>
      record.items.some((garment) => garment.className === activeClass)
    );
  }, [items, activeClass]);

  const totalPages = Math.max(1, Math.ceil(filteredItems.length / CARDS_PER_PAGE));

  useEffect(() => {
    if (
      activeClass !== "all" &&
      !items.some((record) =>
        record.items.some((garment) => garment.className === activeClass)
      )
    ) {
      setActiveClass("all");
    }
  }, [activeClass, items]);

  useEffect(() => {
    setPage((current) => Math.min(current, totalPages - 1));
  }, [totalPages]);

  const visibleItems = useMemo(() => {
    const start = page * CARDS_PER_PAGE;
    return filteredItems.slice(start, start + CARDS_PER_PAGE);
  }, [filteredItems, page]);

  const canPrev = page > 0;
  const canNext = (page + 1) * CARDS_PER_PAGE < filteredItems.length;

  async function handleDelete(id: string) {
    try {
      await deleteCutoutRecord(id);
      setPreviewState((current) => (current?.record.id === id ? null : current));
      await loadHistory();
    } catch (deleteError) {
      setError(
        deleteError instanceof Error ? deleteError.message : "Couldn't delete item."
      );
    }
  }

  async function handleClearAll() {
    if (!confirmClear) {
      setConfirmClear(true);
      return;
    }
    setConfirmClear(false);
    try {
      await clearCutoutRecords();
      setPreviewState(null);
      await loadHistory();
    } catch (clearError) {
      setError(
        clearError instanceof Error ? clearError.message : "Couldn't clear history."
      );
    }
  }

  return (
    <main className="options-shell">
      <header className="options-header">
        <div className="options-brand-wrap">
          <h1 className="options-title brand">fitryon</h1>
          <span className="options-divider" aria-hidden="true">/</span>
          <span className="options-section-name">Saved garments</span>
          {items.length > 0 ? (
            <span className="options-storage-text">
              {items.length} saved · {humanBytes(totalBytes)}
            </span>
          ) : null}
        </div>

        {items.length > 0 ? (
          <button
            type="button"
            className={`history-clear-btn ${confirmClear ? "confirm" : ""}`}
            onClick={() => void handleClearAll()}
          >
            {confirmClear ? "Confirm clear" : "Clear all"}
          </button>
        ) : null}
      </header>

      <section className="options-content">
        {classCounts.length > 1 ? (
          <div className="history-filters" role="tablist" aria-label="Filter garments">
            <button
              type="button"
              role="tab"
              aria-selected={activeClass === "all"}
              className={`filter-tab ${activeClass === "all" ? "active" : ""}`}
              onClick={() => {
                setActiveClass("all");
                setPage(0);
              }}
            >
              All <span className="filter-count">{items.length}</span>
            </button>
            {classCounts.map(([className, count]) => (
              <button
                key={className}
                type="button"
                role="tab"
                aria-selected={activeClass === className}
                className={`filter-tab ${activeClass === className ? "active" : ""}`}
                onClick={() => {
                  setActiveClass(className);
                  setPage(0);
                }}
              >
                {className} <span className="filter-count">{count}</span>
              </button>
            ))}
          </div>
        ) : null}

        {error ? <p className="history-error">{error}</p> : null}

        {loading ? (
          <p className="history-empty-text">Loading…</p>
        ) : visibleItems.length > 0 ? (
          <>
            <div className="gallery-grid">
              {visibleItems.map((record) => (
                <CutoutCard
                  key={record.id}
                  record={record}
                  onDelete={handleDelete}
                  onPreview={(targetRecord, itemIndex) =>
                    setPreviewState({ record: targetRecord, index: itemIndex })
                  }
                />
              ))}
            </div>

            {totalPages > 1 ? (
              <div className="history-pager">
                <button
                  type="button"
                  className={`history-nav-btn ${canPrev ? "active" : "disabled"}`}
                  onClick={() => setPage((current) => Math.max(0, current - 1))}
                  disabled={!canPrev}
                >
                  Previous
                </button>

                <span className="history-page-indicator">
                  {page + 1} / {totalPages}
                </span>

                <button
                  type="button"
                  className={`history-nav-btn ${canNext ? "active" : "disabled"}`}
                  onClick={() => setPage((current) => current + 1)}
                  disabled={!canNext}
                >
                  Next
                </button>
              </div>
            ) : null}
          </>
        ) : (
          <p className="history-empty-text">
            No cutouts yet. Hover an image on any page and click <strong>cutout</strong>.
          </p>
        )}
      </section>

      {previewState ? (
        <CutoutPreviewModal
          record={previewState.record}
          initialIndex={previewState.index}
          onClose={() => setPreviewState(null)}
        />
      ) : null}
    </main>
  );
}
