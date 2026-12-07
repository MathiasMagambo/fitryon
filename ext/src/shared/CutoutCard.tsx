import { useEffect, useRef, useState } from "react";

import { formatDateLine, formatTimeLine, humanBytes } from "./constants";
import {
  copyPngBlobToClipboard,
  downloadBlobToDevice
} from "./cutout-history";
import { CheckIcon, CloseIcon, CopyIcon, DownloadIcon, ErrorIcon } from "./Icons";
import type { SavedCutoutItem, SavedCutoutRecord } from "./local-types";

type CopyPhase = "idle" | "copied" | "failed";

type CutoutCardProps = {
  record: SavedCutoutRecord;
  compact?: boolean;
  onDelete: (id: string) => Promise<void> | void;
  onPreview?: (record: SavedCutoutRecord, itemIndex: number) => void;
};

export function useBlobObjectUrl(blob: Blob | null | undefined): string | null {
  const [url, setUrl] = useState<string | null>(null);

  useEffect(() => {
    if (!blob) {
      setUrl(null);
      return;
    }
    const objectUrl = URL.createObjectURL(blob);
    setUrl(objectUrl);
    return () => {
      URL.revokeObjectURL(objectUrl);
    };
  }, [blob]);

  return url;
}

function CutoutTile({
  item,
  selected,
  multi,
  onSelect,
  onPreview
}: {
  item: SavedCutoutItem;
  selected: boolean;
  multi: boolean;
  onSelect: () => void;
  onPreview?: () => void;
}) {
  const imageUrl = useBlobObjectUrl(item.blob);

  if (!multi) {
    return imageUrl ? (
      onPreview ? (
        <button
          type="button"
          className="history-image-trigger"
          onClick={onPreview}
          aria-label={`Preview ${item.className}`}
        >
          <img
            src={imageUrl}
            alt={item.className}
            loading="lazy"
            decoding="async"
          />
        </button>
      ) : (
        <img
          src={imageUrl}
          alt={item.className}
          loading="lazy"
          decoding="async"
        />
      )
    ) : (
      <div className="history-image-empty">…</div>
    );
  }

  return (
    <button
      type="button"
      className={`history-multi-tile ${selected ? "selected" : ""}`}
      onPointerEnter={onSelect}
      onMouseEnter={onSelect}
      onFocus={onSelect}
      onClick={() => {
        onSelect();
        onPreview?.();
      }}
      aria-pressed={selected}
      aria-label={`Select ${item.className}`}
    >
      {imageUrl ? (
        <img
          src={imageUrl}
          alt={item.className}
          loading="lazy"
          decoding="async"
        />
      ) : (
        <div className="history-image-empty">…</div>
      )}
    </button>
  );
}

export function computeVisiblePairs(itemCount: number): number[] {
  if (itemCount <= 2) return [0];
  const maxStart = itemCount - 2;
  const starts: number[] = [];
  for (let start = 0; start < maxStart; start += 2) {
    starts.push(start);
  }
  if (starts[starts.length - 1] !== maxStart) {
    starts.push(maxStart);
  }
  return starts;
}

export default function CutoutCard({
  record,
  compact = false,
  onDelete,
  onPreview
}: CutoutCardProps) {
  const [selectedIndex, setSelectedIndex] = useState(0);
  const [pairPage, setPairPage] = useState(0);
  const [copyPhase, setCopyPhase] = useState<CopyPhase>("idle");
  const [deleting, setDeleting] = useState(false);
  const resetTimerRef = useRef<number | null>(null);

  const pairStarts = computeVisiblePairs(record.items.length);
  const safePairPage = Math.min(pairPage, pairStarts.length - 1);
  const visibleStart = pairStarts[safePairPage] ?? 0;
  const safeIndex = Math.min(selectedIndex, Math.max(0, record.items.length - 1));
  const activeItem = record.items[safeIndex];
  const isMulti = record.items.length > 1;
  const hasCarousel = record.items.length > 2;
  const visibleItems = isMulti
    ? record.items.slice(visibleStart, visibleStart + 2)
    : record.items;

  useEffect(() => {
    setSelectedIndex(0);
    setPairPage(0);
    setCopyPhase("idle");
  }, [record.id]);

  useEffect(() => {
    return () => {
      if (resetTimerRef.current !== null) {
        window.clearTimeout(resetTimerRef.current);
      }
    };
  }, []);

  function scheduleCopyReset(delayMs = 1500) {
    if (resetTimerRef.current !== null) {
      window.clearTimeout(resetTimerRef.current);
    }
    resetTimerRef.current = window.setTimeout(() => {
      setCopyPhase("idle");
      resetTimerRef.current = null;
    }, delayMs);
  }

  function handleSelectItem(index: number) {
    if (index === selectedIndex) return;
    setSelectedIndex(index);
    if (copyPhase !== "idle") {
      if (resetTimerRef.current !== null) {
        window.clearTimeout(resetTimerRef.current);
        resetTimerRef.current = null;
      }
      setCopyPhase("idle");
    }
  }

  function goToPairPage(nextPage: number) {
    const clamped = Math.max(0, Math.min(nextPage, pairStarts.length - 1));
    setPairPage(clamped);
    const nextStart = pairStarts[clamped] ?? 0;
    if (safeIndex < nextStart || safeIndex >= nextStart + 2) {
      handleSelectItem(nextStart);
    }
  }

  async function handleCopy() {
    if (!activeItem) return;
    try {
      await copyPngBlobToClipboard(activeItem.blob);
      setCopyPhase("copied");
      scheduleCopyReset(1500);
    } catch {
      setCopyPhase("failed");
      scheduleCopyReset(1800);
    }
  }

  function handleDownload() {
    if (!activeItem) return;
    downloadBlobToDevice(activeItem.blob, activeItem.filename);
  }

  async function handleDelete() {
    if (deleting) return;
    setDeleting(true);
    try {
      await onDelete(record.id);
    } finally {
      setDeleting(false);
    }
  }

  if (!activeItem) return null;

  const copyLabel =
    copyPhase === "copied"
      ? "Copied"
      : copyPhase === "failed"
        ? "Copy failed"
        : `Copy ${activeItem.className}`;

  const canPrev = safePairPage > 0;
  const canNext = safePairPage < pairStarts.length - 1;

  return (
    <article className={`history-card ${compact ? "history-card-compact" : ""}`}>
      <button
        type="button"
        className="history-remove-btn"
        onClick={() => void handleDelete()}
        disabled={deleting}
        title="Delete"
        aria-label="Delete"
      >
        <CloseIcon size={compact ? 11 : 12} />
      </button>

      <div className={`history-image ${isMulti ? "history-image-multi" : ""}`}>
        {isMulti ? (
          <div className="history-multi-grid">
            {visibleItems.map((item, offset) => {
              const actualIndex = visibleStart + offset;
              return (
                <CutoutTile
                  key={item.id}
                  item={item}
                  selected={actualIndex === safeIndex}
                  multi
                  onSelect={() => handleSelectItem(actualIndex)}
                  onPreview={
                    onPreview ? () => onPreview(record, actualIndex) : undefined
                  }
                />
              );
            })}
          </div>
        ) : (
          <CutoutTile
            item={activeItem}
            selected
            multi={false}
            onSelect={() => handleSelectItem(0)}
            onPreview={onPreview ? () => onPreview(record, 0) : undefined}
          />
        )}

        {hasCarousel ? (
          <>
            <button
              type="button"
              className="history-chevron-btn prev"
              onClick={(event) => {
                event.stopPropagation();
                goToPairPage(safePairPage - 1);
              }}
              disabled={!canPrev}
              aria-label="Previous"
            >
              ‹
            </button>
            <button
              type="button"
              className="history-chevron-btn next"
              onClick={(event) => {
                event.stopPropagation();
                goToPairPage(safePairPage + 1);
              }}
              disabled={!canNext}
              aria-label="Next"
            >
              ›
            </button>
            <div className="history-dots" aria-hidden="true">
              {pairStarts.map((start, idx) => (
                <span
                  key={start}
                  className={`history-dot ${idx === safePairPage ? "active" : ""}`}
                />
              ))}
            </div>
          </>
        ) : null}
      </div>

      <div className="history-meta">
        <div className="history-caption-row">
          <span className="history-item-name">{activeItem.className}</span>
          {record.originalImageUrl ? (
            <a
              href={record.originalImageUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="link-btn history-source-link"
              title={record.originalImageUrl}
            >
              Source ↗
            </a>
          ) : null}
        </div>

        <div className="history-muted">
          {compact
            ? formatDateLine(record.createdAt)
            : `${formatDateLine(record.createdAt)} · ${formatTimeLine(record.createdAt)} · ${humanBytes(activeItem.byteSize)}`}
        </div>

        <div className="history-action-stack">
          <button
            type="button"
            className="pill-btn history-action-btn icon-action-btn"
            onClick={() => void handleCopy()}
            title={copyLabel}
            aria-label={copyLabel}
            data-copy-state={copyPhase}
          >
            {copyPhase === "copied" ? (
              <CheckIcon size={compact ? 14 : 15} />
            ) : copyPhase === "failed" ? (
              <ErrorIcon size={compact ? 14 : 15} />
            ) : (
              <CopyIcon size={compact ? 14 : 15} />
            )}
          </button>

          <button
            type="button"
            className="secondary-pill-btn history-action-btn icon-action-btn"
            onClick={handleDownload}
            title="Download"
            aria-label="Download"
          >
            <DownloadIcon size={compact ? 14 : 15} />
          </button>
        </div>
      </div>
    </article>
  );
}
