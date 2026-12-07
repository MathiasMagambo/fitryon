import { useCallback, useEffect, useState } from "react";

import { humanBytes } from "../shared/constants";
import CutoutCard from "../shared/CutoutCard";
import {
  deleteCutoutRecord,
  listCutoutRecords,
  subscribeCutoutHistoryChanges
} from "../shared/cutout-history";
import type {
  GetLocalModelStatusResult,
  LocalModelStatus,
  SavedCutoutRecord
} from "../shared/local-types";

const POPUP_RECENT_LIMIT = 2;

export default function PopupApp() {
  const [status, setStatus] = useState<LocalModelStatus>("idle");
  const [items, setItems] = useState<SavedCutoutRecord[]>([]);
  const [totalBytes, setTotalBytes] = useState(0);
  const [loadingHistory, setLoadingHistory] = useState(true);

  const loadHistory = useCallback(async () => {
    try {
      const snapshot = await listCutoutRecords();
      setItems(snapshot.items);
      setTotalBytes(snapshot.totalBytes);
    } catch {
      setItems([]);
      setTotalBytes(0);
    } finally {
      setLoadingHistory(false);
    }
  }, []);

  useEffect(() => {
    chrome.runtime.sendMessage(
      { type: "GET_LOCAL_MODEL_STATUS" },
      (response: GetLocalModelStatusResult | undefined) => {
        if (chrome.runtime.lastError || !response?.ok) {
          setStatus("error");
          return;
        }
        setStatus(response.status);
      }
    );
  }, []);

  useEffect(() => {
    void loadHistory();
    return subscribeCutoutHistoryChanges(() => {
      void loadHistory();
    });
  }, [loadHistory]);

  function openFullHistory() {
    chrome.runtime.openOptionsPage(() => void chrome.runtime.lastError);
  }

  async function handleDelete(id: string) {
    await deleteCutoutRecord(id);
    await loadHistory();
  }

  const recentItems = items.slice(0, POPUP_RECENT_LIMIT);
  const exceptionalStatus =
    status === "loading"
      ? "Loading scanner…"
      : status === "error"
        ? "Scanner error"
        : null;

  return (
    <main className="popup-shell">
      <header className="popup-head">
        <div className="popup-brand-row">
          <h1 className="popup-title brand">fitryon</h1>
          {items.length > 0 ? (
            <span className="popup-meta-text">
              {items.length} saved · {humanBytes(totalBytes)}
            </span>
          ) : null}
        </div>

        <div className="popup-head-right">
          {exceptionalStatus ? (
            <span className={`status-alert status-${status}`} aria-live="polite">
              {exceptionalStatus}
            </span>
          ) : null}
          {items.length > 0 ? (
            <button
              type="button"
              className="link-btn popup-all-link"
              onClick={openFullHistory}
            >
              {items.length > POPUP_RECENT_LIMIT ? `All (${items.length})` : "Open"}
            </button>
          ) : null}
        </div>
      </header>

      {loadingHistory ? (
        <p className="popup-empty">Loading…</p>
      ) : recentItems.length > 0 ? (
        <div className="popup-history-grid">
          {recentItems.map((record) => (
            <CutoutCard
              key={record.id}
              record={record}
              compact
              onDelete={handleDelete}
            />
          ))}
        </div>
      ) : (
        <div className="popup-empty-box">
          <p className="popup-empty">
            No cutouts yet. Hover any photo and click <strong>cutout</strong>.
          </p>
        </div>
      )}
    </main>
  );
}
