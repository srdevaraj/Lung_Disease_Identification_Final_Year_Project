import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { ChevronLeft, ChevronRight, History, Loader2, ScanLine, Search } from "lucide-react";
import EmptyState from "../components/common/EmptyState";
import ErrorBanner from "../components/common/ErrorBanner";
import MedicalDisclaimer from "../components/common/MedicalDisclaimer";
import StatusBadge from "../components/common/StatusBadge";
import { extractApiError } from "../services/api";
import { fetchXrayHistory } from "../services/xrayService";
import { formatDateTime, shortenId } from "../utils/formatters";
import "../components/dashboard/Dashboard.css";

const PAGE_SIZE = 10;

export default function AnalysisHistory() {
  const [page, setPage] = useState(1);
  const [searchQuery, setSearchQuery] = useState("");
  const [historyData, setHistoryData] = useState(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState("");

  const activeControllerRef = useRef(null);

  const loadHistory = useCallback(async (targetPage) => {
    if (activeControllerRef.current) {
      activeControllerRef.current.abort();
    }
    const controller = new AbortController();
    activeControllerRef.current = controller;

    setIsLoading(true);
    setError("");
    try {
      const data = await fetchXrayHistory({
        page: targetPage,
        pageSize: PAGE_SIZE,
        signal: controller.signal,
      });
      if (!controller.signal.aborted) {
        setHistoryData(data);
      }
    } catch (err) {
      if (!controller.signal.aborted) {
        const msg = extractApiError(err, "Unable to load analysis history.");
        if (msg) setError(msg);
      }
    } finally {
      if (activeControllerRef.current === controller) {
        activeControllerRef.current = null;
      }
      if (!controller.signal.aborted) {
        setIsLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    loadHistory(page);
    return () => {
      if (activeControllerRef.current) {
        activeControllerRef.current.abort();
        activeControllerRef.current = null;
      }
    };
  }, [page, loadHistory]);

  const items = historyData?.items || [];
  const serverPage = historyData?.page ?? page;
  const serverPageSize = historyData?.page_size ?? PAGE_SIZE;
  const totalItems = historyData?.total_items ?? 0;
  const totalPages = historyData?.total_pages ?? 0;

  const startIndex = totalItems === 0 ? 0 : (serverPage - 1) * serverPageSize + 1;
  const endIndex = totalItems === 0 ? 0 : Math.min(totalItems, startIndex + items.length - 1);

  const filteredItems = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return items;
    return items.filter((item) => {
      const filename = (item.filename || "").toLowerCase();
      const id = (item.analysis_id || "").toLowerCase();
      return filename.includes(q) || id.includes(q);
    });
  }, [items, searchQuery]);

  function handlePageChange(nextPage) {
    if (isLoading) return;
    if (nextPage < 1) return;
    if (totalPages > 0 && nextPage > totalPages) return;
    if (nextPage === page) return;
    setPage(nextPage);
  }

  return (
    <>
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="section-title">Analysis History</h2>
            <p className="section-subtitle">
              {totalItems === 0
                ? "Chronological record of chest X-ray analyses owned by your account"
                : `Showing ${startIndex}–${endIndex} of ${totalItems} analyses owned by your account (newest first)`}
            </p>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
            <div style={{ position: "relative", minWidth: "240px" }}>
              <Search
                size={15}
                style={{
                  position: "absolute",
                  left: "10px",
                  top: "50%",
                  transform: "translateY(-50%)",
                  color: "var(--color-text-secondary)",
                }}
              />
              <input
                type="search"
                className="form-input"
                style={{ height: "34px", paddingLeft: "32px", fontSize: "13px" }}
                placeholder="Filter current page by filename or ID..."
                aria-label="Filter current page records by filename or analysis ID"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
              />
            </div>
            <Link to="/analyze" className="btn btn-accent btn-sm">
              <ScanLine size={14} />
              New Analysis
            </Link>
          </div>
        </div>

        {error && (
          <div style={{ padding: "16px 24px 0" }}>
            <ErrorBanner message={error} onRetry={() => loadHistory(page)} />
          </div>
        )}

        {isLoading ? (
          <div
            style={{
              padding: "48px 24px",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              gap: "10px",
              color: "var(--color-text-secondary)",
            }}
          >
            <Loader2 size={18} className="spin" />
            <span>Loading page {page} of analysis history...</span>
          </div>
        ) : items.length === 0 && !error ? (
          <EmptyState
            icon={History}
            title="No analysis history yet"
            description="Completed chest X-ray classifications will appear here with timestamps, threshold summaries, and full 14-class prediction details."
            action={
              <Link to="/analyze" className="btn btn-primary">
                <ScanLine size={16} />
                Run First Analysis
              </Link>
            }
          />
        ) : filteredItems.length === 0 ? (
          <EmptyState
            icon={Search}
            title="No matching records on this page"
            description={`No records on page ${serverPage} match your filename or analysis ID filter.`}
            action={
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setSearchQuery("")}
              >
                Clear Filter
              </button>
            }
          />
        ) : (
          <>
            <div className="table-scroll desktop-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Analysis ID</th>
                    <th>Filename</th>
                    <th>Date</th>
                    <th>Summary</th>
                    <th>Status</th>
                    <th style={{ textAlign: "right" }}>View</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredItems.map((item) => (
                    <tr key={item.analysis_id}>
                      <td className="mono" title={item.analysis_id}>
                        {shortenId(item.analysis_id)}
                      </td>
                      <td style={{ fontWeight: 500 }}>
                        {item.filename || "Unnamed upload"}
                      </td>
                      <td className="tabular" style={{ whiteSpace: "nowrap" }}>
                        {formatDateTime(item.created_at)}
                      </td>
                      <td style={{ maxWidth: "380px", color: "var(--color-text-secondary)" }}>
                        {item.summary_message}
                      </td>
                      <td>
                        <StatusBadge variant={item.status === "completed" ? "success" : "neutral"}>
                          {item.status}
                        </StatusBadge>
                      </td>
                      <td style={{ textAlign: "right" }}>
                        <Link
                          to={`/analyses/${item.analysis_id}`}
                          className="btn btn-secondary btn-sm"
                        >
                          View
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="mobile-card-list">
              {filteredItems.map((item) => (
                <div key={item.analysis_id} className="mobile-record-card">
                  <div style={{ display: "flex", justifyContent: "space-between", gap: "8px" }}>
                    <strong style={{ fontSize: "14px" }}>
                      {item.filename || "Unnamed upload"}
                    </strong>
                    <StatusBadge variant={item.status === "completed" ? "success" : "neutral"}>
                      {item.status}
                    </StatusBadge>
                  </div>
                  <div
                    className="mono"
                    style={{ fontSize: "12px", color: "var(--color-text-secondary)" }}
                  >
                    {shortenId(item.analysis_id)} · {formatDateTime(item.created_at)}
                  </div>
                  <div style={{ fontSize: "13px", color: "var(--color-text-secondary)" }}>
                    {item.summary_message}
                  </div>
                  <div>
                    <Link
                      to={`/analyses/${item.analysis_id}`}
                      className="btn btn-secondary btn-sm"
                    >
                      View details
                    </Link>
                  </div>
                </div>
              ))}
            </div>
          </>
        )}

        {totalPages > 0 && (
          <div
            style={{
              padding: "14px 24px",
              borderTop: "1px solid var(--color-border)",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "12px",
              flexWrap: "wrap",
            }}
          >
            <span className="tabular" style={{ fontSize: "13px", color: "var(--color-text-secondary)" }}>
              Page {serverPage} of {totalPages} · {totalItems} total records
              {searchQuery.trim() ? ` (${filteredItems.length} matching on page)` : ""}
            </span>
            <div style={{ display: "flex", gap: "8px" }}>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={serverPage <= 1 || isLoading}
                onClick={() => handlePageChange(serverPage - 1)}
              >
                <ChevronLeft size={14} />
                Previous
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={serverPage >= totalPages || isLoading}
                onClick={() => handlePageChange(serverPage + 1)}
              >
                Next
                <ChevronRight size={14} />
              </button>
            </div>
          </div>
        )}
      </section>

      <MedicalDisclaimer />
    </>
  );
}
