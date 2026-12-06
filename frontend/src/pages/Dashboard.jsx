import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, History, Loader2, ScanLine } from "lucide-react";
import EmptyState from "../components/common/EmptyState";
import ErrorBanner from "../components/common/ErrorBanner";
import MedicalDisclaimer from "../components/common/MedicalDisclaimer";
import StatusBadge from "../components/common/StatusBadge";
import { useAuth } from "../hooks/useAuth";
import { extractApiError } from "../services/api";
import { fetchXrayHistory } from "../services/xrayService";
import { formatDateTime, shortenId } from "../utils/formatters";
import "../components/dashboard/Dashboard.css";

const RECENT_ACTIVITY_LIMIT = 5;

export default function Dashboard() {
  const { user } = useAuth();

  const [historyData, setHistoryData] = useState(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState("");

  const activeControllerRef = useRef(null);

  const loadDashboard = useCallback(async () => {
    if (activeControllerRef.current) {
      activeControllerRef.current.abort();
    }
    const controller = new AbortController();
    activeControllerRef.current = controller;

    setIsLoading(true);
    setError("");
    try {
      const historyRes = await fetchXrayHistory({
        page: 1,
        pageSize: RECENT_ACTIVITY_LIMIT,
        signal: controller.signal,
      });
      if (!controller.signal.aborted) {
        setHistoryData(historyRes);
      }
    } catch (err) {
      if (!controller.signal.aborted) {
        const msg = extractApiError(err, "Unable to load recent analysis activity.");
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
    loadDashboard();
    return () => {
      if (activeControllerRef.current) {
        activeControllerRef.current.abort();
        activeControllerRef.current = null;
      }
    };
  }, [loadDashboard]);

  const items = historyData?.items || [];
  const totalAnalyses = historyData?.total_items ?? 0;
  const totalPages = historyData?.total_pages ?? 0;
  const latestItem = items[0] || null;
  const recentFlaggedCount = items.filter((item) => item.any_threshold_crossed).length;
  const isPartialWindow = totalAnalyses > items.length;

  return (
    <>
      <section className="panel">
        <div className="panel-body dashboard-hero">
          <div>
            <h2 className="dashboard-greeting">
              Welcome, {user?.full_name || "Clinician"}
            </h2>
            <p className="dashboard-intro">
              Upload frontal chest radiographs in ChestXray GenAI to run automated 14-class screening
              (powered by the underlying Cura three-model ensemble), inspect Grad-CAM visual attention
              overlays, and generate grounded preliminary draft reports.
            </p>
          </div>
          <div className="dashboard-actions">
            <Link to="/analyze" className="btn btn-accent">
              <ScanLine size={16} />
              New X-ray Analysis
            </Link>
            <Link to="/history" className="btn btn-secondary">
              <History size={16} />
              View Analysis History
            </Link>
          </div>
        </div>
      </section>

      <ErrorBanner message={error} onRetry={loadDashboard} />

      <section className="metrics-strip" aria-label="Account analysis summary">
        <div className="metric-cell">
          <div className="metric-label">Total Analyses</div>
          <div className="metric-value tabular">
            {isLoading ? "—" : totalAnalyses}
          </div>
          <div className="metric-caption">
            {isLoading
              ? "Loading account total"
              : "Total persisted records for your account"}
          </div>
        </div>

        <div className="metric-cell">
          <div className="metric-label">Latest Analysis</div>
          <div className="metric-value" style={{ fontSize: "18px", paddingTop: "4px" }}>
            {isLoading
              ? "—"
              : latestItem
                ? formatDateTime(latestItem.created_at)
                : "No analyses yet"}
          </div>
          <div className="metric-caption">
            {latestItem?.filename ? `File: ${latestItem.filename}` : "Upload an image to begin"}
          </div>
        </div>

        <div className="metric-cell">
          <div className="metric-label">
            {isPartialWindow
              ? `Flagged in Latest ${items.length}`
              : "Threshold-Crossing Studies"}
          </div>
          <div className="metric-value tabular">
            {isLoading
              ? "—"
              : items.length > 0
                ? `${recentFlaggedCount} of ${items.length}`
                : "0"}
          </div>
          <div className="metric-caption">
            {isLoading
              ? "Checking recent records"
              : items.length === 0
                ? "Awaiting first analysis"
                : isPartialWindow
                  ? `Recent ${items.length} of ${totalAnalyses} total (full aggregate not fetched)`
                  : `Verified across all ${totalAnalyses} account records`}
          </div>
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="section-title">Recent Activity</h2>
            <p className="section-subtitle">
              {isLoading
                ? "Loading most recent chest X-ray analyses"
                : isPartialWindow
                  ? `Showing latest ${items.length} of ${totalAnalyses} total analyses (newest first)`
                  : `Most recent chest X-ray analyses associated with your account (${items.length})`}
            </p>
          </div>
          <Link to="/history" className="btn btn-ghost btn-sm">
            All records
            <ArrowRight size={14} />
          </Link>
        </div>

        {isLoading ? (
          <div
            style={{
              padding: "40px 24px",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              gap: "10px",
              color: "var(--color-text-secondary)",
            }}
          >
            <Loader2 size={18} className="spin" />
            <span>Loading recent analyses...</span>
          </div>
        ) : items.length === 0 ? (
          <EmptyState
            icon={ScanLine}
            title="No chest X-ray analyses recorded yet"
            description="Upload a PNG or JPEG chest radiograph in ChestXray GenAI to run 14-class screening, inspect Grad-CAM attention overlays, and draft a preliminary report."
            action={
              <Link to="/analyze" className="btn btn-primary">
                <ScanLine size={16} />
                Analyze First X-ray
              </Link>
            }
          />
        ) : (
          <>
            <div className="table-scroll desktop-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Filename</th>
                    <th>Analysis ID</th>
                    <th>Date</th>
                    <th>Status</th>
                    <th>Classification Summary</th>
                    <th style={{ textAlign: "right" }}>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {items.map((item) => (
                    <tr key={item.analysis_id}>
                      <td style={{ fontWeight: 500 }}>
                        {item.filename || "Unnamed upload"}
                      </td>
                      <td className="mono" title={item.analysis_id}>
                        {shortenId(item.analysis_id)}
                      </td>
                      <td className="tabular" style={{ whiteSpace: "nowrap" }}>
                        {formatDateTime(item.created_at)}
                      </td>
                      <td>
                        <StatusBadge variant={item.status === "completed" ? "success" : "neutral"}>
                          {item.status}
                        </StatusBadge>
                      </td>
                      <td style={{ maxWidth: "360px", color: "var(--color-text-secondary)" }}>
                        {item.summary_message}
                      </td>
                      <td style={{ textAlign: "right" }}>
                        <Link
                          to={`/analyses/${item.analysis_id}`}
                          className="btn btn-secondary btn-sm"
                        >
                          View details
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="mobile-card-list">
              {items.map((item) => (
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
      </section>

      <MedicalDisclaimer />
    </>
  );
}
