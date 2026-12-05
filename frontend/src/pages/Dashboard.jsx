import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, History, Loader2, ScanLine } from "lucide-react";
import EmptyState from "../components/common/EmptyState";
import ErrorBanner from "../components/common/ErrorBanner";
import MedicalDisclaimer from "../components/common/MedicalDisclaimer";
import StatusBadge from "../components/common/StatusBadge";
import { useAuth } from "../hooks/useAuth";
import { extractApiError } from "../services/api";
import { fetchSystemHealth, fetchXrayHistory } from "../services/xrayService";
import { formatDateTime, shortenId } from "../utils/formatters";
import "../components/dashboard/Dashboard.css";

export default function Dashboard() {
  const { user } = useAuth();

  const [historyData, setHistoryData] = useState(null);
  const [healthData, setHealthData] = useState(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState("");

  const loadDashboard = useCallback(async (signal) => {
    setIsLoading(true);
    setError("");
    try {
      const [historyRes, healthRes] = await Promise.all([
        fetchXrayHistory({ page: 1, pageSize: 10, signal }),
        fetchSystemHealth({ signal }).catch(() => null),
      ]);
      setHistoryData(historyRes);
      if (healthRes) {
        setHealthData(healthRes);
      }
    } catch (err) {
      const msg = extractApiError(err, "Unable to load recent analysis activity.");
      if (msg) setError(msg);
    } finally {
      if (!signal?.aborted) {
        setIsLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    loadDashboard(controller.signal);
    return () => controller.abort();
  }, [loadDashboard]);

  const items = historyData?.items || [];
  const totalAnalyses = historyData?.total_items ?? 0;
  const latestItem = items[0] || null;
  const recentFlaggedCount = items.filter((item) => item.any_threshold_crossed).length;
  const recentScopeLabel =
    totalAnalyses > items.length
      ? `Out of latest ${items.length} analyses`
      : `Across all ${items.length} analyses`;

  return (
    <>
      <section className="panel">
        <div className="panel-body dashboard-hero">
          <div>
            <h2 className="dashboard-greeting">
              Welcome, {user?.full_name || "Clinician"}
            </h2>
            <p className="dashboard-intro">
              Upload frontal chest X-rays to run the 3-model Cura ensemble across 14 thoracic
              findings and inspect Grad-CAM model attention overlays.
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

      <ErrorBanner message={error} onRetry={() => loadDashboard()} />

      <section className="metrics-strip" aria-label="Account analysis summary">
        <div className="metric-cell">
          <div className="metric-label">Total Analyses</div>
          <div className="metric-value tabular">
            {isLoading ? "—" : totalAnalyses}
          </div>
          <div className="metric-caption">
            Persisted records for your account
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
          <div className="metric-label">Threshold Findings (Recent)</div>
          <div className="metric-value tabular">
            {isLoading ? "—" : recentFlaggedCount}
          </div>
          <div className="metric-caption">
            {isLoading
              ? "Checking recent history"
              : items.length > 0
                ? recentScopeLabel
                : healthData?.execution?.device
                  ? `Inference engine: ${healthData.execution.device.toUpperCase()}`
                  : "Awaiting first analysis"}
          </div>
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="section-title">Recent Activity</h2>
            <p className="section-subtitle">
              Most recent chest X-ray analyses associated with your account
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
            description="Upload a PNG or JPEG chest radiograph to generate 14-class Cura probabilities and Grad-CAM attention visualizations."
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
                  {items.slice(0, 5).map((item) => (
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
              {items.slice(0, 5).map((item) => (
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
