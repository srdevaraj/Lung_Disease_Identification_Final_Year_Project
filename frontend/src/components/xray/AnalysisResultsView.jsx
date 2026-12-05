import { useState } from "react";
import { Link } from "react-router-dom";
import { ArrowLeft, ExternalLink, Info, PlusCircle } from "lucide-react";
import MedicalDisclaimer from "../common/MedicalDisclaimer";
import StatusBadge from "../common/StatusBadge";
import {
  formatBytes,
  formatDateTime,
  formatDiseaseLabel,
  formatDurationMs,
  formatProbabilityPercent,
} from "../../utils/formatters";
import "./XrayWorkspace.css";

export default function AnalysisResultsView({
  analysis,
  originalPreviewUrl = null,
  isPersistedRecordView = false,
  onResetAnalysis = null,
}) {
  const { classification, gradcam, image } = analysis;

  const hasOriginal = Boolean(originalPreviewUrl);
  const hasHeatmap = Boolean(gradcam?.generated && gradcam?.heatmap_png_base64);
  const hasOverlay = Boolean(gradcam?.generated && gradcam?.overlay_png_base64);

  const initialMode = hasOverlay ? "overlay" : hasOriginal ? "original" : "unavailable";
  const [viewMode, setViewMode] = useState(initialMode);

  const activeMode =
    viewMode === "overlay" && hasOverlay
      ? "overlay"
      : viewMode === "heatmap" && hasHeatmap
        ? "heatmap"
        : viewMode === "original" && hasOriginal
          ? "original"
          : hasOverlay
            ? "overlay"
            : hasOriginal
              ? "original"
              : hasHeatmap
                ? "heatmap"
                : "unavailable";

  const activeImageSrc =
    activeMode === "overlay"
      ? `data:${gradcam.image_mime_type || "image/png"};base64,${gradcam.overlay_png_base64}`
      : activeMode === "heatmap"
        ? `data:${gradcam.image_mime_type || "image/png"};base64,${gradcam.heatmap_png_base64}`
        : activeMode === "original"
          ? originalPreviewUrl
          : null;

  const positiveCount = classification?.positive_findings?.length ?? 0;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "20px" }}>
      {/* Top Action & Identification Bar */}
      <div className="results-header-bar">
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
            <h2 style={{ margin: 0, fontSize: "20px", fontWeight: 600, color: "var(--color-primary)" }}>
              {image?.filename || "Chest X-ray Analysis"}
            </h2>
            <StatusBadge variant={analysis.status === "completed" ? "success" : "neutral"}>
              {analysis.status}
            </StatusBadge>
          </div>
          <div
            className="mono"
            style={{ marginTop: "4px", fontSize: "12.5px", color: "var(--color-text-secondary)" }}
          >
            ID: {analysis.analysis_id} · {formatDateTime(analysis.created_at)}
          </div>
        </div>

        <div style={{ display: "flex", gap: "10px", flexWrap: "wrap" }}>
          {isPersistedRecordView ? (
            <Link to="/history" className="btn btn-secondary btn-sm">
              <ArrowLeft size={14} />
              Back to History
            </Link>
          ) : (
            <Link to={`/analyses/${analysis.analysis_id}`} className="btn btn-secondary btn-sm">
              <ExternalLink size={14} />
              Saved Record
            </Link>
          )}
          {typeof onResetAnalysis === "function" ? (
            <button type="button" className="btn btn-primary btn-sm" onClick={onResetAnalysis}>
              <PlusCircle size={14} />
              New X-ray Analysis
            </button>
          ) : (
            <Link to="/analyze" className="btn btn-primary btn-sm">
              <PlusCircle size={14} />
              New X-ray Analysis
            </Link>
          )}
        </div>
      </div>

      {/* Summary Strip */}
      <section className="results-summary-strip" aria-label="Inference summary">
        <div className="summary-cell">
          <div className="meta-kv-label">Findings Above Threshold</div>
          <div style={{ marginTop: "4px", fontSize: "19px", fontWeight: 600, color: "var(--color-primary)" }} className="tabular">
            {positiveCount} <span style={{ fontSize: "13px", fontWeight: 400, color: "var(--color-text-secondary)" }}>/ {classification.predictions.length} classes</span>
          </div>
        </div>

        <div className="summary-cell">
          <div className="meta-kv-label">Ensemble &amp; Device</div>
          <div style={{ marginTop: "4px", fontSize: "13.5px", fontWeight: 500 }}>
            {classification.ensemble_type} · {classification.device.toUpperCase()}
          </div>
        </div>

        <div className="summary-cell">
          <div className="meta-kv-label">Classification Time</div>
          <div style={{ marginTop: "4px", fontSize: "15px", fontWeight: 600 }} className="tabular">
            {formatDurationMs(classification.inference_time_ms)}
          </div>
        </div>

        <div className="summary-cell">
          <div className="meta-kv-label">Grad-CAM Target</div>
          <div style={{ marginTop: "4px", fontSize: "13.5px", fontWeight: 500 }}>
            {gradcam?.generated
              ? `${formatDiseaseLabel(gradcam.disease_name)} (${gradcam.granularity === "ensemble" ? "Ensemble" : gradcam.model_name})`
              : "Not generated"}
          </div>
        </div>
      </section>

      {/* Main Workspace: Image Viewer + 14-Class Findings */}
      <div className="results-workspace-grid">
        {/* A. Image & Explainability Viewer */}
        <section className="panel">
          <div className="panel-header">
            <div>
              <h3 className="section-title">Imaging &amp; Attention Viewer</h3>
              <p className="section-subtitle">
                {image.format} · {image.width} × {image.height} px · {formatBytes(image.size_bytes)}
              </p>
            </div>
            {(hasOriginal || hasHeatmap || hasOverlay) && (
              <div className="viewer-tabs" role="tablist" aria-label="Image view mode">
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeMode === "original"}
                  className={`viewer-tab ${activeMode === "original" ? "active" : ""}`}
                  disabled={!hasOriginal}
                  onClick={() => setViewMode("original")}
                >
                  Original
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeMode === "heatmap"}
                  className={`viewer-tab ${activeMode === "heatmap" ? "active" : ""}`}
                  disabled={!hasHeatmap}
                  onClick={() => setViewMode("heatmap")}
                >
                  Heatmap
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeMode === "overlay"}
                  className={`viewer-tab ${activeMode === "overlay" ? "active" : ""}`}
                  disabled={!hasOverlay}
                  onClick={() => setViewMode("overlay")}
                >
                  Overlay
                </button>
              </div>
            )}
          </div>

          <div className="panel-body" style={{ display: "flex", flexDirection: "column", gap: "14px" }}>
            {activeImageSrc ? (
              <>
                <div className="preview-stage">
                  <img
                    src={activeImageSrc}
                    alt={
                      activeMode === "overlay"
                        ? `Grad-CAM overlay for ${gradcam.disease_name}`
                        : activeMode === "heatmap"
                          ? `Grad-CAM heatmap for ${gradcam.disease_name}`
                          : `Original uploaded radiograph ${image.filename || ""}`
                    }
                  />
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: "12.5px", color: "var(--color-text-secondary)", flexWrap: "wrap", gap: "8px" }}>
                  <span>
                    View:{" "}
                    <strong style={{ color: "var(--color-text-primary)" }}>
                      {activeMode === "overlay"
                        ? `Grad-CAM Overlay (${formatDiseaseLabel(gradcam.disease_name)})`
                        : activeMode === "heatmap"
                          ? `Grad-CAM Heatmap (${formatDiseaseLabel(gradcam.disease_name)})`
                          : "Original Uploaded X-ray"}
                    </strong>
                  </span>
                  {gradcam?.colormap && activeMode !== "original" && (
                    <span className="mono">{gradcam.colormap}</span>
                  )}
                </div>
              </>
            ) : (
              <div className="callout callout-info">
                <Info size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
                <div>
                  <strong>Image Payloads Not Persisted:</strong>{" "}
                  {isPersistedRecordView
                    ? "For patient data minimization, uploaded X-ray bytes and Base64 Grad-CAM PNG images are not stored in PostgreSQL and are only displayed in the live analysis session."
                    : "No image visualization is available for this record."}
                </div>
              </div>
            )}

            {gradcam && !gradcam.generated && gradcam.reason && (
              <div className="callout callout-info">
                <Info size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
                <div>{gradcam.reason}</div>
              </div>
            )}

            {/* Model & Grad-CAM Technical Metadata */}
            <div
              style={{
                paddingTop: "12px",
                borderTop: "1px solid var(--color-border)",
                display: "flex",
                flexDirection: "column",
                gap: "8px",
                fontSize: "12.5px",
              }}
            >
              <div>
                <span style={{ color: "var(--color-text-secondary)" }}>Model: </span>
                <span style={{ fontWeight: 500 }}>{classification.model_name}</span>
              </div>
              <div>
                <span style={{ color: "var(--color-text-secondary)" }}>Architectures: </span>
                <span className="mono">{classification.architectures.join(", ")}</span>
              </div>
              {gradcam?.generated && (
                <>
                  <div>
                    <span style={{ color: "var(--color-text-secondary)" }}>Grad-CAM Processing: </span>
                    <span className="tabular">{formatDurationMs(gradcam.processing_time_ms)}</span>
                  </div>
                  {gradcam.target_layers && Object.keys(gradcam.target_layers).length > 0 && (
                    <div>
                      <span style={{ color: "var(--color-text-secondary)" }}>Target Layers: </span>
                      <span className="mono">
                        {Object.entries(gradcam.target_layers)
                          .map(([arch, layer]) => `${arch}:${layer}`)
                          .join(" · ")}
                      </span>
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
        </section>

        {/* B. 14-Class Classification Findings */}
        <section className="panel">
          <div className="panel-header">
            <div>
              <h3 className="section-title">14-Class Classification Findings</h3>
              <p className="section-subtitle">{classification.summary_message}</p>
            </div>
            <StatusBadge variant={classification.any_threshold_crossed ? "warning" : "neutral"}>
              {classification.any_threshold_crossed
                ? `${positiveCount} Above Threshold`
                : "No Threshold Crossed"}
            </StatusBadge>
          </div>

          <div className="table-scroll findings-desktop-table">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Finding</th>
                  <th>Score vs. Threshold</th>
                  <th style={{ textAlign: "right" }}>Prob.</th>
                  <th style={{ textAlign: "right" }}>Threshold</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {classification.predictions.map((item) => {
                  const pct = Math.max(0, Math.min(100, item.probability * 100));
                  const threshPct = Math.max(0, Math.min(100, item.threshold * 100));
                  return (
                    <tr key={item.disease_name}>
                      <td style={{ fontWeight: item.predicted ? 600 : 500 }}>
                        {formatDiseaseLabel(item.disease_name)}
                      </td>
                      <td>
                        <div
                          className="prob-bar-track"
                          aria-label={`${formatDiseaseLabel(item.disease_name)} probability ${pct.toFixed(1)}% against threshold ${threshPct.toFixed(0)}%`}
                        >
                          <div
                            className={`prob-bar-fill ${item.predicted ? "above" : "below"}`}
                            style={{ width: `${pct}%` }}
                          />
                          <div
                            className="prob-threshold-marker"
                            style={{ left: `${threshPct}%` }}
                            title={`Official threshold: ${threshPct.toFixed(0)}%`}
                          />
                        </div>
                      </td>
                      <td style={{ textAlign: "right", fontWeight: 500 }} className="mono">
                        {formatProbabilityPercent(item.probability)}
                      </td>
                      <td
                        style={{ textAlign: "right", color: "var(--color-text-secondary)" }}
                        className="mono"
                      >
                        {formatProbabilityPercent(item.threshold)}
                      </td>
                      <td>
                        <StatusBadge variant={item.predicted ? "warning" : "neutral"}>
                          {item.predicted ? "Above Threshold" : "Below Threshold"}
                        </StatusBadge>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Mobile compact findings layout */}
          <div className="findings-mobile-list">
            {classification.predictions.map((item) => {
              const pct = Math.max(0, Math.min(100, item.probability * 100));
              const threshPct = Math.max(0, Math.min(100, item.threshold * 100));
              return (
                <div key={item.disease_name} className="finding-mobile-row">
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px" }}>
                    <span style={{ fontWeight: item.predicted ? 600 : 500 }}>
                      {formatDiseaseLabel(item.disease_name)}
                    </span>
                    <StatusBadge variant={item.predicted ? "warning" : "neutral"}>
                      {item.predicted ? "Above Threshold" : "Below Threshold"}
                    </StatusBadge>
                  </div>
                  <div className="prob-bar-track">
                    <div
                      className={`prob-bar-fill ${item.predicted ? "above" : "below"}`}
                      style={{ width: `${pct}%` }}
                    />
                    <div className="prob-threshold-marker" style={{ left: `${threshPct}%` }} />
                  </div>
                  <div
                    className="mono"
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      fontSize: "12px",
                      color: "var(--color-text-secondary)",
                    }}
                  >
                    <span>Probability: {formatProbabilityPercent(item.probability)}</span>
                    <span>Threshold: {formatProbabilityPercent(item.threshold)}</span>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      </div>

      <MedicalDisclaimer showGradcamNote={Boolean(gradcam?.generated || gradcam?.requested)} />
    </div>
  );
}
