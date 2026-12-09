import { useState } from "react";
import { Link } from "react-router-dom";
import { AlertTriangle, ArrowLeft, ExternalLink, Info, PlusCircle } from "lucide-react";
import MedicalDisclaimer from "../common/MedicalDisclaimer";
import StatusBadge from "../common/StatusBadge";
import {
  formatBytes,
  formatDateTime,
  formatDiseaseLabel,
  formatDistancePoints,
  formatDurationMs,
  formatPolarityStatus,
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
  const borderlineCount = classification?.borderline_findings?.length ?? 0;
  const classificationStatus =
    classification?.classification_status ||
    (positiveCount > 0 ? "DISEASE_PREDICTED" : borderlineCount > 0 ? "BORDERLINE" : "NO_THRESHOLD_CROSSED");
  const isPredicted = classificationStatus === "DISEASE_PREDICTED";
  const isBorderline = classificationStatus === "BORDERLINE";
  const topRanked = (classification?.top_ranked_findings || []).slice(0, 3);
  const qualityWarnings = image?.quality_warnings || [];

  const statusBadgeVariant = isPredicted ? "warning" : isBorderline ? "accent" : "neutral";
  const statusBadgeLabel = isPredicted
    ? `${positiveCount} Above Threshold`
    : isBorderline
      ? "Borderline / Near-Threshold"
      : "No Threshold Crossed";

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
          <div className="meta-kv-label">Classification State</div>
          <div style={{ marginTop: "6px", display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
            <StatusBadge variant={statusBadgeVariant}>{statusBadgeLabel}</StatusBadge>
            <span style={{ fontSize: "12px", color: "var(--color-text-secondary)" }} className="tabular">
              {positiveCount} / {classification.predictions.length} above
              {isBorderline ? ` · ${borderlineCount} near` : ""}
            </span>
          </div>
        </div>

        <div className="summary-cell">
          <div className="meta-kv-label">Operating Profile &amp; Device</div>
          <div style={{ marginTop: "4px", fontSize: "13px", fontWeight: 500, color: "var(--color-primary)" }}>
            {classification.operating_profile_label || "Official Baseline Profile"}
          </div>
          <div style={{ marginTop: "2px", fontSize: "12px", color: "var(--color-text-secondary)" }}>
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

      {/* Non-Diagnostic State Guidance & Upload Quality Safeguards */}
      {isBorderline && (
        <div className="callout callout-info" role="status">
          <Info size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
          <div>
            <strong>Borderline / Near-Threshold Result:</strong> Some predicted probabilities are close to their configured thresholds (within{" "}
            {Math.round((classification.near_threshold_margin ?? 0.1) * 100)} percentage points). This result requires careful clinical review.
          </div>
        </div>
      )}

      {!isPredicted && !isBorderline && (
        <div className="callout callout-info" role="status">
          <Info size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
          <div>
            <strong>No disease probability crossed the configured thresholds.</strong> Below-threshold screening probabilities do not confirm a medically normal radiograph and require review by a qualified clinician.
          </div>
        </div>
      )}

      {qualityWarnings.length > 0 && (
        <div className="callout callout-warning" role="alert">
          <AlertTriangle size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
          <div>
            <strong>Image Quality &amp; Polarity Notices:</strong>
            <ul style={{ margin: "4px 0 0 18px", padding: 0 }}>
              {qualityWarnings.map((warning, idx) => (
                <li key={idx}>{warning}</li>
              ))}
            </ul>
          </div>
        </div>
      )}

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
              {(image?.original_mode || image?.polarity_status) && (
                <div>
                  <span style={{ color: "var(--color-text-secondary)" }}>Input Pipeline: </span>
                  <span className="mono">
                    {image.original_mode || "RGB"}
                    {image.bit_depth ? ` · ${image.bit_depth}-bit` : ""}
                    {image.polarity_status ? ` · ${formatPolarityStatus(image.polarity_status)}` : ""}
                  </span>
                </div>
              )}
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
            <StatusBadge variant={statusBadgeVariant}>{statusBadgeLabel}</StatusBadge>
          </div>

          {topRanked.length > 0 && (
            <div className="top-ranked-strip" aria-label="Top-ranked screening probabilities">
              <div className="meta-kv-label" style={{ gridColumn: "1 / -1", marginBottom: "2px" }}>
                Highest-Ranked Categories &amp; Distance to Operating Threshold
              </div>
              {topRanked.map((entry) => (
                <div key={entry.disease_name} className="top-ranked-item">
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px" }}>
                    <span style={{ fontWeight: 600, fontSize: "13px", color: "var(--color-primary)" }}>
                      {formatDiseaseLabel(entry.disease_name)}
                    </span>
                    <StatusBadge
                      variant={entry.predicted ? "warning" : entry.near_threshold ? "accent" : "neutral"}
                    >
                      {formatProbabilityPercent(entry.probability)}
                    </StatusBadge>
                  </div>
                  <div className="mono" style={{ fontSize: "11.5px", color: "var(--color-text-secondary)", marginTop: "4px" }}>
                    Thresh {formatProbabilityPercent(entry.threshold)} · Margin{" "}
                    {formatDistancePoints(entry.distance_from_threshold)}
                  </div>
                </div>
              ))}
            </div>
          )}

          <div className="table-scroll findings-desktop-table">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Finding</th>
                  <th>Score vs. Threshold</th>
                  <th style={{ textAlign: "right" }}>Prob.</th>
                  <th style={{ textAlign: "right" }}>Threshold</th>
                  <th style={{ textAlign: "right" }}>Margin</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {classification.predictions.map((item) => {
                  const pct = Math.max(0, Math.min(100, item.probability * 100));
                  const threshPct = Math.max(0, Math.min(100, item.threshold * 100));
                  const dist =
                    typeof item.distance_from_threshold === "number"
                      ? item.distance_from_threshold
                      : item.probability - item.threshold;
                  const isNear = Boolean(item.near_threshold);
                  return (
                    <tr key={item.disease_name}>
                      <td style={{ fontWeight: item.predicted || isNear ? 600 : 500 }}>
                        {formatDiseaseLabel(item.disease_name)}
                      </td>
                      <td>
                        <div
                          className="prob-bar-track"
                          aria-label={`${formatDiseaseLabel(item.disease_name)} probability ${pct.toFixed(1)}% against threshold ${threshPct.toFixed(0)}%`}
                        >
                          <div
                            className={`prob-bar-fill ${item.predicted ? "above" : isNear ? "near" : "below"}`}
                            style={{ width: `${pct}%` }}
                          />
                          <div
                            className="prob-threshold-marker"
                            style={{ left: `${threshPct}%` }}
                            title={`Operating threshold: ${threshPct.toFixed(0)}%`}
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
                      <td
                        style={{ textAlign: "right", color: "var(--color-text-secondary)" }}
                        className="mono"
                      >
                        {formatDistancePoints(dist)}
                      </td>
                      <td>
                        <StatusBadge variant={item.predicted ? "warning" : isNear ? "accent" : "neutral"}>
                          {item.predicted
                            ? "Above Threshold"
                            : isNear
                              ? "Near Threshold"
                              : "Below Threshold"}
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
              const dist =
                typeof item.distance_from_threshold === "number"
                  ? item.distance_from_threshold
                  : item.probability - item.threshold;
              const isNear = Boolean(item.near_threshold);
              return (
                <div key={item.disease_name} className="finding-mobile-row">
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px" }}>
                    <span style={{ fontWeight: item.predicted || isNear ? 600 : 500 }}>
                      {formatDiseaseLabel(item.disease_name)}
                    </span>
                    <StatusBadge variant={item.predicted ? "warning" : isNear ? "accent" : "neutral"}>
                      {item.predicted
                        ? "Above Threshold"
                        : isNear
                          ? "Near Threshold"
                          : "Below Threshold"}
                    </StatusBadge>
                  </div>
                  <div className="prob-bar-track">
                    <div
                      className={`prob-bar-fill ${item.predicted ? "above" : isNear ? "near" : "below"}`}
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
                      flexWrap: "wrap",
                      gap: "6px",
                    }}
                  >
                    <span>Prob: {formatProbabilityPercent(item.probability)}</span>
                    <span>Thresh: {formatProbabilityPercent(item.threshold)}</span>
                    <span>Margin: {formatDistancePoints(dist)}</span>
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
