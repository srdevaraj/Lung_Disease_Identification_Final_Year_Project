import { useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  ExternalLink,
  Info,
  PlusCircle,
} from "lucide-react";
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
import {
  buildModelComparisonData,
  formatRawModelScore,
} from "../../utils/modelComparison";
import "./XrayWorkspace.css";

function buildStructuredDetailsFromClassification(
  classification,
  classificationStatus
) {
  if (classification?.final_result_details) {
    return classification.final_result_details;
  }
  const profileLabel =
    classification?.operating_profile_label || "Official Baseline Profile";
  const profileId = classification?.operating_profile || "official_baseline";
  const positive = classification?.positive_findings || [];
  const borderline = classification?.borderline_findings || [];
  const predsByName = Object.fromEntries(
    (classification?.predictions || []).map((p) => [p.disease_name, p])
  );
  const total = classification?.predictions?.length || 14;
  const toItem = (name) => {
    const p = predsByName[name];
    return {
      disease_name: name,
      display_name: formatDiseaseLabel(name),
      ai_score_pct: p ? Number((p.probability * 100).toFixed(1)) : 0,
      cutoff_pct: p ? Number((p.threshold * 100).toFixed(1)) : 0,
    };
  };

  let statusDescription;
  if (classificationStatus === "DISEASE_PREDICTED") {
    statusDescription = `The AI system identified ${positive.length} ${positive.length === 1 ? "abnormal pattern" : "abnormal patterns"}:`;
  } else if (classificationStatus === "BORDERLINE") {
    statusDescription =
      borderline.length === 1
        ? "No findings crossed the selected screening thresholds. However, 1 finding was identified close to its threshold and requires further review."
        : `No findings crossed the selected screening thresholds. However, ${borderline.length} findings were identified close to their thresholds and require further review.`;
  } else {
    statusDescription =
      "No abnormal patterns were identified above the selected screening thresholds.";
  }

  return {
    classification_status: classificationStatus,
    status_description: statusDescription,
    operating_profile: profileId,
    operating_profile_label: profileLabel,
    operating_profile_explanation: "",
    flagged_count: positive.length,
    evaluated_count: total,
    flagged_items: positive.map(toItem),
    near_threshold_items: borderline.map(toItem),
    glossary_items: [],
  };
}

function buildClientFallbackConclusion(classification, classificationStatus, qualityWarnings) {
  if (classification?.conclusion_text) {
    return classification.conclusion_text;
  }
  const positive = classification?.positive_findings || [];
  const borderline = classification?.borderline_findings || [];
  const qualityClause =
    qualityWarnings.length > 0
      ? ` Image quality note: ${qualityWarnings.join("; ")}.`
      : "";

  if (classificationStatus === "DISEASE_PREDICTED") {
    const nFlag = positive.length;
    const namesText = positive.map((d) => formatDiseaseLabel(d)).join(", ");
    if (nFlag === 1) {
      return `The AI system identified 1 abnormal pattern in the uploaded chest X-ray: ${namesText}. This finding requires further evaluation by a qualified radiologist. It is an AI-generated finding and does not establish a confirmed medical diagnosis.${qualityClause}`;
    }
    return `The AI system identified ${nFlag} abnormal patterns in the uploaded chest X-ray: ${namesText}. These findings require further evaluation by a qualified radiologist. They are AI-generated findings and do not establish a confirmed medical diagnosis.${qualityClause}`;
  }
  if (classificationStatus === "BORDERLINE") {
    const nNear = borderline.length;
    if (nNear === 1) {
      return `The AI system identified 1 finding close to the selected screening thresholds. This finding requires further review by a qualified radiologist.${qualityClause}`;
    }
    return `The AI system identified ${nNear} findings close to the selected screening thresholds. These findings require further review by a qualified radiologist.${qualityClause}`;
  }
  return `The AI system did not identify any abnormal patterns above the selected screening thresholds in the uploaded chest X-ray. This does not guarantee that the X-ray is normal. Professional medical review is recommended.${qualityClause}`;
}

export function StructuredFinalResultContent({ details }) {
  if (!details) return null;
  const isDiseasePredicted = details.classification_status === "DISEASE_PREDICTED";
  return (
    <div className="final-result-structured">
      <p className="fr-lead-text">{details.status_description}</p>
      {isDiseasePredicted && details.flagged_items?.length > 0 && (
        <ol className="fr-numbered-list">
          {details.flagged_items.map((item) => (
            <li key={item.disease_name} className="fr-numbered-item">
              {item.display_name}
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}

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

  const initialCamMode = hasOverlay ? "overlay" : hasHeatmap ? "heatmap" : "unavailable";
  const [camViewMode, setCamViewMode] = useState(initialCamMode);

  const activeCamMode =
    camViewMode === "overlay" && hasOverlay
      ? "overlay"
      : camViewMode === "heatmap" && hasHeatmap
        ? "heatmap"
        : hasOverlay
          ? "overlay"
          : hasHeatmap
            ? "heatmap"
            : "unavailable";

  const activeCamSrc =
    activeCamMode === "overlay"
      ? `data:${gradcam.image_mime_type || "image/png"};base64,${gradcam.overlay_png_base64}`
      : activeCamMode === "heatmap"
        ? `data:${gradcam.image_mime_type || "image/png"};base64,${gradcam.heatmap_png_base64}`
        : null;

  const positiveFindings = classification?.positive_findings || [];
  const borderlineFindings = classification?.borderline_findings || [];
  const positiveCount = positiveFindings.length;
  const borderlineCount = borderlineFindings.length;
  const classificationStatus =
    classification?.classification_status ||
    (positiveCount > 0
      ? "DISEASE_PREDICTED"
      : borderlineCount > 0
        ? "BORDERLINE"
        : "NO_THRESHOLD_CROSSED");

  const isPredicted = classificationStatus === "DISEASE_PREDICTED";
  const isBorderline = classificationStatus === "BORDERLINE";
  const topRanked = (classification?.top_ranked_findings || []).slice(0, 3);
  const qualityWarnings = image?.quality_warnings || [];
  const marginPoints = Math.round((classification?.near_threshold_margin ?? 0.1) * 100);

  const statusBadgeVariant = isPredicted ? "warning" : isBorderline ? "accent" : "neutral";
  const statusBadgeLabel = isPredicted
    ? `DISEASE_PREDICTED (${positiveCount} Above Threshold)`
    : isBorderline
      ? `BORDERLINE (${borderlineCount} Near Threshold)`
      : "NO_THRESHOLD_CROSSED";

  const finalResultDetails = buildStructuredDetailsFromClassification(
    classification,
    classificationStatus
  );
  const conclusionText = buildClientFallbackConclusion(
    classification,
    classificationStatus,
    qualityWarnings
  );
  const modelComparison = buildModelComparisonData(classification);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "20px" }}>
      {/* Top Action & Identification Bar */}
      <div className="results-header-bar">
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
            <h2
              style={{
                margin: 0,
                fontSize: "20px",
                fontWeight: 600,
                color: "var(--color-primary)",
              }}
            >
              {image?.filename || "Chest X-ray Analysis"}
            </h2>
            <StatusBadge variant={analysis.status === "completed" ? "success" : "neutral"}>
              {analysis.status}
            </StatusBadge>
          </div>
          <div
            className="mono"
            style={{
              marginTop: "4px",
              fontSize: "12.5px",
              color: "var(--color-text-secondary)",
            }}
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

      {/* 1. Uploaded X-ray Image */}
      <section className="panel" aria-labelledby="section-uploaded-xray">
        <div className="panel-header">
          <div>
            <h3 id="section-uploaded-xray" className="section-title">
              1. Uploaded X-ray Image
            </h3>
            <p className="section-subtitle">
              {image.format} · {image.width} × {image.height} px · {formatBytes(image.size_bytes)}
            </p>
          </div>
          {image?.original_mode && (
            <span className="mono" style={{ fontSize: "12px", color: "var(--color-text-secondary)" }}>
              {image.original_mode}
              {image.bit_depth ? ` · ${image.bit_depth}-bit` : ""}
            </span>
          )}
        </div>

        <div className="panel-body">
          {hasOriginal ? (
            <div className="preview-stage preview-stage--contained">
              <img
                src={originalPreviewUrl}
                alt={`Original uploaded radiograph ${image.filename || ""}`}
              />
            </div>
          ) : (
            <div className="callout callout-info">
              <Info size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
              <div>
                <strong>Original Image Payload Not Persisted:</strong>{" "}
                {isPersistedRecordView
                  ? "For patient data minimization, uploaded radiograph bytes are not stored in PostgreSQL and are available only during the live analysis session."
                  : "Original radiograph preview is not available in this view."}
              </div>
            </div>
          )}
        </div>
      </section>

      {/* 2. Image Quality Information and Warnings */}
      <section className="panel" aria-labelledby="section-image-quality">
        <div className="panel-header">
          <div>
            <h3 id="section-image-quality" className="section-title">
              2. Image Quality &amp; Preprocessing Safeguards
            </h3>
            <p className="section-subtitle">
              Input bit-depth handling, polarity verification, and automated quality inspection
            </p>
          </div>
          <StatusBadge variant={qualityWarnings.length > 0 ? "warning" : "success"}>
            {qualityWarnings.length > 0
              ? `${qualityWarnings.length} Quality Notice(s)`
              : "No Quality Warnings"}
          </StatusBadge>
        </div>

        <div className="panel-body" style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
          <div className="results-meta-grid">
            <div>
              <div className="meta-kv-label">Original Mode &amp; Depth</div>
              <div className="meta-kv-val mono">
                {image?.original_mode || image?.format || "—"}
                {image?.bit_depth ? ` (${image.bit_depth}-bit)` : ""}
              </div>
            </div>
            <div>
              <div className="meta-kv-label">Dimensions &amp; Resize</div>
              <div className="meta-kv-val mono">
                {image.width} × {image.height} px · {image?.resize_strategy || "direct_linear_224x224"}
              </div>
            </div>
            <div>
              <div className="meta-kv-label">Polarity Handling</div>
              <div className="meta-kv-val">{formatPolarityStatus(image?.polarity_status)}</div>
            </div>
          </div>

          {qualityWarnings.length > 0 ? (
            <div className="callout callout-warning" role="alert">
              <AlertTriangle size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
              <div>
                <strong>Image Quality &amp; Polarity Warnings:</strong>
                <ul style={{ margin: "4px 0 0 18px", padding: 0 }}>
                  {qualityWarnings.map((warning, idx) => (
                    <li key={idx}>{warning}</li>
                  ))}
                </ul>
              </div>
            </div>
          ) : (
            <div className="callout callout-info" role="status">
              <CheckCircle2 size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
              <div>
                No extreme contrast loss, tiny-dimension distortion, exposure clipping, or polarity inversion warnings were flagged during preprocessing.
              </div>
            </div>
          )}
        </div>
      </section>

      {/* 3. Prediction Probabilities and Classification Details */}
      <section className="panel" aria-labelledby="section-predictions">
        <div className="panel-header">
          <div>
            <h3 id="section-predictions" className="section-title">
              3. Ensemble Prediction Scores &amp; Classification Details
            </h3>
            <p className="section-subtitle">
              {classification.summary_message} (Raw uncalibrated sigmoid ensemble scores)
            </p>
          </div>
          <StatusBadge variant={statusBadgeVariant}>{statusBadgeLabel}</StatusBadge>
        </div>

        {topRanked.length > 0 && (
          <div className="top-ranked-strip" aria-label="Top-ranked screening probabilities">
            <div className="meta-kv-label" style={{ gridColumn: "1 / -1", marginBottom: "2px" }}>
              Highest-Ranked Categories &amp; Margin to Threshold
            </div>
            {topRanked.map((entry) => (
              <div key={entry.disease_name} className="top-ranked-item">
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: "8px",
                  }}
                >
                  <span style={{ fontWeight: 600, fontSize: "13px", color: "var(--color-primary)" }}>
                    {formatDiseaseLabel(entry.disease_name)}
                  </span>
                  <StatusBadge
                    variant={entry.predicted ? "warning" : entry.near_threshold ? "accent" : "neutral"}
                  >
                    {formatProbabilityPercent(entry.probability)}
                  </StatusBadge>
                </div>
                <div
                  className="mono"
                  style={{
                    fontSize: "11.5px",
                    color: "var(--color-text-secondary)",
                    marginTop: "4px",
                  }}
                >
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
                <th style={{ textAlign: "right" }}>Ensemble Score</th>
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
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: "8px",
                  }}
                >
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

      {/* 4. Individual Model Comparison */}
      <section className="panel" aria-labelledby="section-model-comparison">
        <div className="panel-header">
          <div>
            <h3 id="section-model-comparison" className="section-title">
              4. Individual Model Comparison vs. Final Ensemble
            </h3>
            <p className="section-subtitle">
              Raw uncalibrated sigmoid scores from DenseNet121, DenseNet169, and ConvNeXt-Tiny compared with the simple-average ensemble across all 14 findings
            </p>
          </div>
          <StatusBadge variant="accent">Final Result: Simple Average Ensemble</StatusBadge>
        </div>

        <div className="panel-body" style={{ display: "flex", flexDirection: "column", gap: "14px" }}>
          <div className="callout callout-info" role="note">
            <Info size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
            <div>
              <strong>Uncalibrated Raw Model Scores:</strong> Values below are raw sigmoid outputs
              (and their probability-space simple average) rather than clinically calibrated
              probabilities. Final threshold flags use the <strong>Ensemble (Final)</strong> column.
            </div>
          </div>

          {modelComparison.hasIndividualScores ? (
            <>
              <div className="table-scroll model-comparison-desktop-table">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Radiological Finding</th>
                      {modelComparison.models.map((m) => (
                        <th key={m.key} style={{ textAlign: "right" }}>
                          {m.label}
                        </th>
                      ))}
                      <th
                        style={{ textAlign: "right" }}
                        className="ensemble-col-header"
                      >
                        Ensemble (Final)
                      </th>
                      <th style={{ textAlign: "right" }}>Threshold</th>
                      <th>Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {modelComparison.rows.map((row) => (
                      <tr key={row.disease_name}>
                        <td style={{ fontWeight: row.predicted || row.near_threshold ? 600 : 500 }}>
                          {row.display_name}
                        </td>
                        {modelComparison.models.map((m) => (
                          <td
                            key={m.key}
                            style={{ textAlign: "right", color: "var(--color-text-secondary)" }}
                            className="mono"
                          >
                            {formatRawModelScore(row.scores[m.key])}
                          </td>
                        ))}
                        <td
                          style={{ textAlign: "right" }}
                          className="mono ensemble-col-cell"
                        >
                          {formatRawModelScore(row.ensemble_score)}
                        </td>
                        <td
                          style={{ textAlign: "right", color: "var(--color-text-secondary)" }}
                          className="mono"
                        >
                          {formatRawModelScore(row.threshold)}
                        </td>
                        <td>
                          <StatusBadge
                            variant={
                              row.predicted
                                ? "warning"
                                : row.near_threshold
                                  ? "accent"
                                  : "neutral"
                            }
                          >
                            {row.status_label}
                          </StatusBadge>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="model-comparison-mobile-list">
                {modelComparison.rows.map((row) => (
                  <div key={row.disease_name} className="finding-mobile-row">
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        gap: "8px",
                      }}
                    >
                      <span style={{ fontWeight: row.predicted || row.near_threshold ? 600 : 500 }}>
                        {row.display_name}
                      </span>
                      <StatusBadge
                        variant={
                          row.predicted
                            ? "warning"
                            : row.near_threshold
                              ? "accent"
                              : "neutral"
                        }
                      >
                        {row.status_label}
                      </StatusBadge>
                    </div>
                    <div className="model-comparison-mobile-grid mono">
                      {modelComparison.models.map((m) => (
                        <span key={m.key}>
                          {m.label}: {formatRawModelScore(row.scores[m.key])}
                        </span>
                      ))}
                      <span className="ensemble-mobile-highlight">
                        Ensemble (Final): {formatRawModelScore(row.ensemble_score)} (Thresh{" "}
                        {formatRawModelScore(row.threshold)})
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </>
          ) : (
            <div className="callout callout-info">
              <Info size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
              <div>
                <strong>Individual Model Scores Not Recorded:</strong> This historical analysis was
                saved before per-architecture score persistence was enabled. Only the final ensemble
                scores are available for this record; new analyses store all three individual model
                scores alongside the ensemble result.
              </div>
            </div>
          )}
        </div>
      </section>

      {/* 5. Operating Profile and Threshold Information */}
      <section className="panel" aria-labelledby="section-operating-profile">
        <div className="panel-header">
          <div>
            <h3 id="section-operating-profile" className="section-title">
              5. Operating Profile &amp; Threshold Information
            </h3>
            <p className="section-subtitle">
              Decision-threshold configuration applied to the unmodified raw ensemble scores
            </p>
          </div>
          <StatusBadge variant="neutral">
            {classification.operating_profile || "official_baseline"}
          </StatusBadge>
        </div>

        <div className="panel-body" style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
          <div className="results-meta-grid">
            <div>
              <div className="meta-kv-label">Active Operating Profile</div>
              <div className="meta-kv-val" style={{ fontWeight: 600, color: "var(--color-primary)" }}>
                {classification.operating_profile_label || "Official Baseline Profile"}
              </div>
            </div>
            <div>
              <div className="meta-kv-label">Near-Threshold Margin</div>
              <div className="meta-kv-val mono">
                Within -{marginPoints}.0 pp below threshold
              </div>
            </div>
            <div>
              <div className="meta-kv-label">Decision Rule Outcomes</div>
              <div className="meta-kv-val tabular">
                {positiveCount} Above · {borderlineCount} Near ·{" "}
                {Math.max(0, classification.predictions.length - positiveCount - borderlineCount)}{" "}
                Below
              </div>
            </div>
          </div>

          <p style={{ margin: 0, fontSize: "13px", color: "var(--color-text-secondary)", lineHeight: 1.5 }}>
            Raw model scores are uncalibrated neural network outputs, not calibrated clinical
            probabilities of disease. The threshold cutoff is the minimum score required for the
            ensemble to flag a finding for medical review.
            {classification.operating_profile === "validated_screening_v1"
              ? " Validated Screening Profile v1 lowers selected cutoffs to increase sensitivity and may flag additional false-positive patterns."
              : ""}
          </p>
        </div>
      </section>

      {/* 6. Grad-CAM Visualization (when available) */}
      <section className="panel" aria-labelledby="section-gradcam">
        <div className="panel-header">
          <div>
            <h3 id="section-gradcam" className="section-title">
              6. Grad-CAM Explainability Visualization
            </h3>
            <p className="section-subtitle">
              {gradcam?.generated
                ? `Target finding: ${formatDiseaseLabel(gradcam.disease_name)} (${gradcam.granularity === "ensemble" ? "Ensemble Average" : gradcam.model_name})`
                : "Class-logit spatial attention overlay status"}
            </p>
          </div>

          {(hasOverlay || hasHeatmap) && (
            <div className="viewer-tabs" role="tablist" aria-label="Grad-CAM view mode">
              <button
                type="button"
                role="tab"
                aria-selected={activeCamMode === "overlay"}
                className={`viewer-tab ${activeCamMode === "overlay" ? "active" : ""}`}
                disabled={!hasOverlay}
                onClick={() => setCamViewMode("overlay")}
              >
                Overlay
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeCamMode === "heatmap"}
                className={`viewer-tab ${activeCamMode === "heatmap" ? "active" : ""}`}
                disabled={!hasHeatmap}
                onClick={() => setCamViewMode("heatmap")}
              >
                Heatmap
              </button>
            </div>
          )}
        </div>

        <div className="panel-body" style={{ display: "flex", flexDirection: "column", gap: "14px" }}>
          {activeCamSrc ? (
            <>
              <div className="preview-stage preview-stage--contained">
                <img
                  src={activeCamSrc}
                  alt={
                    activeCamMode === "overlay"
                      ? `Grad-CAM overlay for ${gradcam.disease_name}`
                      : `Grad-CAM heatmap for ${gradcam.disease_name}`
                  }
                />
              </div>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  fontSize: "12.5px",
                  color: "var(--color-text-secondary)",
                  flexWrap: "wrap",
                  gap: "8px",
                }}
              >
                <span>
                  View:{" "}
                  <strong style={{ color: "var(--color-text-primary)" }}>
                    {activeCamMode === "overlay"
                      ? `Grad-CAM Overlay (${formatDiseaseLabel(gradcam.disease_name)})`
                      : `Grad-CAM Heatmap (${formatDiseaseLabel(gradcam.disease_name)})`}
                  </strong>
                </span>
                <span className="mono">
                  {gradcam.colormap || "COLORMAP_JET"} ·{" "}
                  {formatDurationMs(gradcam.processing_time_ms)}
                </span>
              </div>
              {gradcam.target_layers && Object.keys(gradcam.target_layers).length > 0 && (
                <div style={{ fontSize: "12.5px", color: "var(--color-text-secondary)" }}>
                  Target Layers:{" "}
                  <span className="mono">
                    {Object.entries(gradcam.target_layers)
                      .map(([arch, layer]) => `${arch}:${layer}`)
                      .join(" · ")}
                  </span>
                </div>
              )}
            </>
          ) : (
            <div className="callout callout-info">
              <Info size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
              <div>
                <strong>Grad-CAM Unavailable:</strong>{" "}
                {gradcam?.reason ||
                  (isPersistedRecordView
                    ? "Grad-CAM PNG overlays are not stored in PostgreSQL; rerun live analysis to view heatmaps."
                    : "Grad-CAM visualization was not generated for this analysis.")}
              </div>
            </div>
          )}
        </div>
      </section>

      {/* 6. Other Existing Analysis Details & Disclaimers */}
      <section className="panel" aria-labelledby="section-analysis-details">
        <div className="panel-header">
          <div>
            <h3 id="section-analysis-details" className="section-title">
              7. Technical Analysis Details
            </h3>
            <p className="section-subtitle">Model ensemble architecture, runtime execution, and safety boundaries</p>
          </div>
        </div>
        <div className="panel-body" style={{ display: "flex", flexDirection: "column", gap: "14px" }}>
          <div className="results-meta-grid">
            <div>
              <div className="meta-kv-label">Model Ensemble</div>
              <div className="meta-kv-val">{classification.model_name}</div>
            </div>
            <div>
              <div className="meta-kv-label">Architectures &amp; Averaging</div>
              <div className="meta-kv-val mono">
                {classification.architectures.join(", ")} · {classification.ensemble_type}
              </div>
            </div>
            <div>
              <div className="meta-kv-label">Execution &amp; Latency</div>
              <div className="meta-kv-val mono">
                {classification.device.toUpperCase()} ·{" "}
                {formatDurationMs(classification.inference_time_ms)}
              </div>
            </div>
          </div>

          <MedicalDisclaimer showGradcamNote={Boolean(gradcam?.generated || gradcam?.requested)} />
        </div>
      </section>

      {/* 7. FINAL RESULT */}
      <section
        className={`panel final-result-panel final-result-panel--${isPredicted ? "warning" : isBorderline ? "accent" : "neutral"}`}
        aria-labelledby="section-final-result"
      >
        <div className="panel-header">
          <div>
            <h3 id="section-final-result" className="section-title">
              8. Final Result
            </h3>
            <p className="section-subtitle">
              Direct summary of AI-identified thoracic patterns
            </p>
          </div>
          <StatusBadge variant={statusBadgeVariant}>{classificationStatus}</StatusBadge>
        </div>

        <div className="panel-body">
          <StructuredFinalResultContent details={finalResultDetails} />
        </div>
      </section>

      {/* 8. CONCLUSION (Immediately Below Final Result) */}
      <section className="panel conclusion-panel" aria-labelledby="section-conclusion">
        <div className="panel-header">
          <div>
            <h3 id="section-conclusion" className="section-title">
              9. Conclusion
            </h3>
            <p className="section-subtitle">
              Clear non-diagnostic summary of the automated screening result
            </p>
          </div>
          <StatusBadge variant="neutral">Non-Diagnostic AI Support</StatusBadge>
        </div>

        <div className="panel-body">
          <p
            style={{
              margin: 0,
              fontSize: "14px",
              lineHeight: 1.7,
              color: "var(--color-text-primary)",
            }}
          >
            {conclusionText}
          </p>
        </div>
      </section>
    </div>
  );
}
