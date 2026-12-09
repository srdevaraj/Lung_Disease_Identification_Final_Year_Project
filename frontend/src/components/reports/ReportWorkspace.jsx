import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FilePlus2,
  History,
  Info,
  Loader2,
  ShieldAlert,
} from "lucide-react";
import ErrorBanner from "../common/ErrorBanner";
import StatusBadge from "../common/StatusBadge";
import { StructuredFinalResultContent } from "../xray/AnalysisResultsView";
import {
  downloadReportPdf,
  extractReportError,
  fetchLatestReportForAnalysis,
  fetchReportById,
  fetchReportHistoryForAnalysis,
  generateReport,
} from "../../services/reportService";
import {
  formatDateTime,
  formatDiseaseLabel,
  formatDurationMs,
  formatProbabilityPercent,
  shortenId,
} from "../../utils/formatters";
import "./ReportWorkspace.css";

function getGenerationModeLabel(mode) {
  return mode === "llm_assisted"
    ? "Local LLM Assisted (Qwen2.5-1.5B CPU)"
    : "Deterministic Template Fallback";
}

export default function ReportWorkspace({
  analysisId,
  autoLoadExisting = true,
  qualityWarnings = [],
}) {
  const [report, setReport] = useState(null);
  const [historyItems, setHistoryItems] = useState([]);
  const [isLoadingExisting, setIsLoadingExisting] = useState(Boolean(autoLoadExisting));
  const [isGenerating, setIsGenerating] = useState(false);
  const [loadingReportId, setLoadingReportId] = useState(null);
  const [isDownloadingPdf, setIsDownloadingPdf] = useState(false);
  const [downloadFeedback, setDownloadFeedback] = useState("");
  const [error, setError] = useState("");
  const [errorAction, setErrorAction] = useState("generate");
  const [exportError, setExportError] = useState("");

  const activeGenerateRef = useRef(null);
  const activeFetchRef = useRef(null);
  const isMountedRef = useRef(true);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      if (activeGenerateRef.current) {
        activeGenerateRef.current.abort();
        activeGenerateRef.current = null;
      }
      if (activeFetchRef.current) {
        activeFetchRef.current.abort();
        activeFetchRef.current = null;
      }
    };
  }, []);

  const refreshReportData = useCallback(
    async (signal) => {
      if (!analysisId) return;
      setIsLoadingExisting(true);
      setError("");

      try {
        // Query history first (200 OK even with 0 reports) to avoid avoidable 404 requests.
        const historyPayload = await fetchReportHistoryForAnalysis(analysisId, {
          signal,
        });
        if (!isMountedRef.current || signal?.aborted) return;

        const items = historyPayload?.reports || [];
        setHistoryItems(items);

        if (items.length > 0) {
          const latest = await fetchLatestReportForAnalysis(analysisId, { signal });
          if (!isMountedRef.current || signal?.aborted) return;
          setReport(latest);
        } else {
          setReport(null);
        }
      } catch (err) {
        if (signal?.aborted || !isMountedRef.current) return;
        const msg = extractReportError(
          err,
          "Unable to load radiology draft report records."
        );
        if (msg) {
          setErrorAction("fetch");
          setError(msg);
        }
      } finally {
        if (isMountedRef.current && !signal?.aborted) {
          setIsLoadingExisting(false);
        }
      }
    },
    [analysisId]
  );

  useEffect(() => {
    if (activeGenerateRef.current) {
      activeGenerateRef.current.abort();
      activeGenerateRef.current = null;
    }
    setIsGenerating(false);
    setError("");
    setExportError("");
    setDownloadFeedback("");

    if (!analysisId || !autoLoadExisting) {
      setReport(null);
      setHistoryItems([]);
      setIsLoadingExisting(false);
      return;
    }

    const controller = new AbortController();
    activeFetchRef.current = controller;
    refreshReportData(controller.signal);

    return () => {
      controller.abort();
      if (activeFetchRef.current === controller) {
        activeFetchRef.current = null;
      }
    };
  }, [analysisId, autoLoadExisting, refreshReportData]);

  async function handleGenerateReport(forceRegenerate = true) {
    if (!analysisId || isGenerating) return;

    setError("");
    setExportError("");
    setDownloadFeedback("");
    setIsGenerating(true);

    const controller = new AbortController();
    activeGenerateRef.current = controller;

    try {
      const created = await generateReport(analysisId, {
        forceRegenerate,
        qualityWarnings,
        signal: controller.signal,
      });
      if (!isMountedRef.current || controller.signal.aborted) return;

      setReport(created);

      // Update history list silently after confirmed persistence
      try {
        const historyPayload = await fetchReportHistoryForAnalysis(analysisId, {
          signal: controller.signal,
        });
        if (isMountedRef.current && !controller.signal.aborted) {
          setHistoryItems(historyPayload?.reports || []);
        }
      } catch {
        // Keep the generated report visible even if secondary history refresh fails.
      }
    } catch (err) {
      if (!isMountedRef.current || controller.signal.aborted) return;
      const msg = extractReportError(
        err,
        "AI radiology draft generation failed. Please retry."
      );
      if (msg) {
        setErrorAction("generate");
        setError(msg);
      }
    } finally {
      if (activeGenerateRef.current === controller) {
        activeGenerateRef.current = null;
      }
      if (isMountedRef.current && !controller.signal.aborted) {
        setIsGenerating(false);
      }
    }
  }

  async function handleSelectHistoryReport(reportId) {
    if (!reportId || isGenerating || loadingReportId === reportId || report?.report_id === reportId) {
      return;
    }

    setError("");
    setExportError("");
    setDownloadFeedback("");
    setLoadingReportId(reportId);

    const controller = new AbortController();
    activeFetchRef.current = controller;

    try {
      const selected = await fetchReportById(reportId, { signal: controller.signal });
      if (!isMountedRef.current || controller.signal.aborted) return;
      setReport(selected);
    } catch (err) {
      if (!isMountedRef.current || controller.signal.aborted) return;
      const msg = extractReportError(err, "Unable to load selected report revision.");
      if (msg) {
        setErrorAction("fetch");
        setError(msg);
      }
    } finally {
      if (activeFetchRef.current === controller) {
        activeFetchRef.current = null;
      }
      if (isMountedRef.current && !controller.signal.aborted) {
        setLoadingReportId(null);
      }
    }
  }

  async function handleDownloadPdf() {
    if (!report?.report_id || isDownloadingPdf) return;
    setExportError("");
    setDownloadFeedback("");
    setIsDownloadingPdf(true);

    try {
      const result = await downloadReportPdf(report.report_id);
      if (isMountedRef.current) {
        setDownloadFeedback(`Downloaded ${result.filename}`);
      }
    } catch (err) {
      if (!isMountedRef.current) return;
      const msg =
        err?.isParsedReportError && err?.message
          ? err.message
          : extractReportError(err, "Failed to export PDF report.");
      if (msg) setExportError(msg);
    } finally {
      if (isMountedRef.current) {
        setIsDownloadingPdf(false);
      }
    }
  }

  if (!analysisId) {
    return null;
  }

  const isFallbackMode =
    report?.generation_mode === "deterministic_fallback" ||
    report?.report_status === "fallback";

  return (
    <section
      id="ai-radiology-report"
      className="panel report-workspace"
      aria-labelledby="ai-report-heading"
    >
      <div className="panel-header">
        <div>
          <h3 id="ai-report-heading" className="section-title">
            AI-Assisted Preliminary Radiology Draft Report
          </h3>
          <p className="section-subtitle">
            Grounded draft synthesized strictly from persisted classification probabilities and Grad-CAM metadata.
          </p>
        </div>

        <div className="report-header-actions">
          {report ? (
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={handleDownloadPdf}
              disabled={isDownloadingPdf || isGenerating}
              aria-busy={isDownloadingPdf}
            >
              {isDownloadingPdf ? (
                <Loader2 size={14} className="spin" />
              ) : (
                <Download size={14} />
              )}
              {isDownloadingPdf ? "Downloading PDF..." : "Download PDF"}
            </button>
          ) : (
            <button
              type="button"
              className="btn btn-accent btn-sm"
              onClick={() => handleGenerateReport(true)}
              disabled={isGenerating || isLoadingExisting}
              aria-busy={isGenerating}
            >
              {isGenerating ? (
                <Loader2 size={14} className="spin" />
              ) : (
                <FilePlus2 size={14} />
              )}
              {isGenerating ? "Generating Report..." : "Generate AI-Assisted Report"}
            </button>
          )}
        </div>
      </div>

      <div className="panel-body" style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
        {error && (
          <ErrorBanner
            message={error}
            onRetry={() =>
              errorAction === "fetch"
                ? refreshReportData()
                : handleGenerateReport(true)
            }
          />
        )}

        {exportError && <ErrorBanner message={exportError} />}

        {downloadFeedback && (
          <div className="callout callout-success" role="status">
            <CheckCircle2 size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
            <div>{downloadFeedback}</div>
          </div>
        )}

        {isGenerating && (
          <div className="callout callout-info" role="status" aria-live="polite">
            <Loader2 size={17} className="spin" style={{ flexShrink: 0, marginTop: "2px" }} />
            <div>
              <strong>Generating preliminary radiology draft on local CPU...</strong>{" "}
              Qwen2.5-1.5B-Instruct inference and structural grounding validation typically complete in 10–30 seconds. You may continue reviewing the image viewer and probability table above.
            </div>
          </div>
        )}

        {isLoadingExisting && !report && !isGenerating && (
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: "10px",
              padding: "16px 0",
              color: "var(--color-text-secondary)",
            }}
          >
            <Loader2 size={16} className="spin" />
            <span>Checking saved radiology report drafts...</span>
          </div>
        )}

        {!isLoadingExisting && !report && !isGenerating && (
          <div className="callout callout-info">
            <Info size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
            <div>
              <strong>No Draft Report Generated Yet:</strong> Click{" "}
              <strong>Generate AI-Assisted Report</strong> to synthesize a structured,
              non-diagnostic preliminary draft grounded strictly in analysis{" "}
              <span className="mono">{shortenId(analysisId)}</span>.
            </div>
          </div>
        )}

        {report && (
          <>
            {/* Status & Provenance Strip */}
            <div className="report-meta-strip" aria-label="Report metadata">
              <div className="report-meta-cell">
                <div className="meta-kv-label">Generation Mode</div>
                <div className="report-meta-value">
                  <StatusBadge variant={isFallbackMode ? "warning" : "accent"}>
                    {getGenerationModeLabel(report.generation_mode)}
                  </StatusBadge>
                </div>
              </div>

              <div className="report-meta-cell">
                <div className="meta-kv-label">Validation Status</div>
                <div className="report-meta-value">
                  <StatusBadge variant={report.validation_passed ? "success" : "warning"}>
                    {report.validation_passed ? "Grounding Validated" : "Template Fallback Used"}
                  </StatusBadge>
                </div>
              </div>

              <div className="report-meta-cell">
                <div className="meta-kv-label">Created Timestamp</div>
                <div className="report-meta-value mono">
                  {formatDateTime(report.created_at)}
                </div>
              </div>

              <div className="report-meta-cell">
                <div className="meta-kv-label">Report ID &amp; Runtime</div>
                <div className="report-meta-value mono">
                  {shortenId(report.report_id)} · {formatDurationMs(report.generation_time_ms)}
                </div>
              </div>
            </div>

            {isFallbackMode && (
              <div className="callout callout-warning" role="status">
                <AlertTriangle size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
                <div>
                  <strong>Deterministic Template Fallback Active:</strong> The local LLM narrative did not pass structural clinical grounding validation or was unavailable, so this draft was safely constructed using deterministic template rules directly from underlying classification outputs.
                  {Array.isArray(report.validation_notes) && report.validation_notes.length > 0 && (
                    <ul className="report-validation-notes">
                      {report.validation_notes.map((note, idx) => (
                        <li key={idx}>{note}</li>
                      ))}
                    </ul>
                  )}
                </div>
              </div>
            )}

            {/* Six Structured Report Sections */}
            <div className="report-sections-grid">
              {/* 1. Examination Summary */}
              <article className="report-section-card report-section-card--full">
                <h4 className="report-section-heading">1. Examination Summary</h4>
                <p className="report-prose">{report.clinical_context_summary}</p>
                {report.gradcam_summary && (
                  <div className="report-subnote">
                    <strong>Grad-CAM Context:</strong> {report.gradcam_summary}
                  </div>
                )}
                <div className="report-subnote mono">
                  Generator: {report.model_name}
                  {typeof report.prompt_tokens === "number" &&
                    typeof report.completion_tokens === "number" &&
                    ` · Tokens: ${report.prompt_tokens} prompt / ${report.completion_tokens} completion`}
                </div>
              </article>

              {/* 2. Findings */}
              <article className="report-section-card">
                <h4 className="report-section-heading">2. Findings</h4>
                <p className="report-prose">{report.findings_section}</p>
              </article>

              {/* 3. Impression */}
              <article className="report-section-card">
                <h4 className="report-section-heading">3. Impression</h4>
                <p className="report-prose">{report.impression_section}</p>
              </article>

              {/* Final Result & Conclusion (Unified with Analysis Results) */}
              {(report.final_result_details || report.final_result_summary) && (
                <article className="report-section-card report-section-card--full">
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
                    <h4 className="report-section-heading">Final Result</h4>
                    <StatusBadge
                      variant={
                        report.classification_status === "DISEASE_PREDICTED"
                          ? "warning"
                          : report.classification_status === "BORDERLINE"
                            ? "accent"
                            : "neutral"
                      }
                    >
                      {report.classification_status || "NO_THRESHOLD_CROSSED"}
                    </StatusBadge>
                  </div>
                  {report.final_result_details ? (
                    <StructuredFinalResultContent
                      details={report.final_result_details}
                      statusBadgeVariant={
                        report.classification_status === "DISEASE_PREDICTED"
                          ? "warning"
                          : report.classification_status === "BORDERLINE"
                            ? "accent"
                            : "neutral"
                      }
                    />
                  ) : (
                    <p className="report-prose">{report.final_result_summary}</p>
                  )}
                </article>
              )}

              {report.conclusion_section && (
                <article className="report-section-card report-section-card--full">
                  <h4 className="fr-subheading" style={{ marginBottom: "4px" }}>
                    <strong>Conclusion:</strong>
                  </h4>
                  <p className="report-prose">{report.conclusion_section}</p>
                </article>
              )}

              {/* 4. Model Prediction Summary */}
              <article className="report-section-card report-section-card--full">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
                  <h4 className="report-section-heading">4. Model Prediction Summary</h4>
                  <StatusBadge variant={report.positive_findings?.length ? "warning" : "neutral"}>
                    {report.positive_findings?.length
                      ? `${report.positive_findings.length} Threshold-Crossed`
                      : "0 Threshold-Crossed"}
                  </StatusBadge>
                </div>

                {report.positive_findings?.length > 0 && (
                  <div className="report-findings-chips">
                    {report.positive_findings.map((disease) => (
                      <StatusBadge key={disease} variant="warning">
                        {formatDiseaseLabel(disease)}
                      </StatusBadge>
                    ))}
                  </div>
                )}

                <div className="table-scroll report-snapshot-desktop">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Thoracic Category</th>
                        <th style={{ textAlign: "right" }}>Probability</th>
                        <th style={{ textAlign: "right" }}>Threshold</th>
                        <th>Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(report.predictions_snapshot || []).map((item) => (
                        <tr key={item.disease_name}>
                          <td style={{ fontWeight: item.predicted ? 600 : 500 }}>
                            {formatDiseaseLabel(item.disease_name)}
                          </td>
                          <td style={{ textAlign: "right" }} className="mono">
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
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="report-snapshot-mobile">
                  {(report.predictions_snapshot || []).map((item) => (
                    <div key={item.disease_name} className="report-snapshot-mobile-card">
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px" }}>
                        <span style={{ fontWeight: item.predicted ? 600 : 500 }}>
                          {formatDiseaseLabel(item.disease_name)}
                        </span>
                        <StatusBadge variant={item.predicted ? "warning" : "neutral"}>
                          {item.predicted ? "Above Threshold" : "Below Threshold"}
                        </StatusBadge>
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
                        <span>Prob: {formatProbabilityPercent(item.probability)}</span>
                        <span>Threshold: {formatProbabilityPercent(item.threshold)}</span>
                      </div>
                    </div>
                  ))}
                </div>
              </article>

              {/* 5. Limitations */}
              <article className="report-section-card report-section-card--full">
                <h4 className="report-section-heading">5. Limitations</h4>
                <p className="report-prose">{report.limitations_section}</p>
              </article>

              {/* 6. Medical Disclaimer */}
              <article className="report-section-card report-section-card--full" style={{ padding: 0, border: "none", background: "transparent" }}>
                <h4 className="report-section-heading" style={{ marginBottom: "6px" }}>
                  6. Medical Disclaimer
                </h4>
                <div className="callout callout-warning" role="note" aria-label="Report medical disclaimer">
                  <ShieldAlert size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
                  <div>{report.disclaimer}</div>
                </div>
              </article>
            </div>
          </>
        )}

        {/* Previous Report Draft History */}
        {historyItems.length > 0 && (
          <div style={{ display: "flex", flexDirection: "column", gap: "10px", paddingTop: "8px", borderTop: "1px solid var(--color-border)" }}>
            <div style={{ display: "flex", alignItems: "center", gap: "8px", color: "var(--color-primary)", fontWeight: 600, fontSize: "13px" }}>
              <History size={15} />
              <span>Report Draft History ({historyItems.length})</span>
            </div>

            <div className="report-history-list">
              {historyItems.map((item) => {
                const isSelected = report?.report_id === item.report_id;
                const isItemFallback =
                  item.generation_mode === "deterministic_fallback" ||
                  item.report_status === "fallback";
                return (
                  <button
                    key={item.report_id}
                    type="button"
                    className={`report-history-item ${isSelected ? "active" : ""}`}
                    onClick={() => handleSelectHistoryReport(item.report_id)}
                    disabled={loadingReportId === item.report_id || isGenerating}
                  >
                    <div style={{ display: "flex", flexDirection: "column", gap: "3px" }}>
                      <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
                        <span className="mono" style={{ fontSize: "12.5px", fontWeight: 600, color: "var(--color-primary)" }}>
                          {shortenId(item.report_id)}
                        </span>
                        <span style={{ fontSize: "12.5px", color: "var(--color-text-secondary)" }}>
                          {formatDateTime(item.created_at)}
                        </span>
                      </div>
                      <div style={{ fontSize: "12px", color: "var(--color-text-secondary)" }}>
                        {item.model_name} · {formatDurationMs(item.generation_time_ms)}
                      </div>
                    </div>

                    <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
                      {loadingReportId === item.report_id && (
                        <Loader2 size={14} className="spin" />
                      )}
                      <StatusBadge variant={isItemFallback ? "warning" : "accent"}>
                        {isItemFallback ? "Template Fallback" : "LLM Assisted"}
                      </StatusBadge>
                      <StatusBadge variant={item.validation_passed ? "success" : "warning"}>
                        {item.validation_passed ? "Validated" : "Fallback"}
                      </StatusBadge>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
