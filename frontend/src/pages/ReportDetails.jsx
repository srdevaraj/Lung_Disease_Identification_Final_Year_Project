import { useCallback, useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ArrowLeft, Loader2 } from "lucide-react";
import ErrorBanner from "../components/common/ErrorBanner";
import ReportWorkspace from "../components/reports/ReportWorkspace";
import AnalysisResultsView from "../components/xray/AnalysisResultsView";
import { extractApiError } from "../services/api";
import { fetchXrayAnalysisById } from "../services/xrayService";

export default function ReportDetails() {
  const { analysisId } = useParams();

  const [analysis, setAnalysis] = useState(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState("");

  const loadRecord = useCallback(
    async (signal) => {
      if (!analysisId) return;
      setIsLoading(true);
      setError("");
      try {
        const data = await fetchXrayAnalysisById(analysisId, { signal });
        setAnalysis(data);
      } catch (err) {
        const msg = extractApiError(err, "Unable to retrieve the requested analysis record.");
        if (msg) setError(msg);
      } finally {
        if (!signal?.aborted) {
          setIsLoading(false);
        }
      }
    },
    [analysisId]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadRecord(controller.signal);
    return () => controller.abort();
  }, [loadRecord]);

  if (isLoading) {
    return (
      <section className="panel">
        <div
          className="panel-body"
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            gap: "10px",
            padding: "48px 24px",
            color: "var(--color-text-secondary)",
          }}
        >
          <Loader2 size={18} className="spin" />
          <span>Loading ChestXray GenAI analysis and report record...</span>
        </div>
      </section>
    );
  }

  if (error || !analysis) {
    return (
      <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
        <ErrorBanner
          message={error || "Analysis record could not be found."}
          onRetry={() => loadRecord()}
        />
        <div>
          <Link to="/history" className="btn btn-secondary btn-sm">
            <ArrowLeft size={14} />
            Back to Analysis History
          </Link>
        </div>
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "24px" }}>
      <AnalysisResultsView analysis={analysis} isPersistedRecordView />
      <ReportWorkspace analysisId={analysis.analysis_id} autoLoadExisting />
    </div>
  );
}
