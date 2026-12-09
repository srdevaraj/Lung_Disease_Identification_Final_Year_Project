import { useEffect, useRef, useState } from "react";
import ReportWorkspace from "../components/reports/ReportWorkspace";
import AnalysisResultsView from "../components/xray/AnalysisResultsView";
import ImageUploadPanel from "../components/xray/ImageUploadPanel";
import { extractApiError } from "../services/api";
import { analyzeXray } from "../services/xrayService";
import { validateXrayFile } from "../utils/validation";

export default function XrayAnalysis() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [imageDimensions, setImageDimensions] = useState(null);
  const [fileError, setFileError] = useState("");
  const [submitError, setSubmitError] = useState("");
  const [isAnalyzing, setIsAnalyzing] = useState(false);

  const [includeGradcam, setIncludeGradcam] = useState(true);
  const [gradcamArchitecture, setGradcamArchitecture] = useState("ensemble");
  const [gradcamDisease, setGradcamDisease] = useState("");
  const [operatingProfile, setOperatingProfile] = useState("official_baseline");

  const [analysisResult, setAnalysisResult] = useState(null);

  const activeRequestRef = useRef(null);
  const previewUrlRef = useRef(null);

  useEffect(() => {
    previewUrlRef.current = previewUrl;
  }, [previewUrl]);

  useEffect(() => {
    return () => {
      if (activeRequestRef.current) {
        activeRequestRef.current.abort();
      }
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current);
      }
    };
  }, []);

  function revokeCurrentPreview() {
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = null;
    }
    setPreviewUrl(null);
    setImageDimensions(null);
  }

  function handleSelectFile(file) {
    setSubmitError("");
    const validationError = validateXrayFile(file);
    if (validationError) {
      revokeCurrentPreview();
      setSelectedFile(null);
      setFileError(validationError);
      return;
    }

    revokeCurrentPreview();
    const nextUrl = URL.createObjectURL(file);
    setFileError("");
    setSelectedFile(file);
    setPreviewUrl(nextUrl);

    const probe = new Image();
    probe.onload = () => {
      if (previewUrlRef.current === nextUrl) {
        setImageDimensions({ width: probe.naturalWidth, height: probe.naturalHeight });
      }
    };
    probe.onerror = () => {
      if (previewUrlRef.current === nextUrl) {
        revokeCurrentPreview();
        setSelectedFile(null);
        setFileError("Unable to decode image preview. The file may be corrupted.");
      }
    };
    probe.src = nextUrl;
  }

  function handleClearFile() {
    revokeCurrentPreview();
    setSelectedFile(null);
    setFileError("");
    setSubmitError("");
  }

  function handleResetAnalysis() {
    setAnalysisResult(null);
    handleClearFile();
  }

  async function handleAnalyze() {
    if (!selectedFile || isAnalyzing) return;
    const validationError = validateXrayFile(selectedFile);
    if (validationError) {
      setFileError(validationError);
      return;
    }

    setSubmitError("");
    setIsAnalyzing(true);
    const controller = new AbortController();
    activeRequestRef.current = controller;

    try {
      const response = await analyzeXray({
        file: selectedFile,
        includeGradcam,
        gradcamArchitecture,
        gradcamDisease,
        operatingProfile,
        signal: controller.signal,
      });
      setAnalysisResult(response);
    } catch (error) {
      const msg = extractApiError(
        error,
        "Analysis failed due to a server or network error. Please retry."
      );
      if (msg) setSubmitError(msg);
    } finally {
      if (activeRequestRef.current === controller) {
        activeRequestRef.current = null;
      }
      if (!controller.signal.aborted) {
        setIsAnalyzing(false);
      }
    }
  }

  if (analysisResult) {
    return (
      <div style={{ display: "flex", flexDirection: "column", gap: "24px" }}>
        <AnalysisResultsView
          analysis={analysisResult}
          originalPreviewUrl={previewUrl}
          isPersistedRecordView={false}
          onResetAnalysis={handleResetAnalysis}
        />
        {analysisResult.analysis_id && (
          <ReportWorkspace
            analysisId={analysisResult.analysis_id}
            autoLoadExisting={false}
            qualityWarnings={analysisResult.image?.quality_warnings || []}
          />
        )}
      </div>
    );
  }

  return (
    <ImageUploadPanel
      selectedFile={selectedFile}
      previewUrl={previewUrl}
      imageDimensions={imageDimensions}
      fileError={fileError}
      submitError={submitError}
      isAnalyzing={isAnalyzing}
      includeGradcam={includeGradcam}
      gradcamArchitecture={gradcamArchitecture}
      gradcamDisease={gradcamDisease}
      operatingProfile={operatingProfile}
      onSelectFile={handleSelectFile}
      onClearFile={handleClearFile}
      onChangeIncludeGradcam={setIncludeGradcam}
      onChangeArchitecture={setGradcamArchitecture}
      onChangeDisease={setGradcamDisease}
      onChangeOperatingProfile={setOperatingProfile}
      onAnalyze={handleAnalyze}
    />
  );
}
