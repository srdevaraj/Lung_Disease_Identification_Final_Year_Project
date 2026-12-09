import { useRef, useState } from "react";
import { ImagePlus, Loader2, RefreshCw, ScanLine, Trash2, UploadCloud } from "lucide-react";
import ErrorBanner from "../common/ErrorBanner";
import MedicalDisclaimer from "../common/MedicalDisclaimer";
import {
  CURA_DISEASES,
  GRADCAM_ARCHITECTURES,
  OPERATING_PROFILES,
  formatBytes,
  formatDiseaseLabel,
} from "../../utils/formatters";
import { MAX_UPLOAD_SIZE_MB, validateXrayFile } from "../../utils/validation";
import "./XrayWorkspace.css";

export default function ImageUploadPanel({
  selectedFile,
  previewUrl,
  imageDimensions,
  fileError,
  submitError,
  isAnalyzing,
  includeGradcam,
  gradcamArchitecture,
  gradcamDisease,
  operatingProfile = "official_baseline",
  onSelectFile,
  onClearFile,
  onChangeIncludeGradcam,
  onChangeArchitecture,
  onChangeDisease,
  onChangeOperatingProfile,
  onAnalyze,
}) {
  const inputRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);

  function handleFiles(files) {
    if (!files || files.length === 0) return;
    onSelectFile(files[0]);
  }

  function handleDrop(event) {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
    if (isAnalyzing) return;
    handleFiles(event.dataTransfer.files);
  }

  function handleDragOver(event) {
    event.preventDefault();
    event.stopPropagation();
    if (!isAnalyzing) setIsDragging(true);
  }

  function handleDragLeave(event) {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
  }

  const detectedExt = selectedFile?.name?.split(".").pop()?.toUpperCase() || "IMAGE";
  const clientError = fileError || (selectedFile ? validateXrayFile(selectedFile) : null);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "20px" }}>
      <ErrorBanner message={submitError} onRetry={selectedFile && !clientError ? onAnalyze : undefined} />

      <div className="upload-grid">
        {/* Left column: Upload & Preview */}
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="section-title">Radiograph Input</h2>
              <p className="section-subtitle">
                PNG, JPG, or JPEG chest X-ray image (up to {MAX_UPLOAD_SIZE_MB} MB)
              </p>
            </div>
            {selectedFile && !isAnalyzing && (
              <div style={{ display: "flex", gap: "8px" }}>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => inputRef.current?.click()}
                >
                  <RefreshCw size={14} />
                  Replace
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={onClearFile}
                  style={{ color: "var(--color-error)" }}
                >
                  <Trash2 size={14} />
                  Remove
                </button>
              </div>
            )}
          </div>

          <div className="panel-body">
            <input
              ref={inputRef}
              type="file"
              accept=".png,.jpg,.jpeg,image/png,image/jpeg"
              className="sr-only"
              aria-label="Choose chest X-ray image file"
              disabled={isAnalyzing}
              onChange={(e) => {
                handleFiles(e.target.files);
                e.target.value = "";
              }}
            />

            {!selectedFile || !previewUrl ? (
              <div
                role="button"
                tabIndex={0}
                className={`dropzone ${isDragging ? "dragging" : ""}`}
                onClick={() => !isAnalyzing && inputRef.current?.click()}
                onKeyDown={(e) => {
                  if ((e.key === "Enter" || e.key === " ") && !isAnalyzing) {
                    e.preventDefault();
                    inputRef.current?.click();
                  }
                }}
                onDrop={handleDrop}
                onDragOver={handleDragOver}
                onDragLeave={handleDragLeave}
                aria-label="Upload chest X-ray image by clicking or dragging a file"
              >
                <div className="dropzone-icon" aria-hidden="true">
                  <UploadCloud size={22} />
                </div>
                <div>
                  <div style={{ fontSize: "14.5px", fontWeight: 600, color: "var(--color-primary)" }}>
                    Drop chest X-ray image here, or browse files
                  </div>
                  <p style={{ margin: "4px 0 0", fontSize: "13px", color: "var(--color-text-secondary)" }}>
                    Supports PNG, JPG, and JPEG up to {MAX_UPLOAD_SIZE_MB} MB. Uploads are validated
                    and never auto-submitted before confirmation.
                  </p>
                </div>
                <span className="btn btn-secondary btn-sm" style={{ marginTop: "4px" }}>
                  <ImagePlus size={14} />
                  Select Image File
                </span>
              </div>
            ) : (
              <div>
                <div className="preview-stage">
                  <img src={previewUrl} alt={`Preview of ${selectedFile.name}`} />
                </div>

                <div className="file-meta-grid">
                  <div>
                    <div className="meta-kv-label">Filename</div>
                    <div className="meta-kv-val">{selectedFile.name}</div>
                  </div>
                  <div>
                    <div className="meta-kv-label">Dimensions</div>
                    <div className="meta-kv-val tabular">
                      {imageDimensions
                        ? `${imageDimensions.width} × ${imageDimensions.height} px`
                        : "Reading dimensions..."}
                    </div>
                  </div>
                  <div>
                    <div className="meta-kv-label">File Size</div>
                    <div className="meta-kv-val tabular">{formatBytes(selectedFile.size)}</div>
                  </div>
                  <div>
                    <div className="meta-kv-label">Format</div>
                    <div className="meta-kv-val">{detectedExt}</div>
                  </div>
                </div>
              </div>
            )}

            {clientError && (
              <div className="callout callout-error" style={{ marginTop: "16px" }} role="alert">
                {clientError}
              </div>
            )}
          </div>
        </section>

        {/* Right column: Analysis & Grad-CAM Configuration */}
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="section-title">AI Pipeline Configuration</h2>
              <p className="section-subtitle">
                Underlying Cura 14-class ensemble and Grad-CAM explainability options
              </p>
            </div>
          </div>

          <div className="panel-body" style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
            <div
              style={{
                padding: "12px 14px",
                borderRadius: "6px",
                backgroundColor: "var(--color-surface-subtle)",
                border: "1px solid var(--color-border)",
                fontSize: "13px",
              }}
            >
              <div style={{ fontWeight: 600, color: "var(--color-primary)" }}>
                Active Classification Pipeline
              </div>
              <div style={{ color: "var(--color-text-secondary)", marginTop: "3px" }}>
                Cura Ensemble (DenseNet121, DenseNet169, ConvNeXt-Tiny) · 14 thoracic labels · CPU
                execution
              </div>
            </div>

            {typeof onChangeOperatingProfile === "function" && (
              <div className="form-field">
                <label className="form-label" htmlFor="operating-profile">
                  Threshold Operating Profile
                </label>
                <select
                  id="operating-profile"
                  className="form-select"
                  value={operatingProfile}
                  disabled={isAnalyzing}
                  onChange={(e) => onChangeOperatingProfile(e.target.value)}
                >
                  {OPERATING_PROFILES.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
                <p className="form-hint">
                  {(
                    OPERATING_PROFILES.find((p) => p.value === operatingProfile) ||
                    OPERATING_PROFILES[0]
                  ).description}
                </p>
              </div>
            )}

            <div className="form-field">
              <label
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: "10px",
                  cursor: isAnalyzing ? "not-allowed" : "pointer",
                  fontWeight: 500,
                }}
              >
                <input
                  type="checkbox"
                  checked={includeGradcam}
                  disabled={isAnalyzing}
                  onChange={(e) => onChangeIncludeGradcam(e.target.checked)}
                  style={{ width: "16px", height: "16px", accentColor: "var(--color-accent)" }}
                />
                <span>Generate Grad-CAM attention visualization</span>
              </label>
              <p className="form-hint">
                Produces heatmap and overlay PNGs illustrating approximate model attention regions.
              </p>
            </div>

            {includeGradcam && (
              <>
                <div className="form-field">
                  <label className="form-label" htmlFor="gradcam-arch">
                    Grad-CAM Architecture
                  </label>
                  <select
                    id="gradcam-arch"
                    className="form-select"
                    value={gradcamArchitecture}
                    disabled={isAnalyzing}
                    onChange={(e) => onChangeArchitecture(e.target.value)}
                  >
                    {GRADCAM_ARCHITECTURES.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="form-field">
                  <label className="form-label" htmlFor="gradcam-disease">
                    Target Finding (Optional)
                  </label>
                  <select
                    id="gradcam-disease"
                    className="form-select"
                    value={gradcamDisease}
                    disabled={isAnalyzing}
                    onChange={(e) => onChangeDisease(e.target.value)}
                  >
                    <option value="">Auto (highest threshold-crossing finding)</option>
                    {CURA_DISEASES.map((disease) => (
                      <option key={disease} value={disease}>
                        {formatDiseaseLabel(disease)}
                      </option>
                    ))}
                  </select>
                  <p className="form-hint">
                    When left on Auto, Grad-CAM is generated only if at least one disease crosses
                    its configured threshold.
                  </p>
                </div>
              </>
            )}

            {isAnalyzing && (
              <div className="processing-banner" role="status" aria-live="polite">
                <Loader2 size={18} className="spin" style={{ flexShrink: 0, marginTop: "2px" }} />
                <div style={{ fontSize: "13px" }}>
                  <div style={{ fontWeight: 600 }}>Running multimodal CPU inference...</div>
                  <div style={{ marginTop: "3px", color: "var(--color-text-secondary)" }}>
                    Multiple neural networks (DenseNet121, DenseNet169, and ConvNeXt-Tiny) are
                    evaluating the radiograph
                    {includeGradcam ? " and computing Grad-CAM attention maps" : ""}. This may take
                    several seconds on CPU.
                  </div>
                </div>
              </div>
            )}

            <button
              type="button"
              className="btn btn-accent"
              style={{ height: "42px", width: "100%" }}
              disabled={!selectedFile || Boolean(clientError) || isAnalyzing}
              onClick={onAnalyze}
            >
              {isAnalyzing ? (
                <>
                  <Loader2 size={16} className="spin" />
                  Analyzing Chest X-ray...
                </>
              ) : (
                <>
                  <ScanLine size={16} />
                  Analyze Chest X-ray
                </>
              )}
            </button>
          </div>
        </section>
      </div>

      <MedicalDisclaimer showGradcamNote={includeGradcam} />
    </div>
  );
}
