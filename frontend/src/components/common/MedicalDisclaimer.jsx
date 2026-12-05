import { Info, ShieldAlert } from "lucide-react";

export default function MedicalDisclaimer({ showGradcamNote = false }) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
      <div className="callout callout-warning" role="note" aria-label="Medical disclaimer">
        <ShieldAlert size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
        <div>
          <strong>Decision-Support Notice:</strong> AI-generated results are for research and
          decision-support purposes only. These predictions are not confirmed medical diagnoses
          and must be reviewed by a qualified healthcare professional.
        </div>
      </div>
      {showGradcamNote && (
        <div className="callout callout-info" role="note" aria-label="Grad-CAM limitation">
          <Info size={17} style={{ flexShrink: 0, marginTop: "2px" }} />
          <div>
            <strong>Explainability Scope:</strong> Grad-CAM visualizations represent approximate
            model attention regions. They are not exact disease segmentation masks or medically
            verified abnormality boundaries.
          </div>
        </div>
      )}
    </div>
  );
}
