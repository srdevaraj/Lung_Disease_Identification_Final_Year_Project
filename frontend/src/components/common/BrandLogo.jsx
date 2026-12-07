import siteLogo from "../../../assets/project sitelogo.png";
import "./BrandLogo.css";

export const BRAND_NAME = "ChestXray GenAI";
export const BRAND_TAGLINE = "AI-Powered Chest X-ray Analysis";
export const BRAND_DESCRIPTION =
  "An AI-powered research and decision-support platform for chest X-ray disease classification, abnormality localization, visual explanations and intelligent radiology report generation.";

export default function BrandLogo({
  size = "md",
  theme = "dark",
  showTagline = true,
  markOnly = false,
}) {
  return (
    <div
      className={`cxr-brand cxr-brand--${size} cxr-brand--${theme}`}
      aria-label={`${BRAND_NAME} — ${BRAND_TAGLINE}`}
    >
      <div className="cxr-brand-mark">
        <img
          src={siteLogo}
          alt={markOnly ? `${BRAND_NAME} logo` : ""}
          aria-hidden={markOnly ? undefined : true}
          className="cxr-brand-img"
        />
      </div>
      {!markOnly && (
        <div className="cxr-brand-text">
          <div className="cxr-brand-name">{BRAND_NAME}</div>
          {showTagline && <div className="cxr-brand-tagline">{BRAND_TAGLINE}</div>}
        </div>
      )}
    </div>
  );
}
