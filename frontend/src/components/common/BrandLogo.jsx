import "./BrandLogo.css";

export const BRAND_NAME = "ChestXray GenAI";
export const BRAND_TAGLINE = "AI-Powered Chest X-ray Analysis";
export const BRAND_DESCRIPTION =
  "An AI-powered research and decision-support platform for chest X-ray disease classification, abnormality localization, visual explanations and intelligent radiology report generation.";

export function BrandMarkSvg({ size = 20, theme = "dark" }) {
  const accentColor = theme === "light" ? "#168c86" : "#ffffff";
  const frameStroke = theme === "light" ? "#5eead4" : "rgba(255, 255, 255, 0.72)";
  const midlineStroke = theme === "light" ? "#9cb0c1" : "rgba(255, 255, 255, 0.55)";

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
    >
      {/* Radiology scan corner brackets */}
      <path
        d="M4.5 7.5V5.5C4.5 4.94772 4.94772 4.5 5.5 4.5H7.5"
        stroke={frameStroke}
        strokeWidth="1.7"
        strokeLinecap="round"
      />
      <path
        d="M16.5 4.5H18.5C19.0523 4.5 19.5 4.94772 19.5 5.5V7.5"
        stroke={frameStroke}
        strokeWidth="1.7"
        strokeLinecap="round"
      />
      <path
        d="M4.5 16.5V18.5C4.5 19.0523 4.94772 19.5 5.5 19.5H7.5"
        stroke={frameStroke}
        strokeWidth="1.7"
        strokeLinecap="round"
      />
      <path
        d="M16.5 19.5H18.5C19.0523 19.5 19.5 19.0523 19.5 18.5V16.5"
        stroke={frameStroke}
        strokeWidth="1.7"
        strokeLinecap="round"
      />
      {/* Midline & minimal symmetric thoracic lung contours */}
      <path
        d="M12 6.5V17.5"
        stroke={midlineStroke}
        strokeWidth="1.4"
        strokeLinecap="round"
      />
      <path
        d="M10.5 8.5C8.3 9.1 7 11.4 7 14C7 15.6 7.9 16.7 9.4 16.7H10.5V8.5Z"
        stroke="#ffffff"
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
      <path
        d="M13.5 8.5C15.7 9.1 17 11.4 17 14C17 15.6 16.1 16.7 14.6 16.7H13.5V8.5Z"
        stroke="#ffffff"
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
      {/* Active scan line */}
      <path
        d="M5.5 12.2H18.5"
        stroke={accentColor}
        strokeWidth="1.4"
        strokeLinecap="round"
      />
    </svg>
  );
}

export default function BrandLogo({
  size = "md",
  theme = "dark",
  showTagline = true,
  markOnly = false,
}) {
  const iconSize = size === "sm" ? 17 : size === "lg" ? 23 : 20;

  return (
    <div
      className={`cxr-brand cxr-brand--${size} cxr-brand--${theme}`}
      aria-label={`${BRAND_NAME} — ${BRAND_TAGLINE}`}
    >
      <div className="cxr-brand-mark" aria-hidden="true">
        <BrandMarkSvg size={iconSize} theme={theme} />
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
