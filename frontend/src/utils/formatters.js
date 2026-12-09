export const CURA_DISEASES = [
  "Atelectasis",
  "Cardiomegaly",
  "Effusion",
  "Infiltration",
  "Mass",
  "Nodule",
  "Pneumonia",
  "Pleural_Thickening",
  "Pneumothorax",
  "Consolidation",
  "Edema",
  "Emphysema",
  "Fibrosis",
  "Hernia",
];

export const GRADCAM_ARCHITECTURES = [
  { value: "ensemble", label: "Ensemble Average (3 models)" },
  { value: "densenet121", label: "DenseNet121 (features.denseblock4)" },
  { value: "densenet169", label: "DenseNet169 (features.denseblock4)" },
  { value: "convnext_tiny", label: "ConvNeXt-Tiny (features.7)" },
];

export const OPERATING_PROFILES = [
  {
    value: "official_baseline",
    label: "Official Baseline Profile",
    description:
      "Uses the unmodified original Cura thresholds (higher specificity, baseline screening cutoff).",
  },
  {
    value: "validated_screening_v1",
    label: "Validated Screening Profile v1 (Higher Sensitivity)",
    description:
      "This profile is designed to flag more potentially abnormal patterns. It may also produce additional false-positive findings, so professional medical review is important.",
  },
];

export function formatDistancePoints(distance) {
  if (typeof distance !== "number" || Number.isNaN(distance)) return "—";
  const pp = distance * 100;
  const sign = pp >= 0 ? "+" : "";
  return `${sign}${pp.toFixed(1)} pp`;
}

export function formatPolarityStatus(status) {
  switch (status) {
    case "monochrome1_inverted_via_metadata":
      return "MONOCHROME1 normalized via metadata";
    case "monochrome2_confirmed":
      return "MONOCHROME2 confirmed";
    case "suspected_inverted_no_metadata":
      return "Possible inverted polarity (unmodified)";
    default:
      return "Standard";
  }
}

export function formatDiseaseLabel(name) {
  if (!name) return "";
  return name.replace(/_/g, " ");
}

export function formatDateTime(isoString) {
  if (!isoString) return "—";
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return "—";
  return new Intl.DateTimeFormat(undefined, {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  }).format(date);
}

export function formatBytes(bytes) {
  if (typeof bytes !== "number" || Number.isNaN(bytes) || bytes < 0) return "—";
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  return `${(kb / 1024).toFixed(2)} MB`;
}

export function formatDurationMs(ms) {
  if (typeof ms !== "number" || Number.isNaN(ms)) return "—";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

export function formatProbabilityPercent(prob) {
  if (typeof prob !== "number" || Number.isNaN(prob)) return "—";
  return `${(prob * 100).toFixed(1)}%`;
}

export function shortenId(uuidStr) {
  if (!uuidStr || typeof uuidStr !== "string") return "—";
  return uuidStr.length > 13 ? `${uuidStr.slice(0, 8)}…${uuidStr.slice(-4)}` : uuidStr;
}
