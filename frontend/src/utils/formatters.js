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
