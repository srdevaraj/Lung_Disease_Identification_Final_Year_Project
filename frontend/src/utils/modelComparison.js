import { formatDiseaseLabel } from "./formatters.js";

export const COMPARISON_MODEL_DEFS = [
  { key: "densenet121", label: "DenseNet121" },
  { key: "densenet169", label: "DenseNet169" },
  { key: "convnext_tiny", label: "ConvNeXt-Tiny" },
];

export function formatRawModelScore(score) {
  if (typeof score !== "number" || Number.isNaN(score)) return "—";
  return `${(score * 100).toFixed(1)}%`;
}

export function buildModelComparisonData(classification) {
  const predictions = Array.isArray(classification?.predictions)
    ? classification.predictions
    : [];
  const topLevelMap = classification?.individual_model_scores || null;

  const hasIndividualScores = predictions.some((item) => {
    if (item?.model_scores && Object.keys(item.model_scores).length > 0) {
      return true;
    }
    if (topLevelMap) {
      return COMPARISON_MODEL_DEFS.some(
        (m) => typeof topLevelMap?.[m.key]?.[item.disease_name] === "number"
      );
    }
    return false;
  });

  const rows = predictions.map((item) => {
    const scores = {};
    for (const modelDef of COMPARISON_MODEL_DEFS) {
      const fromRow = item?.model_scores?.[modelDef.key];
      const fromMap = topLevelMap?.[modelDef.key]?.[item.disease_name];
      const resolved =
        typeof fromRow === "number"
          ? fromRow
          : typeof fromMap === "number"
            ? fromMap
            : null;
      scores[modelDef.key] = resolved;
    }

    const isNear = Boolean(item?.near_threshold);
    const statusLabel = item?.predicted
      ? "Above Threshold"
      : isNear
        ? "Near Threshold"
        : "Below Threshold";

    return {
      disease_name: item.disease_name,
      display_name: formatDiseaseLabel(item.disease_name),
      scores,
      ensemble_score: typeof item?.probability === "number" ? item.probability : null,
      threshold: typeof item?.threshold === "number" ? item.threshold : null,
      predicted: Boolean(item?.predicted),
      near_threshold: isNear,
      status_label: statusLabel,
    };
  });

  return {
    hasIndividualScores,
    models: COMPARISON_MODEL_DEFS,
    rows,
  };
}
