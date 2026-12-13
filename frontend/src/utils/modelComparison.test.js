import assert from "node:assert/strict";
import test from "node:test";
import { CURA_DISEASES } from "./formatters.js";
import { buildModelComparisonData, formatRawModelScore } from "./modelComparison.js";

test("buildModelComparisonData maps all 14 findings with individual models and ensemble", () => {
  const predictions = CURA_DISEASES.map((disease, idx) => {
    const d121 = Number((0.1 + idx * 0.02).toFixed(6));
    const d169 = Number((0.12 + idx * 0.02).toFixed(6));
    const cnx = Number((0.14 + idx * 0.02).toFixed(6));
    const ens = Number(((d121 + d169 + cnx) / 3).toFixed(6));
    const threshold = 0.35;
    return {
      disease_name: disease,
      probability: ens,
      threshold,
      predicted: ens >= threshold,
      near_threshold: ens < threshold && threshold - ens <= 0.1,
      model_scores: {
        densenet121: d121,
        densenet169: d169,
        convnext_tiny: cnx,
      },
    };
  });

  const result = buildModelComparisonData({
    predictions,
    individual_model_scores: null,
  });

  assert.equal(result.hasIndividualScores, true);
  assert.equal(result.rows.length, 14);
  assert.deepEqual(
    result.rows.map((r) => r.disease_name),
    CURA_DISEASES
  );

  const first = result.rows[0];
  assert.equal(formatRawModelScore(first.scores.densenet121), "10.0%");
  assert.equal(formatRawModelScore(first.scores.densenet169), "12.0%");
  assert.equal(formatRawModelScore(first.scores.convnext_tiny), "14.0%");
  assert.equal(formatRawModelScore(first.ensemble_score), "12.0%");
  assert.equal(first.status_label, "Below Threshold");

  const last = result.rows[13];
  assert.equal(last.predicted, true);
  assert.equal(last.status_label, "Above Threshold");
});

test("buildModelComparisonData handles legacy records without individual model scores", () => {
  const predictions = CURA_DISEASES.map((disease) => ({
    disease_name: disease,
    probability: 0.2,
    threshold: 0.5,
    predicted: false,
    near_threshold: false,
    model_scores: null,
  }));

  const result = buildModelComparisonData({
    predictions,
    individual_model_scores: null,
  });

  assert.equal(result.hasIndividualScores, false);
  assert.equal(result.rows.length, 14);
  assert.equal(formatRawModelScore(result.rows[0].scores.densenet121), "—");
  assert.equal(formatRawModelScore(result.rows[0].ensemble_score), "20.0%");
});
