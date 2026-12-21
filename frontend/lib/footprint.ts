/** Energy and water estimates for the model calls behind one answer. */

export interface EstimateRange {
  low: number;
  central: number;
  high: number;
}

export interface StageImpact {
  stage: string;
  calls: number;
  input_tokens: number;
  output_tokens: number;
  energy_wh: EstimateRange;
  water_ml: EstimateRange;
  methods: string[];
  proxy: boolean;
}

export interface AnswerImpact {
  energy_wh: EstimateRange;
  water_ml: EstimateRange;
  onsite_water_ml: EstimateRange;
  method_version: string;
  proxy: boolean;
  stages: StageImpact[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0;
}

function isEstimateRange(value: unknown): value is EstimateRange {
  return (
    isRecord(value) && isNumber(value.low) && isNumber(value.central) && isNumber(value.high)
  );
}

function isStageImpact(value: unknown): value is StageImpact {
  return (
    isRecord(value) &&
    typeof value.stage === "string" &&
    isNumber(value.calls) &&
    isNumber(value.input_tokens) &&
    isNumber(value.output_tokens) &&
    isEstimateRange(value.energy_wh) &&
    isEstimateRange(value.water_ml) &&
    Array.isArray(value.methods) &&
    value.methods.every((method) => typeof method === "string") &&
    typeof value.proxy === "boolean"
  );
}

/** Validate the API's impact object; an older backend sends none. */
export function isAnswerImpact(value: unknown): value is AnswerImpact {
  return (
    isRecord(value) &&
    isEstimateRange(value.energy_wh) &&
    isEstimateRange(value.water_ml) &&
    isEstimateRange(value.onsite_water_ml) &&
    typeof value.method_version === "string" &&
    typeof value.proxy === "boolean" &&
    Array.isArray(value.stages) &&
    value.stages.every(isStageImpact)
  );
}

/** Round to two significant figures, so estimates never look more precise than they are. */
export function roughNumber(value: number): string {
  if (value === 0) {
    return "0";
  }
  const digits = Math.max(0, 1 - Math.floor(Math.log10(Math.abs(value))));
  return value.toFixed(Math.min(digits, 4));
}

const stageLabels: Record<string, string> = {
  metadata_filter: "Reading filters from your question",
  answer_synthesis: "Writing the answer",
  query_embedding: "Search embedding",
  document_embedding: "Passage embedding",
};

/** Name a pipeline stage in plain words. */
export function stageLabel(stage: string): string {
  return stageLabels[stage] ?? stage.replaceAll("_", " ");
}

/** One quiet line for under an answer: central energy and water, with the energy range. */
export function impactSummary(impact: AnswerImpact): string {
  const energy = impact.energy_wh;
  return (
    `About ${roughNumber(energy.central)} Wh and ${roughNumber(impact.water_ml.central)} mL ` +
    `of water (range ${roughNumber(energy.low)}–${roughNumber(energy.high)} Wh)`
  );
}

/** Compare energy with a 10 W LED bulb, which most people can picture. */
export function bulbComparison(energyWh: number): string {
  const seconds = (energyWh / 10) * 3600;
  if (seconds < 60) {
    return `about a 10 W LED bulb for ${Math.max(1, Math.round(seconds))} seconds`;
  }
  const minutes = Math.round(seconds / 60);
  return `about a 10 W LED bulb for ${minutes} minute${minutes === 1 ? "" : "s"}`;
}
