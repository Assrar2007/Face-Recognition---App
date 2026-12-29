/**
 * The model I/O contract (models/emotion_model.json), written by
 * `python -m emotion_app.convert`. The browser reads it before loading the model.
 */

export interface InputSpec {
  height: number;
  width: number;
  channels: number;
  layout: 'NHWC';
  color: 'grayscale';
  scale: number;
  offset: number;
}

export interface Provenance {
  source: string;
  training_data: string;
  license: string;
  evaluation: string;
  calibrated: boolean;
  verified: boolean;
}

export interface ModelContract {
  labels: string[];
  input: InputSpec;
  input_name: string;
  output_name: string;
  min_top_score: number;
  min_margin: number;
  provenance: Provenance;
  onnx_sha256: string;
  parameters: number;
  contract_version: number;
}

export class ContractError extends Error {
  override name = 'ContractError';
}

const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const isPosInt = (v: unknown): v is number => Number.isInteger(v) && (v as number) > 0;

export function parseContract(raw: unknown): ModelContract {
  if (!raw || typeof raw !== 'object') throw new ContractError('model contract is not a JSON object');
  const c = raw as Record<string, unknown>;
  if (c.contract_version !== 1) throw new ContractError(`unsupported contract_version ${String(c.contract_version)}`);
  const labels = c.labels;
  if (!Array.isArray(labels) || labels.length < 2 || !labels.every((l) => typeof l === 'string' && l.length > 0)) {
    throw new ContractError('"labels" must be a list of at least two names');
  }
  const input = c.input as Record<string, unknown> | undefined;
  if (!input || !isPosInt(input.height) || !isPosInt(input.width) || input.channels !== 1) {
    throw new ContractError('"input" must describe a single-channel image with positive height and width');
  }
  if (input.layout !== 'NHWC' || input.color !== 'grayscale') {
    throw new ContractError('only NHWC grayscale input is supported by the browser preprocessing');
  }
  if (!isNum(input.scale) || !isNum(input.offset)) throw new ContractError('input.scale and input.offset must be numbers');
  const minTop = c.min_top_score;
  const minMargin = c.min_margin;
  if (!isNum(minTop) || minTop < 0 || minTop > 1 || !isNum(minMargin) || minMargin < 0 || minMargin > 1) {
    throw new ContractError('certainty thresholds must be numbers between 0 and 1');
  }
  const provenance = (c.provenance ?? {}) as Partial<Provenance>;
  return {
    labels: labels as string[],
    input: input as unknown as InputSpec,
    input_name: typeof c.input_name === 'string' ? c.input_name : 'input',
    output_name: typeof c.output_name === 'string' ? c.output_name : 'scores',
    min_top_score: minTop,
    min_margin: minMargin,
    provenance: {
      source: provenance.source ?? 'Unknown',
      training_data: provenance.training_data ?? 'Not documented',
      license: provenance.license ?? 'Not documented',
      evaluation: provenance.evaluation ?? 'No evaluation results are available',
      calibrated: provenance.calibrated === true,
      verified: provenance.verified === true,
    },
    onnx_sha256: typeof c.onnx_sha256 === 'string' ? c.onnx_sha256 : '',
    parameters: isNum(c.parameters) ? c.parameters : 0,
    contract_version: 1,
  };
}
