/** Expression classifier: the converted ONNX model, run with ONNX Runtime Web (WebAssembly). */

import * as ort from 'onnxruntime-web/wasm';
import { ContractError, parseContract, type ModelContract } from '../core/contract';
import { validateScores } from '../core/scores';

const MODEL_BASE = `${import.meta.env.BASE_URL}model/`;

ort.env.wasm.wasmPaths = `${import.meta.env.BASE_URL}vendor/ort/`;
// The model is tiny (≈356k parameters); one thread avoids needing cross-origin isolation.
ort.env.wasm.numThreads = 1;
ort.env.logLevel = 'error';

export class ModelLoadError extends Error {
  override name = 'ModelLoadError';
  constructor(
    message: string,
    readonly hint: string,
  ) {
    super(message);
  }
}

const SETUP_HINT =
  'Place emotion_model.h5 in the models/ folder, run "python -m emotion_app.convert", then restart the server and reload this page.';

async function fetchOrThrow(url: string, what: string): Promise<Response> {
  let res: Response;
  try {
    res = await fetch(url, { cache: 'no-cache' });
  } catch {
    throw new ModelLoadError(`Could not reach the server to download the ${what}.`, 'Check that the server is running, then reload.');
  }
  if (!res.ok) {
    let detail = '';
    try {
      const body = (await res.json()) as { reason?: string; hint?: string };
      if (body.reason) detail = ` (${body.reason})`;
      if (body.hint) throw new ModelLoadError(`The ${what} is unavailable${detail}.`, body.hint);
    } catch (e) {
      if (e instanceof ModelLoadError) throw e;
    }
    throw new ModelLoadError(`The ${what} is unavailable (HTTP ${res.status})${detail}.`, SETUP_HINT);
  }
  return res;
}

async function sha256Hex(buf: ArrayBuffer): Promise<string | null> {
  if (!globalThis.crypto?.subtle) return null; // not available outside secure contexts
  const digest = await crypto.subtle.digest('SHA-256', buf);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

export class Classifier {
  private busy = false;
  /** Runs are chained so two inferences never overlap on one session. */
  private queue: Promise<unknown> = Promise.resolve();

  private constructor(
    private session: ort.InferenceSession | null,
    readonly contract: ModelContract,
  ) {}

  static async load(onProgress?: (step: string) => void): Promise<Classifier> {
    onProgress?.('Reading model description');
    let contract: ModelContract;
    try {
      contract = parseContract(await (await fetchOrThrow(`${MODEL_BASE}emotion_model.json`, 'model description')).json());
    } catch (e) {
      if (e instanceof ModelLoadError) throw e;
      const msg = e instanceof ContractError ? e.message : 'it is not valid JSON';
      throw new ModelLoadError(`The model description file is invalid: ${msg}.`, SETUP_HINT);
    }

    onProgress?.('Downloading expression model');
    const bytes = await (await fetchOrThrow(`${MODEL_BASE}emotion_model.onnx`, 'expression model')).arrayBuffer();
    const digest = await sha256Hex(bytes);
    if (contract.onnx_sha256 && digest && digest !== contract.onnx_sha256) {
      throw new ModelLoadError(
        'The expression model file does not match its checksum. It may be corrupt or out of date.',
        SETUP_HINT,
      );
    }

    onProgress?.('Starting the model runtime');
    let session: ort.InferenceSession;
    try {
      session = await ort.InferenceSession.create(new Uint8Array(bytes), {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
    } catch (e) {
      console.error('[classifier] session create failed', e);
      throw new ModelLoadError('The expression model could not be loaded by ONNX Runtime.', SETUP_HINT);
    }
    const clf = new Classifier(session, contract);
    if (!session.inputNames.includes(contract.input_name) || !session.outputNames.includes(contract.output_name)) {
      await clf.dispose();
      throw new ModelLoadError(
        `The model's inputs/outputs (${session.inputNames.join(', ')} → ${session.outputNames.join(', ')}) do not match its description.`,
        SETUP_HINT,
      );
    }
    // Self-test: a blank face must produce a valid score vector of the right length.
    const { height, width } = contract.input;
    try {
      const out = await clf.run(new Float32Array(height * width), 1);
      validateScores(out[0], contract.labels.length);
    } catch (e) {
      await clf.dispose();
      throw new ModelLoadError(
        `The model failed its self-test: ${e instanceof Error ? e.message : String(e)}.`,
        SETUP_HINT,
      );
    }
    return clf;
  }

  get isBusy(): boolean {
    return this.busy;
  }

  /** Run a batch of preprocessed faces packed into one array of length n * H * W. */
  run(batch: Float32Array, n: number): Promise<Float32Array[]> {
    const next = this.queue.then(() => this.runNow(batch, n));
    this.queue = next.catch(() => undefined);
    return next;
  }

  private async runNow(batch: Float32Array, n: number): Promise<Float32Array[]> {
    if (!this.session) throw new Error('classifier has been disposed');
    if (n === 0) return [];
    const { height, width, channels } = this.contract.input;
    if (batch.length !== n * height * width * channels) throw new RangeError('batch size does not match input shape');
    this.busy = true;
    const input = new ort.Tensor('float32', batch, [n, height, width, channels]);
    try {
      const result = await this.session.run({ [this.contract.input_name]: input });
      const out = result[this.contract.output_name];
      const data = out.data as Float32Array;
      const k = this.contract.labels.length;
      if (data.length !== n * k) throw new RangeError(`model returned ${data.length} values, expected ${n * k}`);
      const rows = Array.from({ length: n }, (_, i) => data.slice(i * k, (i + 1) * k));
      out.dispose();
      return rows;
    } finally {
      input.dispose();
      this.busy = false;
    }
  }

  async dispose(): Promise<void> {
    await this.queue;
    const s = this.session;
    this.session = null;
    await s?.release();
  }
}
