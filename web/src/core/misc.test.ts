import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { classifyCameraError, describeCameraProblem } from './camera-errors';
import { ContractError, parseContract } from './contract';
import { MAX_IMAGE_BYTES, MAX_VIDEO_BYTES, checkFile, checkImageDimensions, checkVideoDimensions } from './files';

describe('checkFile', () => {
  it('accepts supported images and videos', () => {
    expect(checkFile({ name: 'a.jpg', type: 'image/jpeg', size: 1000 })).toEqual({ ok: true, kind: 'image' });
    expect(checkFile({ name: 'clip.webm', type: 'video/webm', size: 1000 })).toEqual({ ok: true, kind: 'video' });
  });
  it('falls back to the extension when the MIME type is empty', () => {
    expect(checkFile({ name: 'clip.MOV', type: '', size: 10 })).toEqual({ ok: true, kind: 'video' });
  });
  it('rejects other types, empty files and oversize files', () => {
    expect(checkFile({ name: 'x.svg', type: 'image/svg+xml', size: 10 }).ok).toBe(false);
    expect(checkFile({ name: 'x.exe', type: 'application/x-msdownload', size: 10 }).ok).toBe(false);
    expect(checkFile({ name: 'x.png', type: 'image/png', size: 0 }).ok).toBe(false);
    const big = checkFile({ name: 'x.png', type: 'image/png', size: MAX_IMAGE_BYTES + 1 });
    expect(big.ok).toBe(false);
    expect(!big.ok && big.message).toMatch(/20 MB/);
    expect(checkFile({ name: 'x.mp4', type: 'video/mp4', size: MAX_VIDEO_BYTES + 1 }).ok).toBe(false);
  });
  it('checks decoded dimensions', () => {
    expect(checkImageDimensions(640, 480)).toBeNull();
    expect(checkImageDimensions(0, 480)).toMatch(/decoded/);
    expect(checkImageDimensions(10000, 10000)).toMatch(/too large/);
    expect(checkVideoDimensions(1920, 1080)).toBeNull();
    expect(checkVideoDimensions(7680, 4320)).toMatch(/4096/);
  });
});

describe('camera errors', () => {
  const err = (name: string) => Object.assign(new Error(name), { name });
  it.each([
    ['NotAllowedError', 'denied'],
    ['NotFoundError', 'not_found'],
    ['OverconstrainedError', 'not_found'],
    ['NotReadableError', 'in_use'],
    ['SecurityError', 'insecure'],
    ['WeirdError', 'unknown'],
  ])('%s -> %s', (name, kind) => {
    expect(classifyCameraError(err(name), true, true)).toBe(kind);
  });
  it('detects insecure contexts and missing API first', () => {
    expect(classifyCameraError(err('NotAllowedError'), false, true)).toBe('insecure');
    expect(classifyCameraError(null, true, false)).toBe('unsupported');
  });
  it('has recovery text for every case', () => {
    for (const k of ['denied', 'not_found', 'in_use', 'insecure', 'unsupported', 'disconnected', 'unknown'] as const) {
      const info = describeCameraProblem(k);
      expect(info.title.length).toBeGreaterThan(5);
      expect(info.detail.length).toBeGreaterThan(20);
    }
    expect(describeCameraProblem('insecure').canRetry).toBe(false);
  });
});

describe('parseContract', () => {
  const real = new URL('../../../models/emotion_model.json', import.meta.url);
  let raw: Record<string, unknown> | null = null;
  try {
    raw = JSON.parse(readFileSync(real, 'utf8'));
  } catch {
    raw = null;
  }

  it.skipIf(!raw)('accepts the contract written by the converter', () => {
    const c = parseContract(raw);
    expect(c.labels).toEqual(['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']);
    expect(c.input).toMatchObject({ height: 48, width: 48, channels: 1, layout: 'NHWC' });
    expect(c.provenance.calibrated).toBe(false);
  });

  const base = () => ({
    contract_version: 1,
    labels: ['A', 'B'],
    input: { height: 48, width: 48, channels: 1, layout: 'NHWC', color: 'grayscale', scale: 1 / 255, offset: 0 },
    min_top_score: 0.45,
    min_margin: 0.15,
  });

  it('fills defaults for optional fields', () => {
    const c = parseContract(base());
    expect(c.input_name).toBe('input');
    expect(c.provenance.verified).toBe(false);
  });

  it.each([
    ['wrong version', { contract_version: 2 }],
    ['no labels', { labels: [] }],
    ['RGB input', { input: { ...base().input, channels: 3 } }],
    ['NCHW layout', { input: { ...base().input, layout: 'NCHW' } }],
    ['bad threshold', { min_top_score: 2 }],
  ])('rejects %s', (_, patch) => {
    expect(() => parseContract({ ...base(), ...patch })).toThrow(ContractError);
  });
  it('rejects non-objects', () => {
    expect(() => parseContract(null)).toThrow(ContractError);
  });
});
