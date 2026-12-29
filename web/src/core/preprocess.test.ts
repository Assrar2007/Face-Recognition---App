import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { MIN_FACE_PX, cropToModelInput, resizeAreaGray, rgbaToGray, squareCropBox } from './preprocess';

interface Case {
  width: number;
  height: number;
  rgba_b64: string;
  gray_b64: string;
  expected_b64: string;
}
const fixture = JSON.parse(readFileSync(new URL('./__fixtures__/preprocess.json', import.meta.url), 'utf8')) as {
  opencv: string;
  cases: Case[];
};
const bytes = (b64: string) => new Uint8Array(Buffer.from(b64, 'base64'));
const floats = (b64: string) => {
  const b = Buffer.from(b64, 'base64');
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
};

describe('grayscale conversion', () => {
  it.each(fixture.cases.map((c) => [`${c.width}x${c.height}`, c] as const))('matches cv2.cvtColor exactly (%s)', (_, c) => {
    expect(Array.from(rgbaToGray(bytes(c.rgba_b64), c.width, c.height))).toEqual(Array.from(bytes(c.gray_b64)));
  });

  it('uses BT.601 weights on pure channels', () => {
    const px = new Uint8Array([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255]);
    expect(Array.from(rgbaToGray(px, 3, 1))).toEqual([76, 150, 29]);
  });

  it('rejects short buffers', () => {
    expect(() => rgbaToGray(new Uint8Array(8), 3, 1)).toThrow(RangeError);
  });
});

describe('model input (gray -> INTER_AREA 48x48 -> /255)', () => {
  it.each(fixture.cases.map((c) => [`${c.width}x${c.height}`, c] as const))('agrees with OpenCV (%s)', (_, c) => {
    const out = new Float32Array(48 * 48);
    cropToModelInput(bytes(c.rgba_b64), c.width, c.height, 48, 48, 1 / 255, 0, out);
    const want = floats(c.expected_b64);
    let maxDiff = 0;
    let sum = 0;
    for (let i = 0; i < out.length; i++) {
      const d = Math.abs(out[i] - want[i]);
      maxDiff = Math.max(maxDiff, d);
      sum += d;
    }
    // OpenCV rounds to uint8 with its own fixed-point maths; allow one gray level.
    expect(maxDiff).toBeLessThanOrEqual(1 / 255 + 1e-6);
    expect(sum / out.length).toBeLessThan(0.05 / 255);
  });

  it('averages exact 2x2 blocks', () => {
    const gray = new Uint8Array([0, 100, 10, 30, 200, 100, 50, 70]);
    // 4x2 -> 2x1
    expect(Array.from(resizeAreaGray(gray, 4, 2, 2, 1))).toEqual([100, 40]);
  });

  it('refuses to upscale', () => {
    expect(() => resizeAreaGray(new Uint8Array(40 * 40), 40, 40, 48, 48)).toThrow(RangeError);
  });
});

describe('squareCropBox', () => {
  it('centres a square on the detection', () => {
    expect(squareCropBox({ x: 100, y: 100, w: 60, h: 80 }, 640, 480, 1)).toEqual({ x: 90, y: 100, w: 80, h: 80 });
  });

  it('clamps at the image edge', () => {
    const b = squareCropBox({ x: -20, y: -10, w: 100, h: 100 }, 200, 150, 1.2)!;
    expect(b.x).toBe(0);
    expect(b.y).toBe(0);
    expect(b.x + b.w).toBeLessThanOrEqual(200);
  });

  it('returns null for empty input', () => {
    expect(squareCropBox({ x: 0, y: 0, w: 0, h: 10 }, 100, 100)).toBeNull();
    expect(squareCropBox({ x: 500, y: 500, w: 10, h: 10 }, 100, 100)).toBeNull();
  });

  it('keeps the minimum face size at the model resolution', () => {
    expect(MIN_FACE_PX).toBe(48);
  });
});

describe('alignToHaar', () => {
  it('maps the measured BlazeFace box close to the Haar box', async () => {
    const { alignToHaar } = await import('./preprocess');
    const a = alignToHaar({ x: 173, y: 73, w: 101, h: 101 });
    const haar = { x: 176, y: 66, w: 95, h: 95 };
    expect(Math.abs(a.x - haar.x)).toBeLessThan(3);
    expect(Math.abs(a.y - haar.y)).toBeLessThan(3);
    expect(Math.abs(a.w - haar.w)).toBeLessThan(2);
  });
});
