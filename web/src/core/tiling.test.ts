import { describe, expect, it } from 'vitest';
import { makeTiles, nonMaxSuppression } from './tiling';

describe('makeTiles', () => {
  it('covers a wide image with overlapping squares at two scales', () => {
    const tiles = makeTiles(1024, 512);
    const big = tiles.filter((t) => t.w === 512);
    const small = tiles.filter((t) => t.w === 256);
    expect(big.map((t) => t.x)).toEqual([0, 256, 512]);
    expect(small.length).toBe(7 * 3);
    for (const t of tiles) {
      expect(t.x + t.w).toBeLessThanOrEqual(1024);
      expect(t.y + t.h).toBeLessThanOrEqual(512);
    }
  });
  it('skips tiles smaller than the minimum', () => {
    expect(makeTiles(300, 300).every((t) => t.w === 300)).toBe(true);
    expect(makeTiles(300, 300)).toHaveLength(1);
  });
});

describe('nonMaxSuppression', () => {
  const b = (x: number, w: number, confidence: number) => ({ x, y: 0, w, h: w, confidence });
  it('keeps the strongest of overlapping boxes and separate faces', () => {
    const kept = nonMaxSuppression([b(0, 100, 0.7), b(5, 100, 0.9), b(400, 100, 0.8)]);
    expect(kept.map((k) => k.confidence)).toEqual([0.9, 0.8]);
  });
  it('drops a box mostly inside a stronger one', () => {
    expect(nonMaxSuppression([b(0, 200, 0.9), b(20, 60, 0.95)].reverse()).length).toBe(1);
  });
});
