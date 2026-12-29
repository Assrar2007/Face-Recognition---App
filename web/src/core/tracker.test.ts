import { describe, expect, it } from 'vitest';
import { FaceTracker, emaAlpha, iou, type Detection } from './tracker';

const box = (x: number, y = 100, s = 100) => ({ x, y, w: s, h: s });
const scores = (...v: number[]) => Float32Array.from(v);
const HAPPY = scores(0, 0, 0, 1, 0, 0, 0);
const SAD = scores(0, 0, 0, 0, 1, 0, 0);
const det = (b: ReturnType<typeof box>, s: Float32Array | null = HAPPY): Detection => ({ box: b, scores: s });

describe('emaAlpha', () => {
  it('is time-based: one half-life gives weight 0.5', () => {
    expect(emaAlpha(400, 400)).toBeCloseTo(0.5);
    expect(emaAlpha(800, 400)).toBeCloseTo(0.75);
  });
  it('disables smoothing at half-life 0 and ignores zero dt', () => {
    expect(emaAlpha(16, 0)).toBe(1);
    expect(emaAlpha(0, 400)).toBe(0);
  });
  it('gives the same result for many small steps as one big step', () => {
    let v = 0;
    for (let i = 0; i < 10; i++) v += emaAlpha(40, 400) * (1 - v);
    expect(v).toBeCloseTo(emaAlpha(400, 400), 10);
  });
});

describe('iou', () => {
  it('handles identical, disjoint and partial overlap', () => {
    expect(iou(box(0), box(0))).toBe(1);
    expect(iou(box(0), box(500))).toBe(0);
    expect(iou(box(0), box(50))).toBeCloseTo(50 / 150);
  });
});

describe('FaceTracker', () => {
  it('keeps the same id for a face that moves a little', () => {
    const t = new FaceTracker();
    const [a] = t.update([det(box(100))], 0);
    const [b] = t.update([det(box(110))], 100);
    expect(b.id).toBe(a.id);
    expect(b.updates).toBe(2);
  });

  it('assigns separate ids to separate faces and matches each to itself', () => {
    const t = new FaceTracker();
    t.update([det(box(0)), det(box(400))], 0);
    const tracks = t.update([det(box(405)), det(box(5))], 100);
    expect(tracks.map((x) => x.id).sort()).toEqual([1, 2]);
    const left = tracks.find((x) => x.box.x < 200)!;
    const right = tracks.find((x) => x.box.x > 200)!;
    expect(left.id).not.toBe(right.id);
  });

  it('smooths scores with the configured half-life', () => {
    const t = new FaceTracker({ halfLifeMs: 400, hysteresis: 0 });
    t.update([det(box(100), HAPPY)], 0);
    const [tr] = t.update([det(box(100), SAD)], 400);
    expect(tr.scores![3]).toBeCloseTo(0.5);
    expect(tr.scores![4]).toBeCloseTo(0.5);
  });

  it('with smoothing off, follows each analysis exactly', () => {
    const t = new FaceTracker({ halfLifeMs: 0 });
    t.update([det(box(100), HAPPY)], 0);
    const [tr] = t.update([det(box(100), SAD)], 16);
    expect(Array.from(tr.scores!)).toEqual(Array.from(SAD));
    expect(tr.displayIndex).toBe(4);
  });

  it('applies hysteresis before switching the displayed label', () => {
    const t = new FaceTracker({ halfLifeMs: 100, hysteresis: 0.1 });
    t.update([det(box(100), scores(0, 0, 0, 0.6, 0.4, 0, 0))], 0);
    // Sad now slightly ahead after smoothing, but not by the hysteresis margin.
    const [tr] = t.update([det(box(100), scores(0, 0, 0, 0.47, 0.53, 0, 0))], 10_000);
    expect(tr.scores![4]).toBeGreaterThan(tr.scores![3]);
    expect(tr.displayIndex).toBe(3);
    const [tr2] = t.update([det(box(100), SAD)], 20_000);
    expect(tr2.displayIndex).toBe(4);
  });

  it('expires faces that disappear, then gives a returning face a new id', () => {
    const t = new FaceTracker({ maxMissingMs: 500 });
    t.update([det(box(100))], 0);
    expect(t.update([], 400)).toHaveLength(1);
    expect(t.update([], 600)).toHaveLength(0);
    const [back] = t.update([det(box(100))], 700);
    expect(back.id).toBe(2);
  });

  it('keeps the last estimate while a face is too small', () => {
    const t = new FaceTracker();
    t.update([det(box(100), HAPPY)], 0);
    const [tr] = t.update([det(box(100), null)], 100);
    expect(tr.tooSmall).toBe(true);
    expect(tr.scores![3]).toBeCloseTo(1);
  });

  it('starts a too-small face without scores', () => {
    const [tr] = new FaceTracker().update([det(box(100), null)], 0);
    expect(tr.scores).toBeNull();
    expect(tr.displayIndex).toBe(-1);
  });

  it('caps the number of tracks, keeping the largest faces', () => {
    const t = new FaceTracker({ maxTracks: 2 });
    const tracks = t.update([det(box(0, 0, 50)), det(box(200, 0, 150)), det(box(400, 0, 100))], 0);
    expect(tracks).toHaveLength(2);
    expect(tracks.map((x) => x.box.w).sort((a, b) => a - b)).toEqual([100, 150]);
  });

  it('reset clears tracks and ids', () => {
    const t = new FaceTracker();
    t.update([det(box(0))], 0);
    t.reset();
    expect(t.current).toHaveLength(0);
    expect(t.update([det(box(0))], 10)[0].id).toBe(1);
  });
});
