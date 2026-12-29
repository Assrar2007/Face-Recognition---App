/**
 * Short-lived face tracking + temporal smoothing.
 *
 * Detections from consecutive frames are matched by box overlap (IoU). Each track
 * keeps an exponentially smoothed score vector whose weight depends on elapsed
 * time (a half-life), so smoothing behaves the same at 5 or 15 analyses per second.
 * Track numbers are temporary and identify nothing about the person: a face that
 * leaves the frame for longer than `maxMissingMs` gets a new number when it returns.
 */

import type { Rect } from './preprocess';
import { argmax } from './scores';

export interface Detection {
  box: Rect;
  /** Raw model scores, or null when the face was too small to classify. */
  scores: Float32Array | null;
  /** The model's 48x48 input for this face (for the "what the model sees" preview). */
  preview?: Float32Array | null;
}

export interface Track {
  id: number;
  box: Rect;
  scores: Float64Array | null;
  rawScores: Float32Array | null;
  preview: Float32Array | null;
  displayIndex: number;
  tooSmall: boolean;
  firstSeen: number;
  lastSeen: number;
  updates: number;
}

export interface TrackerOptions {
  /** Score half-life in ms. 0 disables smoothing. */
  halfLifeMs: number;
  /** Box position half-life in ms (kept short so boxes follow faces closely). */
  boxHalfLifeMs: number;
  iouThreshold: number;
  maxMissingMs: number;
  /** A new top class must lead the displayed one by this much before the label switches. */
  hysteresis: number;
  maxTracks: number;
}

export const SMOOTHING_PRESETS = {
  off: { label: 'Off', halfLifeMs: 0, help: 'Shows each analysis as-is. Most reactive, most flicker.' },
  responsive: { label: 'Responsive', halfLifeMs: 150, help: 'Light smoothing. Follows quick changes within a fraction of a second.' },
  balanced: { label: 'Balanced', halfLifeMs: 400, help: 'Recommended. Filters most frame-to-frame noise, settles in under a second.' },
  steady: { label: 'Steady', halfLifeMs: 900, help: 'Heavy smoothing. Very stable, but takes 1–2 seconds to follow a change.' },
} as const;

export type SmoothingPreset = keyof typeof SMOOTHING_PRESETS;

export const DEFAULT_TRACKER_OPTIONS: TrackerOptions = {
  halfLifeMs: SMOOTHING_PRESETS.balanced.halfLifeMs,
  boxHalfLifeMs: 60,
  iouThreshold: 0.25,
  maxMissingMs: 700,
  hysteresis: 0.06,
  maxTracks: 4,
};

/** Weight for the new sample given elapsed time and a half-life. */
export function emaAlpha(dtMs: number, halfLifeMs: number): number {
  if (halfLifeMs <= 0) return 1;
  if (dtMs <= 0) return 0;
  return 1 - Math.pow(0.5, dtMs / halfLifeMs);
}

export function iou(a: Rect, b: Rect): number {
  const x0 = Math.max(a.x, b.x);
  const y0 = Math.max(a.y, b.y);
  const x1 = Math.min(a.x + a.w, b.x + b.w);
  const y1 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}

function lerpRect(a: Rect, b: Rect, t: number): Rect {
  return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, w: a.w + (b.w - a.w) * t, h: a.h + (b.h - a.h) * t };
}

export class FaceTracker {
  private tracks: Track[] = [];
  private nextId = 1;
  private lastUpdate: number | null = null;
  options: TrackerOptions;

  constructor(options: Partial<TrackerOptions> = {}) {
    this.options = { ...DEFAULT_TRACKER_OPTIONS, ...options };
  }

  setHalfLife(ms: number): void {
    this.options = { ...this.options, halfLifeMs: Math.max(0, ms) };
  }

  reset(): void {
    this.tracks = [];
    this.nextId = 1;
    this.lastUpdate = null;
  }

  get current(): readonly Track[] {
    return this.tracks;
  }

  update(detections: Detection[], now: number): readonly Track[] {
    const o = this.options;
    const dt = this.lastUpdate === null ? 0 : now - this.lastUpdate;
    this.lastUpdate = now;

    // Greedy matching on IoU, best pairs first.
    const pairs: Array<[number, number, number]> = [];
    this.tracks.forEach((t, ti) =>
      detections.forEach((d, di) => {
        const v = iou(t.box, d.box);
        if (v >= o.iouThreshold) pairs.push([v, ti, di]);
      }),
    );
    pairs.sort((a, b) => b[0] - a[0]);
    const usedT = new Set<number>();
    const usedD = new Set<number>();
    for (const [, ti, di] of pairs) {
      if (usedT.has(ti) || usedD.has(di)) continue;
      usedT.add(ti);
      usedD.add(di);
      this.applyDetection(this.tracks[ti], detections[di], now, dt);
    }

    // New tracks for unmatched detections, largest faces first.
    const fresh = detections
      .map((d, i) => ({ d, i }))
      .filter(({ i }) => !usedD.has(i))
      .sort((a, b) => b.d.box.w * b.d.box.h - a.d.box.w * a.d.box.h);
    for (const { d } of fresh) {
      const scores = d.scores ? Float64Array.from(d.scores) : null;
      this.tracks.push({
        id: this.nextId++,
        box: { ...d.box },
        scores,
        rawScores: d.scores,
        preview: d.preview ?? null,
        displayIndex: scores ? argmax(scores) : -1,
        tooSmall: d.scores === null,
        firstSeen: now,
        lastSeen: now,
        updates: 1,
      });
    }

    this.tracks = this.tracks
      .filter((t) => now - t.lastSeen <= o.maxMissingMs)
      .sort((a, b) => b.box.w * b.box.h - a.box.w * a.box.h)
      .slice(0, o.maxTracks)
      .sort((a, b) => a.id - b.id);
    return this.tracks;
  }

  private applyDetection(t: Track, d: Detection, now: number, dt: number): void {
    const o = this.options;
    t.box = lerpRect(t.box, d.box, emaAlpha(dt, o.boxHalfLifeMs));
    t.lastSeen = now;
    t.updates += 1;
    t.tooSmall = d.scores === null;
    t.rawScores = d.scores;
    t.preview = d.preview ?? null;
    if (!d.scores) return; // keep the last estimate while the face is too small
    if (!t.scores) {
      t.scores = Float64Array.from(d.scores);
    } else {
      const a = emaAlpha(dt, o.halfLifeMs);
      for (let i = 0; i < t.scores.length; i++) t.scores[i] += a * (d.scores[i] - t.scores[i]);
    }
    const top = argmax(t.scores);
    if (t.displayIndex < 0 || o.halfLifeMs === 0 || t.scores[top] - t.scores[t.displayIndex] > o.hysteresis) {
      t.displayIndex = top;
    }
  }
}
