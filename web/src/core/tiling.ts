/**
 * Tiled detection for still photos. The bundled BlazeFace model is the
 * "short range" variant, built for faces that fill a good part of the frame
 * (selfie / webcam distance). In wide or group photos faces are too small for
 * it, so photos are also scanned in overlapping square tiles and the results
 * merged with non-maximum suppression.
 */

import type { Rect } from './preprocess';
import { iou } from './tracker';

export interface ScoredBox extends Rect {
  confidence: number;
}

/** Square tiles at two scales (short side, and half the short side), 50% overlap. */
export function makeTiles(width: number, height: number, minTile = 192): Rect[] {
  const tiles: Rect[] = [];
  const short = Math.min(width, height);
  const seen = new Set<string>();
  for (const side of [short, Math.round(short / 2)]) {
    if (side < minTile) continue;
    const step = Math.max(1, Math.round(side / 2));
    const xs = positions(width, side, step);
    const ys = positions(height, side, step);
    for (const y of ys)
      for (const x of xs) {
        const key = `${x},${y},${side}`;
        if (!seen.has(key)) {
          seen.add(key);
          tiles.push({ x, y, w: side, h: side });
        }
      }
  }
  return tiles;
}

function positions(length: number, side: number, step: number): number[] {
  if (side >= length) return [0];
  const out: number[] = [];
  for (let p = 0; p + side < length; p += step) out.push(p);
  out.push(length - side); // last tile flush with the edge
  return [...new Set(out)];
}

/** Greedy non-maximum suppression; nested boxes (one mostly inside the other) count as duplicates. */
export function nonMaxSuppression<T extends ScoredBox>(boxes: T[], iouThreshold = 0.3): T[] {
  const sorted = [...boxes].sort((a, b) => b.confidence - a.confidence);
  const kept: T[] = [];
  for (const b of sorted) {
    const clash = kept.some((k) => iou(k, b) > iouThreshold || Math.max(containment(b, k), containment(k, b)) > 0.7);
    if (!clash) kept.push(b);
  }
  return kept;
}

/** Fraction of `a` that lies inside `b`. */
function containment(a: Rect, b: Rect): number {
  const x0 = Math.max(a.x, b.x);
  const y0 = Math.max(a.y, b.y);
  const x1 = Math.min(a.x + a.w, b.x + b.w);
  const y1 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
  return a.w * a.h > 0 ? inter / (a.w * a.h) : 0;
}
