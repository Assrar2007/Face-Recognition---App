/** Score summaries shown in the UI. Mirrors emotion_app/postprocess.py. */

export interface Thresholds {
  minTopScore: number;
  minMargin: number;
}

export interface ScoreSummary {
  index: number;
  label: string;
  topScore: number;
  runnerUpIndex: number;
  runnerUp: string;
  margin: number;
  uncertain: boolean;
  reason: 'low_top' | 'close_runner_up' | null;
}

export function validateScores(scores: ArrayLike<number>, numClasses: number, tol = 1e-2): void {
  if (scores.length !== numClasses) throw new RangeError(`expected ${numClasses} scores, got ${scores.length}`);
  let sum = 0;
  for (let i = 0; i < scores.length; i++) {
    const v = scores[i];
    if (!Number.isFinite(v)) throw new RangeError('scores contain NaN or infinity');
    if (v < -1e-3) throw new RangeError('scores contain negative values');
    sum += v;
  }
  if (Math.abs(sum - 1) > tol) throw new RangeError(`scores sum to ${sum.toFixed(4)}, expected 1`);
}

export function argmax(v: ArrayLike<number>): number {
  let best = 0;
  for (let i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
  return best;
}

/**
 * Summarise scores. `displayIndex` lets the tracker keep a label for a little
 * longer (hysteresis); the margin is then measured against the best other class,
 * so it can be negative and the result is then always flagged uncertain.
 */
export function summarize(
  scores: ArrayLike<number>,
  labels: readonly string[],
  t: Thresholds,
  displayIndex?: number,
): ScoreSummary {
  const index = displayIndex ?? argmax(scores);
  let runnerUpIndex = -1;
  for (let i = 0; i < scores.length; i++) {
    if (i !== index && (runnerUpIndex < 0 || scores[i] > scores[runnerUpIndex])) runnerUpIndex = i;
  }
  const topScore = scores[index];
  const margin = topScore - scores[runnerUpIndex];
  const reason = topScore < t.minTopScore ? 'low_top' : margin < t.minMargin ? 'close_runner_up' : null;
  return {
    index,
    label: labels[index],
    topScore,
    runnerUpIndex,
    runnerUp: labels[runnerUpIndex],
    margin,
    uncertain: reason !== null,
    reason,
  };
}

/** Score out of 100. Never shows a flat 100, which would read as certainty. */
export const formatScore = (v: number): string => {
  const n = Math.round(v * 100);
  return n >= 100 ? '>99' : String(n);
};
