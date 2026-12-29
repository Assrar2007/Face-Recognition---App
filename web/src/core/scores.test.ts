import { describe, expect, it } from 'vitest';
import { explainSummary } from '../ui/panel';
import { argmax, summarize, validateScores } from './scores';

const LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral'];
const T = { minTopScore: 0.45, minMargin: 0.15 };

function vec(top: number, topScore: number, second = -1, secondScore = 0): number[] {
  const others = LABELS.map((_, i) => i).filter((i) => i !== top && i !== second);
  const rest = (1 - topScore - secondScore) / others.length;
  const v = LABELS.map(() => rest);
  v[top] = topScore;
  if (second >= 0) v[second] = secondScore;
  return v;
}

describe('summarize', () => {
  it('reports a clear leader', () => {
    const s = summarize(vec(3, 0.9), LABELS, T);
    expect(s.label).toBe('Happy');
    expect(s.uncertain).toBe(false);
    expect(s.reason).toBeNull();
    expect(explainSummary(s, T)).toMatch(/Happy leads/);
  });

  it('flags a low top score', () => {
    const s = summarize(vec(6, 0.4), LABELS, T);
    expect(s.uncertain).toBe(true);
    expect(s.reason).toBe('low_top');
    expect(explainSummary(s, T)).toMatch(/no category scores above 45/);
  });

  it('flags a close runner-up', () => {
    const s = summarize(vec(4, 0.5, 6, 0.4), LABELS, T);
    expect(s.runnerUp).toBe('Neutral');
    expect(s.margin).toBeCloseTo(0.1);
    expect(s.reason).toBe('close_runner_up');
    expect(explainSummary(s, T)).toMatch(/Sad and Neutral are close/);
  });

  it('honours a display index from hysteresis (negative margin => uncertain)', () => {
    const s = summarize(vec(3, 0.5, 6, 0.46), LABELS, T, 6);
    expect(s.label).toBe('Neutral');
    expect(s.runnerUp).toBe('Happy');
    expect(s.margin).toBeLessThan(0);
    expect(s.uncertain).toBe(true);
  });

  it('breaks ties towards the lower index, like numpy argmax', () => {
    expect(argmax([0.2, 0.3, 0.3, 0.2])).toBe(1);
  });
});

describe('validateScores', () => {
  it('accepts softmax output', () => {
    expect(() => validateScores(vec(0, 0.7), 7)).not.toThrow();
  });
  it.each([
    [[0.5, 0.5], /expected 7/],
    [[NaN, 0, 0, 0, 0, 0, 1], /NaN/],
    [[-0.5, 1.5, 0, 0, 0, 0, 0], /negative/],
    [[1, 1, 1, 1, 1, 1, 1], /sum/],
  ])('rejects %j', (v, msg) => {
    expect(() => validateScores(v, 7)).toThrow(msg);
  });
});
