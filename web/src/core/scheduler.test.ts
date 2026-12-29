import { describe, expect, it, vi } from 'vitest';
import { AnalysisScheduler } from './scheduler';

function deferred<T>() {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

const flush = () => new Promise((r) => setTimeout(r, 0));

describe('AnalysisScheduler', () => {
  it('throttles to the interval', () => {
    const run = vi.fn(() => Promise.resolve(1));
    const s = new AnalysisScheduler(run, () => {}, () => {}, 100);
    expect(s.tick(0)).toBe(true);
    expect(s.tick(50)).toBe(false);
    expect(run).toHaveBeenCalledTimes(1);
  });

  it('never runs two analyses at once, and does not queue skipped ticks', async () => {
    const d = deferred<number>();
    const run = vi.fn(() => d.promise);
    const onResult = vi.fn();
    const s = new AnalysisScheduler(run, onResult, () => {}, 10);
    s.tick(0);
    expect(s.tick(100)).toBe(false);
    expect(s.tick(200)).toBe(false);
    expect(run).toHaveBeenCalledTimes(1);
    expect(s.stats().skippedBusy).toBe(2);
    d.resolve(7);
    await flush();
    expect(onResult).toHaveBeenCalledWith(7, 0);
    expect(s.tick(300)).toBe(true);
    expect(run).toHaveBeenCalledTimes(2);
  });

  it('does not run while paused', () => {
    const run = vi.fn(() => Promise.resolve(1));
    const s = new AnalysisScheduler(run, () => {}, () => {}, 10);
    expect(s.tick(0, true)).toBe(false);
    expect(run).not.toHaveBeenCalled();
  });

  it('drops results that finish after cancel, but stays busy until they finish', async () => {
    const d = deferred<number>();
    const onResult = vi.fn();
    const s = new AnalysisScheduler(() => d.promise, onResult, () => {}, 10);
    s.tick(0);
    s.cancel();
    expect(s.busy).toBe(true);
    expect(s.tick(100)).toBe(false); // the model is still in use
    d.resolve(1);
    await flush();
    expect(onResult).not.toHaveBeenCalled();
    expect(s.busy).toBe(false);
  });

  it('reports errors from the current run only', async () => {
    const d1 = deferred<number>();
    const onError = vi.fn();
    const s = new AnalysisScheduler(() => d1.promise, () => {}, onError, 10);
    s.tick(0);
    s.cancel();
    d1.reject(new Error('stale'));
    await flush();
    expect(onError).not.toHaveBeenCalled();

    const s2 = new AnalysisScheduler(() => Promise.reject(new Error('boom')), () => {}, onError, 10);
    s2.tick(0);
    await flush();
    expect(onError).toHaveBeenCalledTimes(1);
    expect(s2.busy).toBe(false);
  });
});
