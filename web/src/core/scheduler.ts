/**
 * Throttles analysis to a target rate with at most one analysis in flight.
 * Calls `tick(now)` on every animation frame; a slow device simply analyses
 * less often instead of queueing work. Results from an analysis that started
 * before `cancel()` are dropped, so a stopped session can't be repainted.
 */

export interface SchedulerStats {
  /** Analyses completed per second, over a short window. */
  rate: number;
  /** Duration of the last analysis in ms. */
  lastMs: number;
  /** Ticks skipped because an analysis was still running. */
  skippedBusy: number;
}

export class AnalysisScheduler<T> {
  private inFlight = false;
  private generation = 0;
  private lastStart = -Infinity;
  private completions: number[] = [];
  private skippedBusy = 0;
  private lastMs = 0;

  constructor(
    private readonly run: (now: number) => Promise<T>,
    private readonly onResult: (result: T, startedAt: number) => void,
    private readonly onError: (error: unknown) => void,
    public intervalMs: number,
  ) {}

  get busy(): boolean {
    return this.inFlight;
  }

  /** Returns true when an analysis was started on this tick. */
  tick(now: number, paused = false): boolean {
    if (paused || now - this.lastStart < this.intervalMs) return false;
    if (this.inFlight) {
      this.skippedBusy++;
      return false;
    }
    this.inFlight = true;
    this.lastStart = now;
    const gen = this.generation;
    const started = performance.now();
    this.run(now)
      .then((result) => {
        if (gen !== this.generation) return;
        const end = performance.now();
        this.lastMs = end - started;
        this.completions.push(end);
        while (this.completions.length && end - this.completions[0] > 2000) this.completions.shift();
        this.onResult(result, now);
      })
      .catch((err) => {
        if (gen === this.generation) this.onError(err);
      })
      .finally(() => {
        // Always clear, even for a cancelled run: the model is free again only now,
        // which keeps two inferences from ever overlapping.
        this.inFlight = false;
      });
    return true;
  }

  /** Drop the running analysis's result (it still finishes) and reset timing. */
  cancel(): void {
    this.generation++;
    this.lastStart = -Infinity;
    this.completions = [];
    this.skippedBusy = 0;
  }

  stats(now = performance.now()): SchedulerStats {
    const recent = this.completions.filter((t) => now - t <= 2000);
    const span = recent.length > 1 ? (recent[recent.length - 1] - recent[0]) / 1000 : 0;
    return { rate: span > 0 ? (recent.length - 1) / span : 0, lastMs: this.lastMs, skippedBusy: this.skippedBusy };
  }
}
