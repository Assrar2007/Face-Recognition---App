/** The results panel: one card per tracked face with the full score distribution. */

import { formatScore, summarize, type ScoreSummary, type Thresholds } from '../core/scores';
import type { Track } from '../core/tracker';

interface CardRefs {
  root: HTMLElement;
  badge: HTMLElement;
  label: HTMLElement;
  score: HTMLElement;
  explain: HTMLElement;
  rows: Array<{ row: HTMLElement; fill: HTMLElement; val: HTMLElement }>;
  preview: HTMLCanvasElement;
  previewCtx: CanvasRenderingContext2D;
  previewImg: ImageData;
}

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

export function explainSummary(s: ScoreSummary, thresholds: Thresholds): string {
  if (s.reason === 'low_top') {
    return `Low certainty: no category scores above ${Math.round(thresholds.minTopScore * 100)}. Treat this as a weak guess.`;
  }
  if (s.reason === 'close_runner_up') {
    return `Low certainty: ${s.label} and ${s.runnerUp} are close (${Math.round(s.margin * 100)} points apart).`;
  }
  return `${s.label} leads ${s.runnerUp} by ${Math.round(s.margin * 100)} points.`;
}

export class ResultsPanel {
  private cards = new Map<number, CardRefs>();

  constructor(
    private readonly container: HTMLElement,
    private readonly empty: HTMLElement,
    private readonly emptyText: HTMLElement,
  ) {}

  setEmptyMessage(text: string): void {
    this.emptyText.textContent = text;
  }

  clear(message?: string): void {
    this.cards.forEach((c) => c.root.remove());
    this.cards.clear();
    this.empty.hidden = false;
    if (message) this.setEmptyMessage(message);
  }

  private build(id: number, labels: readonly string[]): CardRefs {
    const root = el('article', 'face-card');
    root.setAttribute('aria-label', `Face ${id}`);
    const top = el('div', 'face-top');
    top.append(el('span', 'face-chip', `Face ${id}`));
    const badge = el('span', 'badge');
    top.append(badge);

    const headline = el('div', 'headline');
    const label = el('span', 'headline-label');
    const score = el('span', 'headline-score');
    headline.append(label, score);
    const explain = el('p', 'explain');

    const body = el('div', 'face-body');
    const list = el('ol', 'bars');
    list.setAttribute('aria-label', 'Model scores for each category, out of 100');
    const rows = labels.map((name) => {
      const row = el('li', 'bar-row');
      const track = el('span', 'bar-track');
      track.setAttribute('aria-hidden', 'true');
      const fill = el('span', 'bar-fill');
      track.append(fill);
      const val = el('span', 'bar-val', '–');
      row.append(el('span', 'bar-name', name), track, val);
      list.append(row);
      return { row, fill, val };
    });

    const figure = el('figure', 'model-input');
    const preview = el('canvas');
    preview.width = 48;
    preview.height = 48;
    preview.setAttribute('role', 'img');
    preview.setAttribute('aria-label', 'The 48 by 48 grayscale image the model reads for this face');
    const cap = el('span', undefined, 'Model input');
    figure.append(preview, cap);
    body.append(list, figure);

    root.append(top, headline, explain, body);
    this.container.append(root);
    const previewCtx = preview.getContext('2d')!;
    return { root, badge, label, score, explain, rows, preview, previewCtx, previewImg: previewCtx.createImageData(48, 48) };
  }

  update(tracks: readonly Track[], labels: readonly string[], thresholds: Thresholds): void {
    const alive = new Set(tracks.map((t) => t.id));
    for (const [id, c] of this.cards) {
      if (!alive.has(id)) {
        c.root.remove();
        this.cards.delete(id);
      }
    }
    this.empty.hidden = tracks.length > 0;

    for (const t of tracks) {
      let c = this.cards.get(t.id);
      if (!c) {
        c = this.build(t.id, labels);
        this.cards.set(t.id, c);
      }
      if (!t.scores) {
        c.root.classList.remove('is-uncertain');
        c.badge.className = 'badge small';
        c.badge.textContent = 'Too small';
        c.label.textContent = 'No estimate';
        c.label.classList.add('is-uncertain');
        c.score.textContent = '';
        c.explain.textContent = 'This face is too small to analyse. Move closer or use a higher resolution.';
        c.rows.forEach((r) => {
          r.fill.style.transform = 'scaleX(0)';
          r.val.textContent = '–';
          r.row.classList.remove('is-top', 'is-runner');
        });
        continue;
      }
      const s = summarize(t.scores, labels, thresholds, t.displayIndex);
      c.root.classList.toggle('is-uncertain', s.uncertain);
      c.badge.className = `badge ${s.uncertain ? 'uncertain' : 'clear'}`;
      c.badge.textContent = s.uncertain ? 'Low certainty' : 'Clearer lead';
      c.label.textContent = s.label;
      c.label.classList.toggle('is-uncertain', s.uncertain);
      c.score.replaceChildren('score ', Object.assign(el('b'), { textContent: formatScore(s.topScore) }), ' / 100');
      c.explain.textContent = t.tooSmall ? 'Face is now too small; showing the last estimate.' : explainSummary(s, thresholds);
      c.rows.forEach((r, i) => {
        const v = t.scores![i];
        r.fill.style.transform = `scaleX(${Math.max(0, Math.min(1, v)).toFixed(4)})`;
        r.val.textContent = formatScore(v);
        r.row.classList.toggle('is-top', i === s.index);
        r.row.classList.toggle('is-runner', i === s.runnerUpIndex);
      });
      if (t.preview) {
        const d = c.previewImg.data;
        for (let i = 0; i < t.preview.length; i++) {
          const g = Math.max(0, Math.min(255, Math.round(t.preview[i] * 255)));
          d[i * 4] = d[i * 4 + 1] = d[i * 4 + 2] = g;
          d[i * 4 + 3] = 255;
        }
        c.previewCtx.putImageData(c.previewImg, 0, 0);
      }
    }
  }
}
