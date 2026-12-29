/** Draws face boxes and labels over the video/photo. Boxes ease towards the tracked position. */

import { alignToHaar, squareCropBox, type Rect } from '../core/preprocess';
import { formatScore, summarize, type Thresholds } from '../core/scores';
import { emaAlpha, type Track } from '../core/tracker';

export interface OverlayOptions {
  mirror: boolean;
  showCrop: boolean;
  cropScale: number;
  reducedMotion: boolean;
}

interface Palette {
  accent: string;
  accentInk: string;
  warn: string;
  muted: string;
}

function readPalette(el: Element): Palette {
  const s = getComputedStyle(el);
  const v = (name: string, fallback: string) => s.getPropertyValue(name).trim() || fallback;
  return { accent: v('--accent', '#8fa8ff'), accentInk: v('--accent-ink', '#0d1020'), warn: v('--warn', '#f3c066'), muted: v('--muted', '#8b95a3') };
}

export class Overlay {
  private ctx: CanvasRenderingContext2D;
  private shown = new Map<number, Rect>();
  private lastFrame = 0;
  private palette: Palette;

  constructor(private readonly canvas: HTMLCanvasElement) {
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('2D canvas is not available');
    this.ctx = ctx;
    this.palette = readPalette(canvas);
    matchMedia('(prefers-color-scheme: light)').addEventListener('change', () => (this.palette = readPalette(canvas)));
  }

  clear(): void {
    this.shown.clear();
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  draw(
    tracks: readonly Track[],
    mediaW: number,
    mediaH: number,
    labels: readonly string[],
    thresholds: Thresholds,
    opts: OverlayOptions,
    now: number,
  ): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.round(this.canvas.clientWidth * dpr);
    const ch = Math.round(this.canvas.clientHeight * dpr);
    if (this.canvas.width !== cw || this.canvas.height !== ch) {
      this.canvas.width = cw;
      this.canvas.height = ch;
    }
    const ctx = this.ctx;
    ctx.clearRect(0, 0, cw, ch);
    if (!mediaW || !mediaH) return;

    // object-fit: contain mapping from media pixels to canvas pixels
    const scale = Math.min(cw / mediaW, ch / mediaH);
    const ox = (cw - mediaW * scale) / 2;
    const oy = (ch - mediaH * scale) / 2;
    const map = (r: Rect): Rect => ({
      x: ox + (opts.mirror ? mediaW - r.x - r.w : r.x) * scale,
      y: oy + r.y * scale,
      w: r.w * scale,
      h: r.h * scale,
    });

    const dt = this.lastFrame ? now - this.lastFrame : 0;
    this.lastFrame = now;
    const a = opts.reducedMotion ? 1 : emaAlpha(dt, 45);
    const alive = new Set<number>();

    for (const t of tracks) {
      alive.add(t.id);
      const prev = this.shown.get(t.id);
      const box: Rect = prev
        ? { x: prev.x + (t.box.x - prev.x) * a, y: prev.y + (t.box.y - prev.y) * a, w: prev.w + (t.box.w - prev.w) * a, h: prev.h + (t.box.h - prev.h) * a }
        : { ...t.box };
      this.shown.set(t.id, box);

      const r = map(box);
      const summary = t.scores ? summarize(t.scores, labels, thresholds, t.displayIndex) : null;
      const color = !summary ? this.palette.muted : summary.uncertain ? this.palette.warn : this.palette.accent;

      if (opts.showCrop) {
        const crop = squareCropBox(alignToHaar(box), mediaW, mediaH, opts.cropScale);
        if (crop) {
          const c = map(crop);
          ctx.save();
          ctx.setLineDash([6 * dpr, 5 * dpr]);
          ctx.lineWidth = 1.25 * dpr;
          ctx.strokeStyle = 'rgba(255,255,255,0.75)';
          ctx.strokeRect(c.x, c.y, c.w, c.h);
          ctx.restore();
        }
      }

      this.corners(r, color, dpr);

      let text = `Face ${t.id}`;
      if (t.tooSmall && !summary) text += ' · too small';
      else if (summary) text += ` · ${summary.label}${summary.uncertain ? '?' : ''} ${formatScore(summary.topScore)}`;
      this.tag(text, r, color, dpr, ch);
    }

    for (const id of [...this.shown.keys()]) if (!alive.has(id)) this.shown.delete(id);
  }

  private corners(r: Rect, color: string, dpr: number): void {
    const ctx = this.ctx;
    const len = Math.max(10 * dpr, Math.min(r.w, r.h) * 0.22);
    const rad = Math.min(10 * dpr, len / 2);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 3 * dpr;
    ctx.lineCap = 'round';
    ctx.shadowColor = 'rgba(0,0,0,0.45)';
    ctx.shadowBlur = 6 * dpr;
    const { x, y, w, h } = r;
    ctx.beginPath();
    // top-left
    ctx.moveTo(x, y + len); ctx.lineTo(x, y + rad); ctx.arcTo(x, y, x + rad, y, rad); ctx.lineTo(x + len, y);
    // top-right
    ctx.moveTo(x + w - len, y); ctx.lineTo(x + w - rad, y); ctx.arcTo(x + w, y, x + w, y + rad, rad); ctx.lineTo(x + w, y + len);
    // bottom-right
    ctx.moveTo(x + w, y + h - len); ctx.lineTo(x + w, y + h - rad); ctx.arcTo(x + w, y + h, x + w - rad, y + h, rad); ctx.lineTo(x + w - len, y + h);
    // bottom-left
    ctx.moveTo(x + len, y + h); ctx.lineTo(x + rad, y + h); ctx.arcTo(x, y + h, x, y + h - rad, rad); ctx.lineTo(x, y + h - len);
    ctx.stroke();
    ctx.restore();
    // faint full outline for readability
    ctx.save();
    ctx.strokeStyle = color;
    ctx.globalAlpha = 0.28;
    ctx.lineWidth = 1 * dpr;
    ctx.strokeRect(x, y, w, h);
    ctx.restore();
  }

  private tag(text: string, r: Rect, color: string, dpr: number, canvasH: number): void {
    const ctx = this.ctx;
    const fs = 13 * dpr;
    ctx.save();
    ctx.font = `600 ${fs}px "Segoe UI", system-ui, sans-serif`;
    const padX = 8 * dpr;
    const h = fs + 10 * dpr;
    const w = ctx.measureText(text).width + padX * 2;
    let y = r.y - h - 6 * dpr;
    if (y < 4 * dpr) y = Math.min(r.y + r.h + 6 * dpr, canvasH - h - 4 * dpr);
    const x = Math.max(4 * dpr, Math.min(r.x, this.canvas.width - w - 4 * dpr));
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 7 * dpr);
    ctx.fill();
    ctx.fillStyle = '#0b0d12';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, x + padX, y + h / 2 + 0.5 * dpr);
    ctx.restore();
  }
}
