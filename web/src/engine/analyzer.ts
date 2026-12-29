/**
 * One analysis step: detect faces, crop and preprocess each, classify them in a
 * single batch. Pixels stay in memory in this tab; nothing is stored or sent.
 */

import { MIN_FACE_PX, alignToHaar, cropToModelInput, squareCropBox, type Rect } from '../core/preprocess';
import type { Detection } from '../core/tracker';
import type { Classifier } from './classifier';
import type { Detector, FaceBox } from './detector';

export interface AnalyzerOptions {
  /** Crop side = Haar-aligned box side x cropScale (1 = same framing as the original Haar pipeline). */
  cropScale: number;
  maxFaces: number;
}

export interface AnalysisResult {
  detections: Array<Detection & { crop: Rect | null; confidence: number }>;
  detectMs: number;
  classifyMs: number;
}

export type Source = { kind: 'video'; el: HTMLVideoElement } | { kind: 'image'; bitmap: ImageBitmap };

export class Analyzer {
  private canvas = document.createElement('canvas');
  private ctx: CanvasRenderingContext2D;

  constructor(
    private readonly detector: Detector,
    private readonly classifier: Classifier,
    public options: AnalyzerOptions,
  ) {
    const ctx = this.canvas.getContext('2d', { willReadFrequently: true, alpha: false });
    if (!ctx) throw new Error('2D canvas is not available');
    this.ctx = ctx;
  }

  async analyze(source: Source, now: number): Promise<AnalysisResult> {
    const t0 = performance.now();
    const w = source.kind === 'video' ? source.el.videoWidth : source.bitmap.width;
    const h = source.kind === 'video' ? source.el.videoHeight : source.bitmap.height;
    if (!w || !h) return { detections: [], detectMs: 0, classifyMs: 0 };

    // Draw the frame first so detection and cropping see exactly the same pixels.
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    this.ctx.drawImage(source.kind === 'video' ? source.el : source.bitmap, 0, 0, w, h);

    let faces: FaceBox[] =
      source.kind === 'video' ? await this.detector.detectVideo(source.el, now) : await this.detector.detectImageTiled(this.canvas);
    const t1 = performance.now();

    faces = faces.sort((a, b) => b.w * b.h - a.w * a.h).slice(0, this.options.maxFaces);
    const { height: ih, width: iw, scale, offset } = this.classifier.contract.input;
    const per = ih * iw;
    const crops = faces.map((f) => squareCropBox(alignToHaar(f), w, h, this.options.cropScale));
    const usable = crops.map((c) => !!c && c.w >= MIN_FACE_PX && c.h >= MIN_FACE_PX);
    const n = usable.filter(Boolean).length;
    const batch = new Float32Array(n * per);
    let slot = 0;
    const slotOf: number[] = [];
    crops.forEach((c, i) => {
      if (!usable[i] || !c) {
        slotOf.push(-1);
        return;
      }
      const img = this.ctx.getImageData(c.x, c.y, c.w, c.h);
      cropToModelInput(img.data, c.w, c.h, iw, ih, scale, offset, batch.subarray(slot * per, (slot + 1) * per));
      slotOf.push(slot++);
    });

    const scores = await this.classifier.run(batch, n);
    const t2 = performance.now();

    return {
      detections: faces.map((f, i) => ({
        box: { x: f.x, y: f.y, w: f.w, h: f.h },
        crop: crops[i],
        confidence: f.confidence,
        scores: slotOf[i] >= 0 ? scores[slotOf[i]] : null,
        preview: slotOf[i] >= 0 ? batch.slice(slotOf[i] * per, (slotOf[i] + 1) * per) : null,
      })),
      detectMs: t1 - t0,
      classifyMs: t2 - t1,
    };
  }

  /** Release the copy of the last frame. */
  clear(): void {
    this.canvas.width = 1;
    this.canvas.height = 1;
  }
}
