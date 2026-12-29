/** Face detection with MediaPipe's BlazeFace (short range), served from this origin. */

import { FaceDetector, FilesetResolver } from '@mediapipe/tasks-vision';
import type { Rect } from '../core/preprocess';
import { makeTiles, nonMaxSuppression } from '../core/tiling';

const WASM_BASE = `${import.meta.env.BASE_URL}vendor/mediapipe/wasm`;
const MODEL_URL = `${import.meta.env.BASE_URL}vendor/mediapipe/blaze_face_short_range.tflite`;

const TILE_MIN_CONFIDENCE = 0.75;

export interface FaceBox extends Rect {
  confidence: number;
}

type Mode = 'IMAGE' | 'VIDEO';

export class Detector {
  private constructor(
    private readonly detector: FaceDetector,
    private mode: Mode,
  ) {}

  private lastTs = 0;

  static async create(minConfidence = 0.6): Promise<Detector> {
    const fileset = await FilesetResolver.forVisionTasks(WASM_BASE);
    const make = (delegate: 'GPU' | 'CPU') =>
      FaceDetector.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODEL_URL, delegate },
        runningMode: 'VIDEO',
        minDetectionConfidence: minConfidence,
      });
    let detector: FaceDetector;
    try {
      detector = await make('GPU');
    } catch (gpuError) {
      console.info('[detector] GPU delegate unavailable, using CPU', gpuError);
      detector = await make('CPU');
    }
    return new Detector(detector, 'VIDEO');
  }

  private async useMode(mode: Mode): Promise<void> {
    if (this.mode !== mode) {
      await this.detector.setOptions({ runningMode: mode });
      this.mode = mode;
    }
  }

  private toBoxes(result: { detections: Array<{ boundingBox?: { originX: number; originY: number; width: number; height: number }; categories: Array<{ score: number }> }> }): FaceBox[] {
    return result.detections
      .filter((d) => d.boundingBox)
      .map((d) => ({
        x: d.boundingBox!.originX,
        y: d.boundingBox!.originY,
        w: d.boundingBox!.width,
        h: d.boundingBox!.height,
        confidence: d.categories[0]?.score ?? 0,
      }));
  }

  /** Detect faces in a playing video. Timestamps must increase, so they are forced to. */
  async detectVideo(video: HTMLVideoElement, now: number): Promise<FaceBox[]> {
    await this.useMode('VIDEO');
    const ts = Math.max(now, this.lastTs + 1);
    this.lastTs = ts;
    return this.toBoxes(this.detector.detectForVideo(video, ts));
  }

  async detectImage(image: ImageBitmap | HTMLCanvasElement): Promise<FaceBox[]> {
    await this.useMode('IMAGE');
    return this.toBoxes(this.detector.detect(image));
  }

  /**
   * Whole image plus overlapping tiles, merged with NMS, so smaller faces in
   * wider photos are found too (see core/tiling.ts). Only used for still photos.
   */
  async detectImageTiled(image: HTMLCanvasElement): Promise<FaceBox[]> {
    const all: FaceBox[] = await this.detectImage(image);
    const tiles = makeTiles(image.width, image.height);
    if (tiles.length > 1) {
      const tile = document.createElement('canvas');
      const ctx = tile.getContext('2d');
      if (ctx) {
        for (const t of tiles) {
          tile.width = t.w;
          tile.height = t.h;
          ctx.drawImage(image, t.x, t.y, t.w, t.h, 0, 0, t.w, t.h);
          for (const b of await this.detectImage(tile)) {
            // Tiles add many more chances for a false hit, so require more confidence there.
            if (b.confidence >= TILE_MIN_CONFIDENCE) all.push({ ...b, x: b.x + t.x, y: b.y + t.y });
          }
        }
        tile.width = tile.height = 1;
      }
    }
    return nonMaxSuppression(all);
  }

  close(): void {
    this.detector.close();
  }
}
