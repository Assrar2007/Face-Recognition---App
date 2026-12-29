/**
 * Browser port of emotion_app/preprocess.py. Must stay numerically aligned with
 * OpenCV: grayscale uses cv::cvtColor's 15-bit fixed-point BT.601 weights, and resizing is
 * area averaging (cv::INTER_AREA) with the result rounded to uint8 before scaling.
 * `preprocess.test.ts` checks this against outputs recorded from OpenCV.
 */

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** Faces smaller than the model input would need upscaling; we report them as too small. */
export const MIN_FACE_PX = 48;

/**
 * BlazeFace boxes sit lower on the face than the OpenCV Haar boxes the original
 * main.py used (and that FER-style training crops resemble). Measured on a
 * public-domain test portrait: Haar [176, 66, 95, 95] vs BlazeFace [173, 73, 101, 101],
 * i.e. the BlazeFace centre is ~0.1 x height lower and the box ~6% larger. This
 * shifts and shrinks a BlazeFace box to approximate the Haar framing. It is a
 * single-photo calibration, so treat it as approximate; the crop-padding setting
 * lets users adjust it further.
 */
export const HAAR_ALIGN = { dy: -0.1, size: 0.94 } as const;

export function alignToHaar(det: Rect): Rect {
  const side = Math.max(det.w, det.h) * HAAR_ALIGN.size;
  const cx = det.x + det.w / 2;
  const cy = det.y + det.h / 2 + HAAR_ALIGN.dy * det.h;
  return { x: cx - side / 2, y: cy - side / 2, w: side, h: side };
}

/** Square box centred on a detection, side = max(w, h) * scale, clamped to the image. */
export function squareCropBox(det: Rect, imgW: number, imgH: number, scale = 1): Rect | null {
  if (imgW <= 0 || imgH <= 0 || det.w <= 0 || det.h <= 0 || scale <= 0) return null;
  const side = Math.max(det.w, det.h) * scale;
  const cx = det.x + det.w / 2;
  const cy = det.y + det.h / 2;
  const x0 = Math.max(0, Math.round(cx - side / 2));
  const y0 = Math.max(0, Math.round(cy - side / 2));
  const x1 = Math.min(imgW, Math.round(cx + side / 2));
  const y1 = Math.min(imgH, Math.round(cy + side / 2));
  if (x1 - x0 <= 0 || y1 - y0 <= 0) return null;
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
}

// OpenCV's fixed-point coefficients for RGB->gray (15-bit; verified bit-exact against
// cv2.cvtColor in OpenCV 4.14 and 5.1): R 9798, G 19235, B 3735.
const R_W = 9798;
const G_W = 19235;
const B_W = 3735;
const SHIFT = 15;
const HALF = 1 << (SHIFT - 1);

/** RGBA bytes (as from getImageData) -> uint8 grayscale, identical to cv2.cvtColor. */
export function rgbaToGray(rgba: Uint8ClampedArray | Uint8Array, width: number, height: number): Uint8Array {
  const n = width * height;
  if (rgba.length < n * 4) throw new RangeError('RGBA buffer is smaller than width * height * 4');
  const out = new Uint8Array(n);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    out[i] = (rgba[j] * R_W + rgba[j + 1] * G_W + rgba[j + 2] * B_W + HALF) >> SHIFT;
  }
  return out;
}

/** Per-axis area-resampling weights: for each output index, the source indices and coverage. */
function areaTable(srcLen: number, dstLen: number): { idx: Int32Array; w: Float64Array; start: Int32Array } {
  const scale = srcLen / dstLen;
  const idx: number[] = [];
  const w: number[] = [];
  const start = new Int32Array(dstLen + 1);
  for (let d = 0; d < dstLen; d++) {
    start[d] = idx.length;
    const f0 = d * scale;
    const f1 = f0 + scale;
    const s0 = Math.floor(f0);
    const s1 = Math.min(srcLen, Math.ceil(f1 - 1e-9));
    for (let s = s0; s < s1; s++) {
      const cover = Math.min(f1, s + 1) - Math.max(f0, s);
      if (cover > 1e-9) {
        idx.push(s);
        w.push(cover / scale);
      }
    }
  }
  start[dstLen] = idx.length;
  return { idx: Int32Array.from(idx), w: Float64Array.from(w), start };
}

/**
 * Downscale a grayscale image with area averaging. Output is rounded to uint8,
 * matching cv2.resize(..., INTER_AREA) on uint8 input. Upscaling is not supported:
 * callers must reject crops smaller than the target (see MIN_FACE_PX).
 */
export function resizeAreaGray(gray: Uint8Array, srcW: number, srcH: number, dstW: number, dstH: number): Uint8Array {
  if (srcW < dstW || srcH < dstH) throw new RangeError(`cannot upscale ${srcW}x${srcH} to ${dstW}x${dstH}`);
  const out = new Uint8Array(dstW * dstH);
  if (srcW === dstW && srcH === dstH) {
    out.set(gray.subarray(0, dstW * dstH));
    return out;
  }
  const xt = areaTable(srcW, dstW);
  const yt = areaTable(srcH, dstH);
  const row = new Float64Array(dstW);
  for (let dy = 0; dy < dstH; dy++) {
    row.fill(0);
    for (let k = yt.start[dy]; k < yt.start[dy + 1]; k++) {
      const sy = yt.idx[k];
      const wy = yt.w[k];
      const base = sy * srcW;
      for (let dx = 0; dx < dstW; dx++) {
        let acc = 0;
        for (let m = xt.start[dx]; m < xt.start[dx + 1]; m++) acc += gray[base + xt.idx[m]] * xt.w[m];
        row[dx] += acc * wy;
      }
    }
    for (let dx = 0; dx < dstW; dx++) out[dy * dstW + dx] = Math.min(255, Math.max(0, Math.round(row[dx])));
  }
  return out;
}

/**
 * Full crop -> model input: RGBA crop pixels -> gray -> area resize -> x * scale + offset.
 * Writes into `target` (length dstW * dstH) so a batch can share one Float32Array.
 */
export function cropToModelInput(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  dstW: number,
  dstH: number,
  scale: number,
  offset: number,
  target: Float32Array,
): void {
  const gray = rgbaToGray(rgba, width, height);
  const small = resizeAreaGray(gray, width, height, dstW, dstH);
  for (let i = 0; i < small.length; i++) target[i] = small[i] * scale + offset;
}
