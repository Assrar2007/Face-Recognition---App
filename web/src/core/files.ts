/** Validation for local file analysis. Files are read in the browser and never uploaded. */

export const IMAGE_TYPES = ['image/jpeg', 'image/png', 'image/webp', 'image/bmp'] as const;
export const VIDEO_TYPES = ['video/mp4', 'video/webm', 'video/quicktime', 'video/ogg'] as const;
export const MAX_IMAGE_BYTES = 20 * 1024 * 1024;
export const MAX_VIDEO_BYTES = 500 * 1024 * 1024;
export const MAX_IMAGE_PIXELS = 40_000_000; // ~ 8000 x 5000
export const MAX_VIDEO_SIDE = 4096;

export type FileKind = 'image' | 'video';

export type FileCheck = { ok: true; kind: FileKind } | { ok: false; message: string };

const EXT_TYPES: Record<string, string> = {
  jpg: 'image/jpeg',
  jpeg: 'image/jpeg',
  png: 'image/png',
  webp: 'image/webp',
  bmp: 'image/bmp',
  mp4: 'video/mp4',
  m4v: 'video/mp4',
  webm: 'video/webm',
  mov: 'video/quicktime',
  ogv: 'video/ogg',
};

const mb = (bytes: number) => `${Math.round(bytes / (1024 * 1024))} MB`;

export function checkFile(file: { name: string; type: string; size: number }): FileCheck {
  const ext = file.name.split('.').pop()?.toLowerCase() ?? '';
  // Some systems report an empty MIME type; fall back to the extension.
  const type = file.type || EXT_TYPES[ext] || '';
  if (file.size <= 0) return { ok: false, message: 'That file is empty.' };
  if ((IMAGE_TYPES as readonly string[]).includes(type)) {
    if (file.size > MAX_IMAGE_BYTES) {
      return { ok: false, message: `Images must be ${mb(MAX_IMAGE_BYTES)} or smaller (this one is ${mb(file.size)}).` };
    }
    return { ok: true, kind: 'image' };
  }
  if ((VIDEO_TYPES as readonly string[]).includes(type)) {
    if (file.size > MAX_VIDEO_BYTES) {
      return { ok: false, message: `Videos must be ${mb(MAX_VIDEO_BYTES)} or smaller (this one is ${mb(file.size)}).` };
    }
    return { ok: true, kind: 'video' };
  }
  return {
    ok: false,
    message: 'Unsupported file type. Use a JPEG, PNG, WebP or BMP image, or an MP4, WebM or MOV video.',
  };
}

export function checkImageDimensions(width: number, height: number): string | null {
  if (width <= 0 || height <= 0) return 'The image could not be decoded.';
  if (width * height > MAX_IMAGE_PIXELS) return `The image is too large to analyse (${width}×${height}).`;
  return null;
}

export function checkVideoDimensions(width: number, height: number): string | null {
  if (width <= 0 || height <= 0) return 'The video has no picture track the browser can decode.';
  if (Math.max(width, height) > MAX_VIDEO_SIDE) return `Videos above ${MAX_VIDEO_SIDE}px on a side are not supported.`;
  return null;
}
