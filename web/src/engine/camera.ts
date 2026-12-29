/** Camera access: start/stop a stream, list cameras, and report disconnects. */

import { classifyCameraError, type CameraProblem } from '../core/camera-errors';

export class CameraError extends Error {
  override name = 'CameraError';
  constructor(
    readonly kind: CameraProblem,
    cause?: unknown,
  ) {
    super(kind, { cause });
  }
}

export interface CameraInfo {
  deviceId: string;
  label: string;
  width: number;
  height: number;
}

export const cameraSupported = (): boolean => !!navigator.mediaDevices?.getUserMedia;

export class Camera {
  private stream: MediaStream | null = null;
  private onEnded: (() => void) | null = null;

  get active(): boolean {
    return this.stream !== null;
  }

  async start(video: HTMLVideoElement, deviceId: string | null, onEnded: () => void): Promise<CameraInfo> {
    this.stop(video);
    if (!window.isSecureContext || !cameraSupported()) {
      throw new CameraError(classifyCameraError(null, window.isSecureContext, cameraSupported()));
    }
    const size = { width: { ideal: 1280 }, height: { ideal: 720 } };
    const video_constraints: MediaTrackConstraints = deviceId
      ? { deviceId: { exact: deviceId }, ...size }
      : { facingMode: 'user', ...size };
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: video_constraints, audio: false });
    } catch (err) {
      throw new CameraError(classifyCameraError(err, window.isSecureContext, true), err);
    }
    this.stream = stream;
    const track = stream.getVideoTracks()[0];
    this.onEnded = onEnded;
    track.addEventListener('ended', this.handleEnded);

    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;
    try {
      await video.play();
    } catch (err) {
      this.stop(video);
      throw new CameraError('unknown', err);
    }
    if (!video.videoWidth) {
      await new Promise<void>((resolve) => video.addEventListener('loadedmetadata', () => resolve(), { once: true }));
    }
    const settings = track.getSettings();
    return {
      deviceId: settings.deviceId ?? deviceId ?? '',
      label: track.label || 'Camera',
      width: video.videoWidth,
      height: video.videoHeight,
    };
  }

  private handleEnded = (): void => {
    const cb = this.onEnded;
    this.onEnded = null;
    cb?.();
  };

  /** Stop every track and detach the stream so the camera light turns off. */
  stop(video?: HTMLVideoElement): void {
    if (this.stream) {
      for (const t of this.stream.getTracks()) {
        t.removeEventListener('ended', this.handleEnded);
        t.stop();
      }
    }
    this.stream = null;
    this.onEnded = null;
    if (video && video.srcObject) {
      video.pause();
      video.srcObject = null;
    }
  }

  /** Camera list. Labels are only available after permission has been granted once. */
  static async list(): Promise<MediaDeviceInfo[]> {
    if (!navigator.mediaDevices?.enumerateDevices) return [];
    try {
      return (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
    } catch {
      return [];
    }
  }
}
