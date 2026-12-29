/** Wires the camera, files, analysis loop, overlay and results panel together. */

import { describeCameraProblem, type CameraProblem } from '../core/camera-errors';
import { checkFile, checkImageDimensions, checkVideoDimensions } from '../core/files';
import { summarize, type Thresholds } from '../core/scores';
import { AnalysisScheduler } from '../core/scheduler';
import { FaceTracker, SMOOTHING_PRESETS, type SmoothingPreset, type Track } from '../core/tracker';
import { Analyzer, type AnalysisResult, type Source } from '../engine/analyzer';
import { Camera, CameraError } from '../engine/camera';
import { Classifier, ModelLoadError } from '../engine/classifier';
import { Detector } from '../engine/detector';
import { Overlay } from './overlay';
import { ResultsPanel } from './panel';

type Mode = 'camera' | 'file';
type StageState = 'intro' | 'loading' | 'live' | 'error' | 'file' | 'video' | 'image';
type ErrorKind = { type: 'model'; error: ModelLoadError } | { type: 'camera'; kind: CameraProblem } | { type: 'file'; message: string } | { type: 'runtime'; message: string };

const $ = <T extends HTMLElement = HTMLElement>(id: string) => {
  const e = document.getElementById(id);
  if (!e) throw new Error(`#${id} missing`);
  return e as T;
};

const STORAGE_KEY = 'expression-lens:settings:v2';

interface Settings {
  smoothing: SmoothingPreset;
  rate: number;
  cropScale: number;
  showCrop: boolean;
  mirror: boolean;
  announce: boolean;
  deviceId: string;
}

const DEFAULTS: Settings = { smoothing: 'balanced', rate: 10, cropScale: 1.0, showCrop: false, mirror: true, announce: true, deviceId: '' };

/** Settings only (no images or results) are remembered in localStorage. */
function loadSettings(): Settings {
  try {
    const raw = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}') as Partial<Settings>;
    const s = { ...DEFAULTS, ...raw };
    if (!(s.smoothing in SMOOTHING_PRESETS)) s.smoothing = DEFAULTS.smoothing;
    if (![5, 10, 15].includes(s.rate)) s.rate = DEFAULTS.rate;
    if (!(s.cropScale >= 0.85 && s.cropScale <= 1.4)) s.cropScale = DEFAULTS.cropScale;
    return s;
  } catch {
    return { ...DEFAULTS };
  }
}

export class App {
  private settings = loadSettings();
  private mode: Mode = 'camera';
  private detector: Detector | null = null;
  private classifier: Classifier | null = null;
  private analyzer: Analyzer | null = null;
  private modelError: ModelLoadError | null = null;
  private camera = new Camera();
  private tracker = new FaceTracker({ halfLifeMs: SMOOTHING_PRESETS[this.settings.smoothing].halfLifeMs });
  private scheduler: AnalysisScheduler<AnalysisResult>;
  private overlay: Overlay;
  private panel: ResultsPanel;
  private raf = 0;
  private running = false;
  private fileUrl: string | null = null;
  private stillBitmap: ImageBitmap | null = null;
  private lastError: ErrorKind | null = null;
  private lastPanelUpdate = 0;
  private reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  private announced = { id: -1, label: '', since: 0, last: 0, pending: '' };
  private loadPromise: Promise<void> | null = null;

  private video = $<HTMLVideoElement>('video');
  private still = $<HTMLCanvasElement>('still');
  private stage = $('stage');

  constructor() {
    this.overlay = new Overlay($<HTMLCanvasElement>('overlay'));
    this.panel = new ResultsPanel($('faces'), $('panel-empty'), $('panel-empty-text'));
    this.scheduler = new AnalysisScheduler<AnalysisResult>(
      (now) => this.analyzeCurrent(now),
      (result, startedAt) => this.onAnalysis(result, startedAt),
      (err) => this.onRuntimeError(err),
      1000 / this.settings.rate,
    );
  }

  start(): void {
    this.bindUi();
    this.applySettingsToUi();
    this.setStage('intro');
    this.loadPromise = this.loadModels();
    window.addEventListener('pagehide', () => this.shutdown());
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) this.setHint(null);
    });
    navigator.mediaDevices?.addEventListener?.('devicechange', () => void this.refreshCameras());
  }

  // ---------------------------------------------------------------- loading

  private async loadModels(): Promise<void> {
    this.setStatus('busy', 'Loading model…');
    try {
      const [classifier, detector] = await Promise.all([
        Classifier.load((step) => this.setLoading('Loading the models', step)),
        Detector.create(),
      ]);
      this.classifier = classifier;
      this.detector = detector;
      this.analyzer = new Analyzer(detector, classifier, { cropScale: this.settings.cropScale, maxFaces: 4 });
      this.modelError = null;
      this.fillModelFacts();
      this.setStatus('ok', 'Ready');
      $<HTMLButtonElement>('btn-start').disabled = false;
      $<HTMLButtonElement>('intro-start').disabled = false;
      console.info('[app] models ready');
    } catch (e) {
      console.error('[app] model load failed', e);
      this.modelError =
        e instanceof ModelLoadError
          ? e
          : new ModelLoadError(
              e instanceof Error ? `The face detector could not start: ${e.message}` : 'The models could not be loaded.',
              'Make sure the web app was built with "npm run build" (which copies the detector files), then reload.',
            );
      this.setStatus('error', 'Model unavailable');
      this.showError({ type: 'model', error: this.modelError });
    } finally {
      if (this.stageState === 'loading' && !this.modelError) this.setStage(this.mode === 'camera' ? 'intro' : 'file');
    }
  }

  private fillModelFacts(): void {
    const c = this.classifier!.contract;
    const facts: Record<string, string> = {
      source: c.provenance.source,
      training_data: c.provenance.training_data,
      license: c.provenance.license,
      evaluation: c.provenance.evaluation,
      calibrated: c.provenance.calibrated ? 'Calibrated' : 'Not calibrated: scores are not probabilities',
      input: `${c.input.width}×${c.input.height} grayscale, pixel ÷ 255`,
      parameters: c.parameters ? `${c.parameters.toLocaleString()} parameters` : 'Unknown',
      labels: c.labels.join(', '),
    };
    document.querySelectorAll<HTMLElement>('[data-fact]').forEach((dd) => (dd.textContent = facts[dd.dataset.fact!] ?? '–'));
    document.querySelectorAll<HTMLElement>('[data-fill="min-top"]').forEach((e) => (e.textContent = String(Math.round(c.min_top_score * 100))));
    document.querySelectorAll<HTMLElement>('[data-fill="min-margin"]').forEach((e) => (e.textContent = String(Math.round(c.min_margin * 100))));
  }

  private get thresholds(): Thresholds {
    const c = this.classifier?.contract;
    return { minTopScore: c?.min_top_score ?? 0.45, minMargin: c?.min_margin ?? 0.15 };
  }

  // ---------------------------------------------------------------- stage / status

  private stageState: StageState = 'intro';

  private setStage(state: StageState): void {
    this.stageState = state;
    this.stage.dataset.state = state;
    $('card-intro').hidden = state !== 'intro';
    $('card-file').hidden = state !== 'file';
    $('card-loading').hidden = state !== 'loading';
    $('card-error').hidden = state !== 'error';
    this.still.hidden = state !== 'image';
    const live = state === 'live';
    // The intro and error cards carry their own start button.
    $('btn-start').hidden = live || state === 'intro' || state === 'error';
    $('btn-stop').hidden = !live;
    $('btn-close-file').hidden = !(state === 'video' || state === 'image');
    this.video.controls = state === 'video';
    this.video.classList.toggle('mirrored', live && this.settings.mirror);
    if (state !== 'live' && state !== 'video' && state !== 'image') this.setHint(null);
  }

  private setLoading(title: string, detail = ''): void {
    $('loading-title').textContent = title;
    $('loading-detail').textContent = detail;
    if (this.stageState === 'intro' && !this.classifier) return; // background load: keep intro visible
    this.setStage('loading');
  }

  private setStatus(tone: 'ok' | 'busy' | 'live' | 'error', text: string): void {
    const pill = $('status');
    pill.dataset.tone = tone;
    $('status-text').textContent = text;
  }

  private setHint(text: string | null): void {
    const hint = $('stage-hint');
    hint.hidden = !text;
    hint.textContent = text ?? '';
  }

  private showError(err: ErrorKind): void {
    this.lastError = err;
    let title = 'Something went wrong';
    let detail = '';
    let hint: string | null = null;
    let canRetry = true;
    if (err.type === 'model') {
      title = 'The expression model is not available';
      detail = err.error.message;
      hint = err.error.hint;
    } else if (err.type === 'camera') {
      const info = describeCameraProblem(err.kind);
      title = info.title;
      detail = info.detail;
      canRetry = info.canRetry;
    } else if (err.type === 'file') {
      title = 'That file can’t be analysed';
      detail = err.message;
    } else {
      title = 'Analysis stopped';
      detail = err.message;
    }
    $('error-title').textContent = title;
    $('error-detail').textContent = detail;
    const hintEl = $('error-hint');
    hintEl.hidden = !hint;
    hintEl.textContent = hint ?? '';
    $('error-retry').hidden = !canRetry;
    $('error-retry').textContent = err.type === 'model' ? 'Reload' : err.type === 'file' ? 'Choose another file' : 'Try again';
    $('error-file').hidden = err.type === 'file' || err.type === 'model';
    this.setStage('error');
  }

  // ---------------------------------------------------------------- camera

  private async startCamera(): Promise<void> {
    if (this.loadPromise) await this.loadPromise;
    if (!this.analyzer) return;
    this.stopAll();
    this.switchMode('camera', false);
    this.setLoading('Starting camera', 'Waiting for permission…');
    this.setStatus('busy', 'Starting camera…');
    try {
      const info = await this.camera.start(this.video, this.settings.deviceId || null, () => this.onCameraEnded());
      this.settings.deviceId = info.deviceId;
      this.saveSettings();
      await this.refreshCameras();
      $('camera-status').textContent = `${info.label} · ${info.width}×${info.height}`;
      this.fitStage(info.width, info.height);
      this.setStage('live');
      this.setStatus('live', 'Camera on');
      this.panel.clear('Looking for faces…');
      this.runLoop({ kind: 'video', el: this.video });
    } catch (e) {
      this.camera.stop(this.video);
      const kind = e instanceof CameraError ? e.kind : 'unknown';
      console.warn('[camera] start failed:', kind, e instanceof CameraError ? e.cause : e);
      this.setStatus(this.modelError ? 'error' : 'ok', 'Camera off');
      $('camera-status').textContent = '';
      // A remembered camera may have been unplugged: forget it so a retry uses the default.
      if (kind === 'not_found' && this.settings.deviceId) {
        this.settings.deviceId = '';
        this.saveSettings();
      }
      this.showError({ type: 'camera', kind });
    }
  }

  private onCameraEnded(): void {
    console.warn('[camera] track ended');
    this.stopAll();
    this.setStatus('ok', 'Camera off');
    this.showError({ type: 'camera', kind: 'disconnected' });
  }

  private async refreshCameras(): Promise<void> {
    const select = $<HTMLSelectElement>('camera-select');
    const cams = await Camera.list();
    const current = this.settings.deviceId;
    select.replaceChildren();
    if (!cams.length || cams.every((c) => !c.deviceId)) {
      select.append(new Option('Default camera', ''));
      select.disabled = true;
      return;
    }
    cams.forEach((c, i) => select.append(new Option(c.label || `Camera ${i + 1}`, c.deviceId)));
    select.value = cams.some((c) => c.deviceId === current) ? current : cams[0].deviceId;
    select.disabled = cams.length < 2;
  }

  // ---------------------------------------------------------------- files

  private async openFile(file: File | undefined): Promise<void> {
    if (!file) return;
    if (this.loadPromise) await this.loadPromise;
    if (!this.analyzer) return;
    const check = checkFile(file);
    if (!check.ok) {
      this.showError({ type: 'file', message: check.message });
      return;
    }
    this.stopAll();
    this.switchMode('file', false);
    $('file-name').textContent = file.name;
    this.setLoading('Opening file', file.name);
    try {
      if (check.kind === 'image') await this.openImage(file);
      else await this.openVideo(file);
    } catch (e) {
      console.warn('[file] open failed', e);
      this.closeFile();
      this.showError({ type: 'file', message: e instanceof Error ? e.message : 'The file could not be decoded.' });
    }
  }

  private async openImage(file: File): Promise<void> {
    let bitmap: ImageBitmap;
    try {
      bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
    } catch {
      throw new Error('The image could not be decoded. It may be damaged or in an unsupported format.');
    }
    const problem = checkImageDimensions(bitmap.width, bitmap.height);
    if (problem) {
      bitmap.close();
      throw new Error(problem);
    }
    this.stillBitmap = bitmap;
    this.still.width = bitmap.width;
    this.still.height = bitmap.height;
    this.still.getContext('2d')!.drawImage(bitmap, 0, 0);
    this.fitStage(bitmap.width, bitmap.height);
    this.setStage('image');
    this.setStatus('ok', 'Photo');
    this.tracker.reset();
    const result = await this.analyzer!.analyze({ kind: 'image', bitmap }, performance.now());
    if (this.stillBitmap !== bitmap) return; // closed while analysing
    // A still photo has no time axis, so smoothing does not apply.
    const tracks = new FaceTracker({ halfLifeMs: 0 }).update(result.detections, 0);
    this.tracker = new FaceTracker({ halfLifeMs: SMOOTHING_PRESETS[this.settings.smoothing].halfLifeMs });
    this.staticTracks = tracks;
    this.renderStatic();
    this.panel.update(tracks, this.labels, this.thresholds);
    this.updateDiagnostics(result.detections.length, result.detectMs + result.classifyMs, null);
    if (!tracks.length) {
      this.panel.clear('No face found in this photo. Try a clearer, front-facing photo.');
      this.setHint('No face found');
    } else this.setHint(null);
    this.announceTracks(tracks, true);
  }

  private staticTracks: readonly Track[] = [];

  private renderStatic(): void {
    if (!this.stillBitmap) return;
    this.overlay.draw(this.staticTracks, this.stillBitmap.width, this.stillBitmap.height, this.labels, this.thresholds, this.overlayOptions(false), performance.now());
  }

  private async openVideo(file: File): Promise<void> {
    this.fileUrl = URL.createObjectURL(file);
    this.video.srcObject = null;
    this.video.src = this.fileUrl;
    this.video.muted = true;
    this.video.loop = false;
    await new Promise<void>((resolve, reject) => {
      const ok = () => { cleanup(); resolve(); };
      const bad = () => { cleanup(); reject(new Error('The browser could not play this video. Try MP4 (H.264) or WebM.')); };
      const cleanup = () => { this.video.removeEventListener('loadedmetadata', ok); this.video.removeEventListener('error', bad); };
      this.video.addEventListener('loadedmetadata', ok, { once: true });
      this.video.addEventListener('error', bad, { once: true });
    });
    const problem = checkVideoDimensions(this.video.videoWidth, this.video.videoHeight);
    if (problem) throw new Error(problem);
    this.fitStage(this.video.videoWidth, this.video.videoHeight);
    this.setStage('video');
    this.setStatus('ok', 'Video file');
    this.panel.clear('Press play to analyse the video.');
    this.runLoop({ kind: 'video', el: this.video });
    try {
      await this.video.play();
    } catch {
      /* autoplay may be blocked; the user can press play */
    }
  }

  private closeFile(): void {
    this.stopLoop();
    if (this.fileUrl) {
      this.video.pause();
      this.video.removeAttribute('src');
      this.video.load();
      URL.revokeObjectURL(this.fileUrl);
      this.fileUrl = null;
    }
    if (this.stillBitmap) {
      this.stillBitmap.close();
      this.stillBitmap = null;
      this.still.width = this.still.height = 1;
    }
    this.staticTracks = [];
    this.analyzer?.clear();
    $('file-name').textContent = '';
    this.panel.clear(this.mode === 'file' ? 'Open a photo or video to see estimates.' : 'Start the camera to see estimates.');
    this.updateDiagnostics(null, null, null);
  }

  // ---------------------------------------------------------------- loop

  private source: Source | null = null;

  private runLoop(source: Source): void {
    this.stopLoop();
    this.source = source;
    this.running = true;
    this.tracker.reset();
    this.scheduler.cancel();
    const frame = (now: number) => {
      if (!this.running) return;
      const v = source.kind === 'video' ? source.el : null;
      const paused = !v || v.paused || v.ended || v.readyState < 2 || document.hidden;
      this.scheduler.tick(now, paused);
      // Drop faces that haven't been seen for a while even when no new analysis arrives.
      if (!paused || this.stageState === 'live') this.expireTracks(now);
      this.overlay.draw(this.tracker.current, v?.videoWidth ?? 0, v?.videoHeight ?? 0, this.labels, this.thresholds, this.overlayOptions(this.stageState === 'live'), now);
      if (now - this.lastPanelUpdate > 1000) this.updateDiagnostics(null, null, this.scheduler.stats(now).rate);
      this.raf = requestAnimationFrame(frame);
    };
    this.raf = requestAnimationFrame(frame);
  }

  private expireTracks(now: number): void {
    const maxMissing = this.tracker.options.maxMissingMs;
    if (this.tracker.current.some((t) => now - t.lastSeen > maxMissing)) {
      this.tracker.update([], now);
      this.panel.update(this.tracker.current, this.labels, this.thresholds);
      if (!this.tracker.current.length) this.panel.setEmptyMessage('No face in view. Face the camera in good light.');
    }
  }

  private analyzeCurrent(now: number): Promise<AnalysisResult> {
    if (!this.analyzer || !this.source) return Promise.reject(new Error('not ready'));
    return this.analyzer.analyze(this.source, now);
  }

  private onAnalysis(result: AnalysisResult, startedAt: number): void {
    if (!this.running) return;
    const tracks = this.tracker.update(result.detections, startedAt);
    this.lastPanelUpdate = performance.now();
    this.panel.update(tracks, this.labels, this.thresholds);
    if (!tracks.length) this.panel.setEmptyMessage('No face in view. Face the camera in good light.');
    this.updateDiagnostics(tracks.length, result.detectMs + result.classifyMs, this.scheduler.stats().rate);
    const small = tracks.length > 0 && tracks.every((t) => t.tooSmall);
    this.setHint(!tracks.length ? 'No face detected' : small ? 'Face too small: move closer' : null);
    this.announceTracks(tracks, false);
  }

  private onRuntimeError(err: unknown): void {
    console.error('[analysis] failed', err);
    const message = err instanceof Error ? err.message : String(err);
    this.stopAll();
    this.setStatus('error', 'Analysis stopped');
    this.showError({ type: 'runtime', message: `The analysis hit an error and was stopped (${message}). Try again, or reload the page.` });
  }

  private stopLoop(): void {
    this.running = false;
    cancelAnimationFrame(this.raf);
    this.scheduler.cancel();
    this.source = null;
    this.tracker.reset();
    this.overlay.clear();
  }

  /** Stop everything that holds the camera, a file, or frame data. */
  private stopAll(): void {
    this.stopLoop();
    this.camera.stop(this.video);
    this.closeFile();
    $('camera-status').textContent = '';
  }

  private shutdown(): void {
    this.stopAll();
    this.detector?.close();
    void this.classifier?.dispose();
    this.detector = null;
    this.classifier = null;
    this.analyzer = null;
  }

  // ---------------------------------------------------------------- helpers

  private get labels(): readonly string[] {
    return this.classifier?.contract.labels ?? [];
  }

  private overlayOptions(isCamera: boolean) {
    return {
      mirror: isCamera && this.settings.mirror,
      showCrop: this.settings.showCrop,
      cropScale: this.settings.cropScale,
      reducedMotion: this.reducedMotion.matches,
    };
  }

  private fitStage(w: number, h: number): void {
    this.stage.style.setProperty('--ar', `${w} / ${h}`);
  }

  private updateDiagnostics(faces: number | null, latency: number | null, rate: number | null): void {
    if (faces !== null) $('diag-faces').textContent = String(faces);
    if (latency !== null) $('diag-latency').textContent = `${Math.round(latency)} ms`;
    if (rate !== null) $('diag-rate').textContent = rate ? rate.toFixed(1) : '–';
    if (faces === null && latency === null && rate === null) {
      $('diag-faces').textContent = $('diag-latency').textContent = $('diag-rate').textContent = '–';
    }
  }

  private announceTracks(tracks: readonly Track[], immediate: boolean): void {
    if (!this.settings.announce) return;
    const now = performance.now();
    const first = tracks.find((t) => t.scores);
    const a = this.announced;
    if (!first) {
      if (a.id !== -1 && now - a.last > 3000) {
        this.say('No face in view.');
        a.id = -1;
        a.label = '';
      }
      return;
    }
    const s = summarize(first.scores!, this.labels, this.thresholds, first.displayIndex);
    const text = `Face ${first.id}: estimate ${s.label}${s.uncertain ? ', low certainty' : ''}.`;
    if (text !== a.pending) {
      a.pending = text;
      a.since = now;
    }
    const stable = immediate || now - a.since > 1200;
    if (stable && text !== a.label && (immediate || now - a.last > 2500)) {
      this.say(more(tracks.length, text));
      a.label = text;
      a.id = first.id;
      a.last = now;
    }
    function more(n: number, t: string) {
      return n > 1 ? `${t} ${n - 1} more face${n > 2 ? 's' : ''} in view.` : t;
    }
  }

  private say(text: string): void {
    const el = $('announcer');
    el.textContent = '';
    window.setTimeout(() => (el.textContent = text), 50);
  }

  private saveSettings(): void {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(this.settings));
    } catch {
      /* storage may be disabled; settings then last for this visit only */
    }
  }

  private switchMode(mode: Mode, reset = true): void {
    this.mode = mode;
    document.querySelectorAll<HTMLInputElement>('input[name="source"]').forEach((r) => (r.checked = r.value === mode));
    $('camera-controls').hidden = mode !== 'camera';
    $('file-controls').hidden = mode !== 'file';
    if (reset) {
      this.stopAll();
      this.setStatus(this.modelError ? 'error' : this.classifier ? 'ok' : 'busy', this.modelError ? 'Model unavailable' : this.classifier ? 'Ready' : 'Loading model…');
      if (this.modelError) this.showError({ type: 'model', error: this.modelError });
      else this.setStage(mode === 'camera' ? 'intro' : 'file');
      this.panel.clear(mode === 'camera' ? 'Start the camera to see estimates.' : 'Open a photo or video to see estimates.');
    }
  }

  // ---------------------------------------------------------------- UI bindings

  private applySettingsToUi(): void {
    const s = this.settings;
    (document.querySelector(`input[name="smoothing"][value="${s.smoothing}"]`) as HTMLInputElement).checked = true;
    (document.querySelector(`input[name="rate"][value="${s.rate}"]`) as HTMLInputElement).checked = true;
    $<HTMLInputElement>('crop').value = String(s.cropScale);
    $('crop-out').textContent = `${s.cropScale.toFixed(2)}×`;
    $<HTMLInputElement>('show-crop').checked = s.showCrop;
    $<HTMLInputElement>('mirror').checked = s.mirror;
    $<HTMLInputElement>('announce').checked = s.announce;
    $('smoothing-help').textContent = SMOOTHING_PRESETS[s.smoothing].help;
  }

  private bindUi(): void {
    document.querySelectorAll<HTMLButtonElement>('[data-open]').forEach((b) =>
      b.addEventListener('click', () => $<HTMLDialogElement>(b.dataset.open!).showModal()),
    );
    document.querySelectorAll('dialog').forEach((d) =>
      d.addEventListener('click', (e) => {
        if (e.target === d) d.close(); // click on backdrop
      }),
    );

    $('btn-start').addEventListener('click', () => void this.startCamera());
    $('intro-start').addEventListener('click', () => void this.startCamera());
    $('btn-stop').addEventListener('click', () => {
      this.stopAll();
      this.setStatus('ok', 'Camera off');
      this.setStage('intro');
      this.panel.clear('Camera stopped. Start it again to see estimates.');
    });
    $('intro-file').addEventListener('click', () => this.switchMode('file'));
    $('error-file').addEventListener('click', () => this.switchMode('file'));
    $('error-retry').addEventListener('click', () => {
      const err = this.lastError;
      if (err?.type === 'model') location.reload();
      else if (err?.type === 'file') {
        this.switchMode('file');
        $<HTMLInputElement>('file-input').click();
      } else void this.startCamera();
    });
    $('btn-close-file').addEventListener('click', () => this.switchMode('file'));

    document.querySelectorAll<HTMLInputElement>('input[name="source"]').forEach((r) =>
      r.addEventListener('change', () => r.checked && this.switchMode(r.value as Mode)),
    );

    $<HTMLSelectElement>('camera-select').addEventListener('change', (e) => {
      this.settings.deviceId = (e.target as HTMLSelectElement).value;
      this.saveSettings();
      if (this.camera.active) void this.startCamera();
    });
    $<HTMLInputElement>('mirror').addEventListener('change', (e) => {
      this.settings.mirror = (e.target as HTMLInputElement).checked;
      this.saveSettings();
      this.video.classList.toggle('mirrored', this.stageState === 'live' && this.settings.mirror);
    });

    for (const id of ['file-input', 'file-input-2']) {
      $<HTMLInputElement>(id).addEventListener('change', (e) => {
        const input = e.target as HTMLInputElement;
        void this.openFile(input.files?.[0]);
        input.value = ''; // allow re-selecting the same file
      });
    }
    this.stage.addEventListener('dragover', (e) => {
      if (!e.dataTransfer?.types.includes('Files')) return;
      e.preventDefault();
      this.stage.dataset.drop = 'over';
    });
    this.stage.addEventListener('dragleave', () => delete this.stage.dataset.drop);
    this.stage.addEventListener('drop', (e) => {
      e.preventDefault();
      delete this.stage.dataset.drop;
      void this.openFile(e.dataTransfer?.files?.[0]);
    });

    this.video.addEventListener('seeked', () => this.tracker.reset());
    this.video.addEventListener('ended', () => this.setHint('End of video'));
    this.video.addEventListener('play', () => this.setHint(null));

    document.querySelectorAll<HTMLInputElement>('input[name="smoothing"]').forEach((r) =>
      r.addEventListener('change', () => {
        if (!r.checked) return;
        this.settings.smoothing = r.value as SmoothingPreset;
        this.tracker.setHalfLife(SMOOTHING_PRESETS[this.settings.smoothing].halfLifeMs);
        $('smoothing-help').textContent = SMOOTHING_PRESETS[this.settings.smoothing].help;
        this.saveSettings();
      }),
    );
    document.querySelectorAll<HTMLInputElement>('input[name="rate"]').forEach((r) =>
      r.addEventListener('change', () => {
        if (!r.checked) return;
        this.settings.rate = Number(r.value);
        this.scheduler.intervalMs = 1000 / this.settings.rate;
        this.saveSettings();
      }),
    );
    $<HTMLInputElement>('crop').addEventListener('input', (e) => {
      this.settings.cropScale = Number((e.target as HTMLInputElement).value);
      $('crop-out').textContent = `${this.settings.cropScale.toFixed(2)}×`;
      if (this.analyzer) this.analyzer.options.cropScale = this.settings.cropScale;
      this.saveSettings();
    });
    $<HTMLInputElement>('crop').addEventListener('change', () => {
      if (this.stillBitmap) void this.reanalyzeStill();
    });
    $<HTMLInputElement>('show-crop').addEventListener('change', (e) => {
      this.settings.showCrop = (e.target as HTMLInputElement).checked;
      this.saveSettings();
      this.renderStatic();
    });
    $<HTMLInputElement>('announce').addEventListener('change', (e) => {
      this.settings.announce = (e.target as HTMLInputElement).checked;
      this.saveSettings();
    });
    window.addEventListener('resize', () => this.renderStatic());
  }

  private async reanalyzeStill(): Promise<void> {
    const bitmap = this.stillBitmap;
    if (!bitmap || !this.analyzer) return;
    const result = await this.analyzer.analyze({ kind: 'image', bitmap }, performance.now());
    if (this.stillBitmap !== bitmap) return;
    this.staticTracks = new FaceTracker({ halfLifeMs: 0 }).update(result.detections, 0);
    this.renderStatic();
    this.panel.update(this.staticTracks, this.labels, this.thresholds);
  }
}
