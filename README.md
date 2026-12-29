# Expression Lens

A web app that shows a small neural network's **estimate of facial expression** for faces seen by your camera, or in a photo or video you open. It runs in the browser, so camera frames and files never leave your device.

> **What this is not.** A facial expression is not reliable evidence of how someone feels. This app labels *expressions* with one of seven model-estimated categories (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral). Its scores are uncalibrated and the model's accuracy has never been measured. Do not use it to identify people, match faces, infer age, gender, ethnicity or personality, or for decisions about hiring, school, policing, health, insurance or anything else that affects someone.

---

## Contents

- [What's in the repository](#whats-in-the-repository)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [The model: what is and isn't known](#the-model-what-is-and-isnt-known)
- [Privacy](#privacy)
- [Using the app](#using-the-app)
- [Evaluating the model](#evaluating-the-model)
- [Configuration](#configuration)
- [Deployment](#deployment)
- [Development and tests](#development-and-tests)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)

## What's in the repository

| Path | What it is |
|---|---|
| `models/emotion_model.h5` | The trained Keras model (committed 2025-08-31). Provenance is undocumented; see below. |
| `emotion_app/` | Python package: model conversion (`convert`), validation and inference (`inference`), preprocessing reference (`preprocess`), score summaries (`postprocess`), evaluation CLI (`evaluate`), and the FastAPI server (`server`). |
| `web/` | The browser app (TypeScript + Vite). Pure logic lives in `web/src/core/` (unit-tested). Browser integrations are in `web/src/engine/` and the UI in `web/src/ui/`. |
| `tests/` | Python tests, including a fixture of real Keras outputs to check the conversion against. |
| `scripts/` | Fixture generators (`make_keras_reference.py` needs TensorFlow; `make_preprocess_fixture.py` needs OpenCV). |
| `main.py` | The original desktop demo (OpenCV window + TensorFlow). Kept for reference; see `requirements-legacy.txt`. |

## Quick start

Requirements: **Python 3.10+** (tested with 3.13) and **Node.js 20.19+** (tested with 26). TensorFlow is not needed.

```powershell
# 1. Python environment
py -3.13 -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt

# 2. Convert the Keras model to ONNX (writes models/emotion_model.onnx + .json)
python -m emotion_app.convert

# 3. Build the web UI
cd web
npm install
npm run build
cd ..

# 4. Run
python -m emotion_app.server
```

Open **http://localhost:8000** (or http://127.0.0.1:8000). Browsers allow camera access only on `localhost` or over HTTPS.

If step 2 is skipped, the server converts the model on first start (`EXPRESSION_AUTO_CONVERT=true`).

**Development with hot reload:** run `python -m emotion_app.server` in one terminal and `npm run dev` in `web/` in another, then open http://localhost:5173. Vite forwards `/api` and `/model` requests to the Python server.

## How it works

```
 Browser tab (everything below runs here)                              Python server
 ┌───────────────────────────────────────────────────────────────┐    ┌────────────────────────┐
 │ camera / file ─► MediaPipe BlazeFace ─► crop + grayscale +    │    │ serves the page, the   │
 │   (getUserMedia)   face boxes (WASM)     48×48 INTER_AREA ÷255 │    │ WASM runtimes, and     │
 │                                             │                 │◄───│ /model/emotion_model.* │
 │                       ONNX Runtime Web ◄────┘ batched, ≤4 faces│    │ /api/health, /api/model│
 │                       (WASM, 1 thread)                         │    │ never receives frames  │
 │                             │                                  │    └────────────────────────┘
 │  tracker (IoU) + time-based smoothing ─► overlay + results     │
 └───────────────────────────────────────────────────────────────┘
```

### Why in-browser inference

| | In the browser (chosen) | Python backend |
|---|---|---|
| Privacy | Frames never leave the device | Every analysed frame is uploaded |
| Latency | ~17 ms per analysis in testing (detect + classify) | Network round trip per frame |
| Model size | 1.4 MB ONNX: trivial to download | Not a factor |
| Server cost | Static files only; any host works | CPU per user per frame |
| Compatibility | Needs WebAssembly (all current browsers) | Any client |
| One-off download | ~29 MB of WASM runtimes, cached afterwards | None |

The model is small (≈356 k parameters, 48×48 input), so running it in the browser costs little and avoids uploading faces. The Python side is still needed for converting and validating the model, for evaluation, and as a simple production server with security headers.

### Pipeline details

1. **Face detection**: MediaPipe Tasks Vision `FaceDetector` with BlazeFace short-range (vendored, checksum-pinned, Apache-2.0). It runs on the GPU and falls back to the CPU. Photos are also scanned in overlapping tiles, because the short-range model misses small faces in wide shots.
2. **Crop alignment**: BlazeFace boxes sit lower on the face than the OpenCV Haar boxes the original `main.py` used. The box is shifted and resized to approximate Haar framing (`HAAR_ALIGN` in `web/src/core/preprocess.ts`). This was calibrated on one public-domain portrait, so treat it as approximate. The *Crop size* setting adjusts it further.
3. **Preprocessing** (must match training, as inferred from `main.py`): grayscale with OpenCV's BT.601 fixed-point weights, then area-average resize to 48×48 rounded to uint8, then ÷255, giving NHWC `[n, 48, 48, 1]`. The TypeScript port is checked against OpenCV output by a shared fixture: grayscale is bit-exact, and the resize is within one gray level.
4. **Classification**: the converted ONNX model, batched (up to 4 faces), with at most one inference in flight. Runs are serialized on the session.
5. **Tracking and smoothing**: detections are matched across frames by box overlap. Each face's scores get an exponential moving average whose weight depends on elapsed time (a half-life), so smoothing behaves the same at any frame rate. The label changes only when the new top category leads by 6 points (hysteresis). Presets: Off, Responsive (150 ms), Balanced (400 ms, default), Steady (900 ms).
6. **Uncertainty**: a result is marked *low certainty* when the top score is under 45 or within 15 points of the runner-up. These cut-offs are display heuristics stored in `emotion_model.json`, not validated thresholds.

### Verified model contract

Checked by reading the `.h5` file directly:

| | |
|---|---|
| Architecture | Sequential CNN: Conv(32)→Pool→Conv(64)→Pool→Conv(128)→Pool→Flatten→Dense(128)→Dropout(0.5)→Dense(7, softmax) |
| Parameters | 355,847 (the .h5 is 4.3 MB because it also stores optimizer state) |
| Input | `[batch, 48, 48, 1]` float32, channels-last |
| Output | `[batch, 7]` softmax |
| Training config | categorical cross-entropy, Adam, lr 1e-4, Keras 3.11.3 |
| Label order | `Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral`, taken from `main.py`. This matches the FER-2013 index order, but the repository has no training code to confirm it. |
| Normalisation | pixel ÷ 255 (from `main.py`; not confirmable without training code) |

The converter (`emotion_app/convert.py`) builds the ONNX graph from the HDF5 weights without TensorFlow. Before writing anything, it checks the result against an independent NumPy forward pass. Tests also compare ONNX output with outputs recorded from real TensorFlow 2.20 / Keras 3.11 (`tests/fixtures/keras_reference.npz`): the maximum difference is 1.5 × 10⁻⁷.

## The model: what is and isn't known

**Known:** the architecture, input and output contract, and training hyperparameters above.

**Not known:**
- Who trained it, on what data, or under what licence. The 48×48 grayscale, 7-class design matches the FER-2013 benchmark, but **that is an inference, not a fact**. FER-2013 is itself known for label noise, mostly posed or web-scraped faces, and uneven demographic coverage.
- **Accuracy.** No evaluation results exist, and none are claimed. A single sanity check (a smiling NASA portrait scored *Happy* ~95) says nothing about general performance.
- **Calibration.** Scores are softmax outputs. A score of 80 does not mean "right 80% of the time".
- **Performance across groups and conditions** (age, skin tone, culture, lighting, pose, glasses, occlusion) has not been measured.

The app's *Model & limits* dialog shows the same information, read from `models/emotion_model.json`. If you learn the model's provenance, update `Provenance` in `emotion_app/contract.py` and re-run the converter.

## Privacy

- **All processing happens in the browser tab.** Frames and files are analysed in memory and discarded. There are no upload endpoints, and a test checks they don't exist.
- **Nothing is stored or logged.** No images, scores or face data go to storage, cookies or logs. Only UI settings (smoothing, rate, crop, mirror, camera choice) are kept in `localStorage`.
- **Locked to this site.** A Content-Security-Policy (`connect-src 'self'`) is sent as a header by the server *and* embedded in the built page, so the page cannot contact any other host.
- **MediaPipe usage statistics.** `@mediapipe/tasks-vision` 1.x contains a logger that tries to POST anonymous usage statistics (task type, call counts, timings, no images) to `odml.pa.googleapis.com` every 60 s. There is no public option to turn it off. The CSP blocks it, which appears as a *Refused to connect* error in the browser console. Versions 0.10.x don't include the logger, but they are no longer the maintained line. If you host the files somewhere that strips or overrides the CSP, that request would go out.
- **Server logs** contain startup and model status, and, at `LOG_LEVEL=debug`, request method, path and status. Never bodies or query strings. The server never returns filesystem paths to the browser.
- **Stopping**: *Stop* stops every camera track (the camera light should go off). Closing a file revokes its object URL and frees the decoded image.
- Face numbers ("Face 1") follow a face only while it stays in view. They are not identities and are not remembered.

## Using the app

- **Camera**: press *Start camera* and allow access. Choose a camera from the list (shown once permission is granted, if you have more than one). *Mirror* flips the preview, not the analysis. The app explains each failure and how to recover: permission blocked, no camera, camera busy, insecure origin, or camera disconnected.
- **Photo or video file**: JPEG/PNG/WebP/BMP up to 20 MB (max ~40 MP), or MP4/WebM/MOV/OGG up to 500 MB (max 4096 px per side). Type, size and decoded dimensions are checked. Files are opened locally and never uploaded. Videos are analysed while playing; seeking resets tracking.
- **Results panel**: for each face, the top category, its score out of 100, a certainty badge with a plain-language reason, bars for all seven scores, and the actual 48×48 image the model read.
- **Analysis settings**: smoothing preset; analysis rate (5/10/15 per second, an upper limit: slow devices analyse less often rather than queueing); crop size; *Show the area the model reads*; screen-reader announcements of estimate changes (throttled).
- Analysis pauses automatically while the tab is hidden. `prefers-reduced-motion` turns off animations and box easing. Light and dark themes follow the system setting.

## Evaluating the model

No evaluation data ships with this repository. To measure the model, use data you are licensed to use, ideally data it was **not** trained on:

```powershell
python -m emotion_app.evaluate --data path\to\test --report report.json
```

- `--data`: one sub-folder per label (`angry/`, `happy/`, … case-insensitive). Images are assumed to be face crops.
- `--detect`: for full photos. Faces are found with OpenCV's Haar cascade, and images with zero or several faces are skipped and counted.
- `--groups groups.csv`: columns `path,group` (path relative to `--data`). Gives per-condition results (e.g. lighting, pose, an annotated demographic attribute). Reporting across groups is strongly recommended.

The report includes accuracy, macro-F1, per-class precision/recall/F1, the confusion matrix, top-1 expected calibration error, and how often results are flagged *low certainty* (with accuracy inside and outside that flag). If you publish numbers, describe the dataset, its licence, and whether it overlaps the (unknown) training data.

## Configuration

Environment variables (see `.env.example`). There are no secrets.

| Variable | Default | Meaning |
|---|---|---|
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Bind address |
| `LOG_LEVEL` | `info` | `debug` adds per-request method/path/status lines |
| `EXPRESSION_MODEL_DIR` | `./models` | Folder with `emotion_model.h5` / `.onnx` / `.json` |
| `EXPRESSION_WEB_DIST` | `./web/dist` | Built web UI |
| `EXPRESSION_AUTO_CONVERT` | `true` | Convert `.h5` → `.onnx` on startup if missing |

Build-time variables for `web/`: `EXPRESSION_BASE` (URL base path, e.g. `/expression-lens/`) and `EXPRESSION_BACKEND` (dev proxy target).

**Model placement.** Put `emotion_model.h5` in `models/` and run `python -m emotion_app.convert`. To use a different model, it must be a Keras Sequential model using supported layers (Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Activation), take a single-channel input, and end in a 7-way softmax in the label order above. Otherwise, export ONNX yourself (e.g. with tf2onnx) and write a matching `emotion_model.json`.

## Deployment

- **Python server (recommended):** `python -m emotion_app.server` behind any HTTPS reverse proxy (Caddy, nginx, a platform load balancer). It serves the UI with security headers and validates the model at startup. Camera access requires HTTPS on any host other than localhost.
- **Docker:** `docker build -t expression-lens .` then `docker run -p 8000:8000 expression-lens`. The image converts the model at build time and runs as a non-root user. *(The Dockerfile was written but not built in this environment, because Docker wasn't available.)*
- **GitHub Pages (automated):** `.github/workflows/pages.yml` runs both test suites, converts the model, builds the static site and publishes it on every push to `main`. One-time setup: *Settings → Pages → Source: GitHub Actions*. The site is then at `https://<owner>.github.io/<repo>/`.
- **Other static hosting** (Netlify, Cloudflare Pages, S3…): run `npm run build:static` in `web/`, which also copies the ONNX model and contract into `dist/model/`, then upload `web/dist/`. Set `EXPRESSION_BASE` if it's served under a sub-path. The CSP still applies through the embedded meta tag, but `/api/*` won't exist; the UI doesn't need it.

## Development and tests

```powershell
# Python (43 tests): labels, preprocessing, scoring, conversion vs NumPy vs real Keras,
# corrupt/missing/mismatched models, API behaviour and headers, evaluation metrics
python -m pytest

# Web (70 tests): OpenCV parity of preprocessing, scoring, tracking/smoothing,
# throttling and cancellation, tiling/NMS, file validation, camera errors, contract parsing
cd web
npm test
npm run typecheck
```

Regenerate fixtures after changing the model or preprocessing:

```powershell
python scripts/make_keras_reference.py      # needs TensorFlow
python scripts/make_preprocess_fixture.py   # needs OpenCV
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| "The expression model is not available" | Run `python -m emotion_app.convert`. The server log says exactly what is missing or invalid. A checksum mismatch means the `.onnx` changed after conversion; convert again. |
| "The web interface has not been built yet" | `cd web && npm install && npm run build` |
| "Camera access was blocked" | Allow the camera via the address-bar icon or site settings, then *Try again*. On macOS, also check System Settings → Privacy & Security → Camera for your browser. |
| "Camera needs a secure connection" | Use `http://localhost:8000` or HTTPS. A LAN IP over plain HTTP won't work. |
| "The camera is busy" | Close other apps or tabs using it (video calls, OBS). |
| "No face detected" | Face the camera, improve lighting, come closer. The detector is the short-range model (faces within ~2 m). |
| "Too small" on a face | The face crop is under 48 px. Move closer or use higher resolution. |
| `Refused to connect to https://odml.pa.googleapis.com` in the console | Expected: MediaPipe's usage statistics being blocked (see [Privacy](#privacy)). |
| `evaluate --detect` fails with no `CascadeClassifier` | OpenCV 5 removed it. Install `opencv-python-headless<5` (as pinned in `requirements.txt`). |
| `prepare-assets: … does not match its SHA-256` | `web/vendor-models/blaze_face_short_range.tflite` is corrupt; restore it from git or the URL in `web/vendor-models/README.md`. |

## Limitations

- The model's provenance, training data, licence, accuracy, calibration and fairness are **unknown** (see above).
- Seven fixed categories can't capture mixed, subtle or culturally specific expressions, and expressions are not emotions.
- Results change with lighting, head pose, glasses, masks, facial hair, motion blur and resolution.
- The Haar-alignment of BlazeFace boxes was calibrated on one image; framing differences from the (unknown) training crops may bias scores.
- The uncertainty thresholds are heuristics and have not been validated.
- The webcam flow was tested for its error states and through the identical video-file loop. A live camera stream has not been tested in an automated browser.
