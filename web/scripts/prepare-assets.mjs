// Copies runtime assets into public/vendor so the app never loads code from a CDN:
//   - ONNX Runtime Web's WebAssembly binary
//   - MediaPipe Tasks Vision WebAssembly files
//   - the BlazeFace detector model (checksum-verified)
// With --with-model, also copies ../models/emotion_model.{onnx,json} into public/model
// for static hosting without the Python server.
import { createHash } from 'node:crypto';
import { copyFileSync, existsSync, mkdirSync, readFileSync, rmSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const web = resolve(here, '..');
const nm = join(web, 'node_modules');
const vendor = join(web, 'public', 'vendor');
const withModel = process.argv.includes('--with-model');

const FACE_MODEL = 'blaze_face_short_range.tflite';
const FACE_MODEL_SHA256 = 'b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f';

function copy(from, to) {
  if (!existsSync(from)) {
    console.error(`prepare-assets: missing ${from}. Did you run "npm install"?`);
    process.exit(1);
  }
  mkdirSync(dirname(to), { recursive: true });
  copyFileSync(from, to);
}

const sha256 = (file) => createHash('sha256').update(readFileSync(file)).digest('hex');

rmSync(vendor, { recursive: true, force: true });

for (const f of ['ort-wasm-simd-threaded.wasm', 'ort-wasm-simd-threaded.mjs']) {
  copy(join(nm, 'onnxruntime-web', 'dist', f), join(vendor, 'ort', f));
}
for (const f of ['vision_wasm_internal.js', 'vision_wasm_internal.wasm']) {
  copy(join(nm, '@mediapipe', 'tasks-vision', 'wasm', f), join(vendor, 'mediapipe', 'wasm', f));
}

const faceModel = join(web, 'vendor-models', FACE_MODEL);
if (!existsSync(faceModel) || sha256(faceModel) !== FACE_MODEL_SHA256) {
  console.error(`prepare-assets: ${faceModel} is missing or does not match its SHA-256 checksum.`);
  console.error('See web/vendor-models/README.md for the official download URL.');
  process.exit(1);
}
copy(faceModel, join(vendor, 'mediapipe', FACE_MODEL));

const modelOut = join(web, 'public', 'model');
rmSync(modelOut, { recursive: true, force: true });
if (withModel) {
  for (const f of ['emotion_model.onnx', 'emotion_model.json']) {
    const src = resolve(web, '..', 'models', f);
    if (!existsSync(src)) {
      console.error(`prepare-assets: ${src} not found. Run "python -m emotion_app.convert" first.`);
      process.exit(1);
    }
    copy(src, join(modelOut, f));
  }
}
console.log(`prepare-assets: vendor files ready${withModel ? ' (model included for static hosting)' : ''}`);
