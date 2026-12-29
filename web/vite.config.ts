import { defaultClientConditions, defineConfig, type Plugin } from 'vite';

// Same policy the Python server sends as a header, embedded in the built page so it
// also applies on static hosts. connect-src 'self' blocks every request to other hosts,
// including the usage-statistics ping that MediaPipe Tasks 1.x sends to Google.
// (frame-ancestors cannot be set from a meta tag; the server header covers it.)
const CSP = [
  "default-src 'self'",
  "script-src 'self' 'wasm-unsafe-eval'",
  "worker-src 'self' blob:",
  "connect-src 'self'",
  "img-src 'self' blob: data:",
  "media-src 'self' blob:",
  "style-src 'self'",
  "font-src 'self'",
  "object-src 'none'",
  "base-uri 'none'",
  "form-action 'none'",
].join('; ');

function cspMeta(): Plugin {
  return {
    name: 'csp-meta',
    apply: 'build', // the dev server injects inline scripts for hot reload
    transformIndexHtml: () => [{ tag: 'meta', attrs: { 'http-equiv': 'Content-Security-Policy', content: CSP }, injectTo: 'head-prepend' }],
  };
}

// In development the Python server (port 8000) serves /api and /model; Vite serves the UI.
const backend = process.env.EXPRESSION_BACKEND ?? 'http://127.0.0.1:8000';

export default defineConfig({
  base: process.env.EXPRESSION_BASE ?? '/',
  plugins: [cspMeta()],
  resolve: {
    // Use ONNX Runtime's build that loads its .wasm from env.wasm.wasmPaths (public/vendor/ort)
    // instead of having the bundler emit a second copy.
    conditions: ['onnxruntime-web-use-extern-wasm', ...defaultClientConditions],
  },
  server: {
    port: 5173,
    proxy: { '/api': backend, '/model': backend },
    // Same policy in development; the websocket is Vite's hot reload.
    headers: { 'Content-Security-Policy': CSP.replace("connect-src 'self'", "connect-src 'self' ws://localhost:* ws://127.0.0.1:*") },
  },
  build: {
    outDir: 'dist',
    target: 'es2022',
    sourcemap: true,
    chunkSizeWarningLimit: 1500,
  },
});
