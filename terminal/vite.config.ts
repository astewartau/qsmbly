import { defineConfig } from "vite";

// The page and its workers. `base: "./"` so the built page runs under any path (qsmbly's
// /terminal/ and /staging/terminal/). The dev server sends the cross-origin isolation headers that
// shared wasm memory needs; the built page gets them from its service worker (public/qsmxt-sw.js).
const isolation = { "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp" };

export default defineConfig({
  base: "./",
  build: { target: "esnext" },
  worker: { format: "es" },
  server: { headers: isolation },
  preview: { headers: isolation },
});
