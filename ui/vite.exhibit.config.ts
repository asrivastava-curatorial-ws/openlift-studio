import { resolve } from "node:path";
import { defineConfig } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";

// The offline exhibit viewer: one self-contained HTML file (three.js, Spark, the Draco decoder and the
// Noto fonts inlined) that the Exhibit packager fills with exhibit.json and, for the one-file version,
// the model and narration. Built into adapters/assets/exhibit-viewer.html.
export default defineConfig({
  root: resolve(__dirname, "exhibit"),
  base: "./",
  publicDir: false,
  plugins: [viteSingleFile({ removeViteModuleLoader: true })],
  build: {
    target: "es2022",
    outDir: resolve(__dirname, "../adapters/assets"),
    emptyOutDir: false,
    assetsInlineLimit: 100_000_000,
    chunkSizeWarningLimit: 20_000,
    sourcemap: false,
    rollupOptions: { input: resolve(__dirname, "exhibit/exhibit-viewer.html") },
  },
});
