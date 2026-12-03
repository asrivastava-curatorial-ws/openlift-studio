import { defineConfig } from "vite";
import preact from "@preact/preset-vite";

// The UI is served by the Tauri shell (desktop) or by the worker itself (browser mode).
export default defineConfig({
  plugins: [preact()],
  base: "./",
  clearScreen: false,
  server: { port: 5173, strictPort: true },
  build: { target: "es2022", outDir: "dist", emptyOutDir: true, chunkSizeWarningLimit: 4096, sourcemap: false },
});
