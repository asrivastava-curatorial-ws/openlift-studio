"""Render a synthetic turntable capture with three.js (Playwright + Chrome) for the masking tests.

    python tests/ui/make_turntable.py <out dir> [frames=36]

A textured object turns on a turntable in front of a plain, unevenly lit backdrop; the camera stands still.
Writes frame_NNN.jpg (800×600) and, in gt/, the true object masks frame_NNN.png (255 = object).
"""

from __future__ import annotations

import base64
import functools
import http.server
import os
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHROME = os.environ.get("CHROME", "/usr/bin/google-chrome")

PAGE = r'''<!doctype html><html><head><meta charset="utf-8">
<script type="importmap">{"imports":{"three":"./node_modules/three/build/three.module.js"}}</script></head><body style="margin:0">
<script type="module">
import * as THREE from "three";
let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const W = 800, H = 600;
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setSize(W, H); renderer.setPixelRatio(1); document.body.appendChild(renderer.domElement);
// textured object: random coloured blobs and stripes give SIFT plenty to match
const cv = document.createElement("canvas"); cv.width = cv.height = 1024; const g = cv.getContext("2d");
g.fillStyle = "#6a4"; g.fillRect(0, 0, 1024, 1024);
for (let i = 0; i < 900; i++) { g.fillStyle = `hsl(${rnd() * 360},${50 + rnd() * 50}%,${25 + rnd() * 50}%)`;
  const x = rnd() * 1024, y = rnd() * 1024, r = 4 + rnd() * 28;
  if (rnd() < 0.5) { g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); g.fill(); } else g.fillRect(x, y, r * 1.6, r * 0.7); }
const tex = new THREE.CanvasTexture(cv); tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 8;
const mat = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.75 });
const obj = new THREE.Group();
const knot = new THREE.Mesh(new THREE.TorusKnotGeometry(0.42, 0.15, 220, 32), mat); knot.position.y = 0.75; obj.add(knot);
const box = new THREE.Mesh(new THREE.BoxGeometry(0.7, 0.18, 0.7), mat); box.position.y = 0.09; obj.add(box);
// scene with backdrop + turntable in the same plain colour
const scene = new THREE.Scene();
const bdTex = (() => { const c = document.createElement("canvas"); c.width = c.height = 256; const x = c.getContext("2d");
  const gr = x.createRadialGradient(128, 110, 10, 128, 128, 190); gr.addColorStop(0, "#f2f2f0"); gr.addColorStop(1, "#c9c9c6");
  x.fillStyle = gr; x.fillRect(0, 0, 256, 256); const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t; })();
scene.background = bdTex;
const table = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 0.9, 0.04, 96), new THREE.MeshBasicMaterial({ color: 0xe6e6e3 }));
table.position.y = -0.02; scene.add(table); scene.add(obj);
scene.add(new THREE.HemisphereLight(0xffffff, 0x777777, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.4); sun.position.set(2, 3, 2.5); scene.add(sun);
const cam = new THREE.PerspectiveCamera(42, W / H, 0.05, 50); cam.position.set(0, 1.55, 3.0); cam.lookAt(0, 0.55, 0);
const white = new THREE.MeshBasicMaterial({ color: 0xffffff });
window.frame = (deg) => {
  obj.rotation.y = deg * Math.PI / 180;
  scene.background = bdTex; table.visible = true; scene.overrideMaterial = null;
  renderer.render(scene, cam); const rgb = renderer.domElement.toDataURL("image/jpeg", 0.93);
  scene.background = new THREE.Color(0x000000); table.visible = false; scene.overrideMaterial = white;
  renderer.render(scene, cam); const mask = renderer.domElement.toDataURL("image/png");
  scene.overrideMaterial = null;
  return [rgb, mask];
};
window.ready = true;
</script></body></html>'''


def main() -> int:
    from PIL import Image
    from playwright.sync_api import sync_playwright
    out = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 36
    (out / "gt").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        (t / "index.html").write_text(PAGE)
        os.symlink(ROOT / "ui" / "node_modules", t / "node_modules")
        h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(t))
        h.log_message = lambda *a, **k: None
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        with sync_playwright() as pw:
            br = pw.chromium.launch(executable_path=CHROME, args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            pg = br.new_page(viewport={"width": 820, "height": 620})
            pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/index.html")
            pg.wait_for_function("window.ready === true", timeout=30_000)
            for i in range(n):
                rgb, mask = pg.evaluate("(d) => window.frame(d)", 360.0 * i / n)
                (out / f"frame_{i:03d}.jpg").write_bytes(base64.b64decode(rgb.split(",", 1)[1]))
                m = Image.open(__import__("io").BytesIO(base64.b64decode(mask.split(",", 1)[1]))).convert("L")
                m.point(lambda v: 255 if v > 127 else 0).save(out / "gt" / f"frame_{i:03d}.png")
            br.close()
        srv.shutdown()
    print(f"wrote {n} frames to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
