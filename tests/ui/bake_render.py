"""Baked normal maps and the GLB writer, checked end to end in three.js (Playwright + Chrome).

    python tests/ui/bake_render.py <cad env python>

1. A flat plate (2 triangles) gets a normal map baked from a detailed plate with a dome in the middle.
   The map must follow the glTF convention: right of the dome red > 128, above it green > 128.
2. The plate is written as GLB (PNG/JPEG, WebP, Draco + WebP) and rendered by three.js with a light from +X,
   then from +Y: the dome's right (top) half must be brighter than its left (bottom) half.
3. All variants must render the same picture (Draco attribute ids, WebP, UV flip) and log no errors.
"""

from __future__ import annotations

import functools
import http.server
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHROME = os.environ.get("CHROME", "/usr/bin/google-chrome")

MAKE = r'''
import json, sys
from pathlib import Path
import numpy as np, trimesh
from scipy.spatial import cKDTree
sys.path.insert(0, sys.argv[2])
import _bake, _glb
out = Path(sys.argv[1])
# detailed plate with a dome
n = 220
xs, ys = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
z = 0.08 * np.exp(-(((xs - 0.5) ** 2 + (ys - 0.5) ** 2) / (2 * 0.1 ** 2)))
V = np.stack([xs.ravel(), ys.ravel(), z.ravel()], 1)
idx = np.arange(n * n).reshape(n, n)
a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
F = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
high = trimesh.Trimesh(V, F, process=False)
cols = np.full((len(V), 4), 200, np.uint8)
high.visual = trimesh.visual.ColorVisuals(high, vertex_colors=cols)
pts, sc, sn = _bake.surface_samples(high, 600_000, _bake.mesh_colors)
tree = cKDTree(pts)
# the flat plate: 4 vertices, UV = xy (trimesh convention, v up)
LV = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
LF = np.array([[0, 1, 2], [0, 2, 3]])
UV = LV[:, :2].copy()
LN = np.tile([0.0, 0.0, 1.0], (4, 1))
color, normal, cover = _bake.bake(LV, LF, UV, LN, tree, sc, sn, 256)
normal.save(out / "normal.png")
res = {"cover": cover}
for name, fmt, draco in (("png", "png", False), ("jpeg", "jpeg", False), ("webp", "webp", False), ("draco", "webp", True)):
    info = _glb.write_glb(out / f"plate_{name}.glb", LV, LF, normals=LN, uvs=UV, base_image=color, normal_image=normal,
                          image_format=fmt, draco=draco, roughness=1.0)
    res[name] = info
print(json.dumps(res))
'''

PAGE = r'''<!doctype html><html><head><meta charset="utf-8">
<script type="importmap">{"imports":{"three":"./node_modules/three/build/three.module.js","three/addons/":"./node_modules/three/examples/jsm/"}}</script>
<style>body{margin:0;background:#000}canvas{display:block}</style></head><body>
<script type="module">
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { DRACOLoader } from "three/addons/loaders/DRACOLoader.js";
const renderer = new THREE.WebGLRenderer({ antialias: false, preserveDrawingBuffer: true });
renderer.setSize(256, 256); renderer.setPixelRatio(1);
document.body.appendChild(renderer.domElement);
const loader = new GLTFLoader();
const draco = new DRACOLoader(); draco.setDecoderPath("./draco/"); loader.setDRACOLoader(draco);
window.render = async (file, lx, ly) => {
  const scene = new THREE.Scene();
  const cam = new THREE.OrthographicCamera(0, 1, 1, 0, 0.01, 10); cam.position.set(0, 0, 2); cam.lookAt(0, 0, 0);
  const gltf = await loader.loadAsync(file);
  scene.add(gltf.scene);
  scene.add(new THREE.AmbientLight(0xffffff, 0.05));
  const l = new THREE.DirectionalLight(0xffffff, 3.0); l.position.set(lx, ly, 0.35); scene.add(l);
  renderer.render(scene, cam);
  return renderer.domElement.toDataURL("image/png");
};
window.ready = true;
</script></body></html>'''


def main() -> int:
    import base64
    from PIL import Image
    from playwright.sync_api import sync_playwright
    cad_py = sys.argv[1]
    results: list[tuple[str, bool, str]] = []

    def check(name, ok, detail=""):
        results.append((name, ok, detail))
        print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""), flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        info = json.loads(subprocess.run([cad_py, "-c", MAKE, str(t), str(ROOT / "adapters")], check=True,
                                         capture_output=True, text=True).stdout.strip().splitlines()[-1])
        nm = Image.open(t / "normal.png").convert("RGB")
        px = lambda x, y: nm.getpixel((int(x * 255), int((1 - y) * 255)))   # (x, y) in plate units
        r_right, g_right = px(0.6, 0.5)[0], px(0.6, 0.5)[1]
        r_left = px(0.4, 0.5)[0]
        g_up, g_down = px(0.5, 0.6)[1], px(0.5, 0.4)[1]
        check("normal map: right of the dome leans +X (red > 128)", r_right > 150 and r_left < 106, f"R right {r_right}, left {r_left}")
        check("normal map: above the dome leans +Y (green > 128)", g_up > 150 and g_down < 106, f"G up {g_up}, down {g_down}")
        check("normal map: flat away from the dome", abs(px(0.05, 0.05)[0] - 128) < 6 and px(0.05, 0.05)[2] > 245, str(px(0.05, 0.05)))
        (t / "index.html").write_text(PAGE)
        os.symlink(ROOT / "ui" / "node_modules", t / "node_modules")
        os.symlink(ROOT / "ui" / "public" / "draco", t / "draco")
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(t))
        handler.log_message = lambda *a, **k: None
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        errors: list[str] = []
        with sync_playwright() as pw:
            br = pw.chromium.launch(executable_path=CHROME, args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            page = br.new_page(viewport={"width": 300, "height": 300})
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(f"http://127.0.0.1:{srv.server_address[1]}/index.html")
            page.wait_for_function("window.ready === true", timeout=30_000)
            shots = {}
            for name in ("png", "jpeg", "webp", "draco"):
                for light, (lx, ly) in (("x", (1.0, 0.0)), ("y", (0.0, 1.0))):
                    data = page.evaluate("([f, x, y]) => window.render(f, x, y)", [f"plate_{name}.glb", lx, ly])
                    img = Image.open(io.BytesIO(base64.b64decode(data.split(",", 1)[1]))).convert("L")
                    shots[(name, light)] = img
                    W = img.width
                    if light == "x":
                        a = sum(img.getpixel((int(W * 0.58), y)) for y in range(int(W * 0.45), int(W * 0.55))) / (0.1 * W)
                        b = sum(img.getpixel((int(W * 0.42), y)) for y in range(int(W * 0.45), int(W * 0.55))) / (0.1 * W)
                        check(f"three.js {name}: light from +X brightens the dome's right side", a > b + 15, f"{a:.0f} vs {b:.0f}")
                    else:
                        a = sum(img.getpixel((x, int(W * 0.42))) for x in range(int(W * 0.45), int(W * 0.55))) / (0.1 * W)
                        b = sum(img.getpixel((x, int(W * 0.58))) for x in range(int(W * 0.45), int(W * 0.55))) / (0.1 * W)
                        check(f"three.js {name}: light from +Y brightens the dome's top side", a > b + 15, f"{a:.0f} vs {b:.0f}")
            import statistics
            ref = shots[("png", "x")]
            for name in ("jpeg", "webp", "draco"):
                diff = statistics.mean(abs(p - q) for p, q in zip(ref.tobytes(), shots[(name, "x")].tobytes()))
                check(f"{name} renders like the PNG version", diff < 4, f"mean |Δ| {diff:.2f}")
            br.close()
        srv.shutdown()
        errors = [e for e in errors if "favicon" not in e and "404" not in e]
        check("no console errors", not errors, "; ".join(errors[:3]))
        sizes = {k: v["bytes"] for k, v in info.items() if isinstance(v, dict)}
        check("Draco + WebP is the smallest file", sizes["draco"] <= min(sizes.values()), str(sizes))
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
