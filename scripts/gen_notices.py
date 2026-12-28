#!/usr/bin/env python3
"""Regenerate THIRD_PARTY_NOTICES.md from the backend manifests (run after changing a manifest)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKENDS = ROOT / "worker" / "openlift_worker" / "backends"

BUNDLED = [
    ("uv (bundled package manager)", "0.11.32", "MIT OR Apache-2.0", "https://github.com/astral-sh/uv"),
    ("Tauri and its plugins (dialog, opener, single-instance)", "2.x", "MIT OR Apache-2.0", "https://tauri.app"),
    ("Preact", "10.x", "MIT", "https://github.com/preactjs/preact"),
    ("three.js", "0.180.0", "MIT", "https://github.com/mrdoob/three.js"),
    ("Spark (Gaussian splat renderer)", "2.4.0", "MIT", "https://github.com/sparkjsdev/spark"),
    ("Draco decoder", "three.js 0.180.0 copy", "Apache-2.0", "https://github.com/google/draco"),
    ("Basis Universal transcoder", "three.js 0.180.0 copy", "Apache-2.0", "https://github.com/BinomialLLC/basis_universal"),
    ("meshoptimizer decoder", "three.js 0.180.0 copy", "MIT", "https://github.com/zeux/meshoptimizer"),
    ("JetBrains Mono (via @fontsource)", "5.x", "OFL-1.1", "https://github.com/JetBrains/JetBrainsMono"),
    ("Noto Sans, Noto Sans Devanagari, Noto Sans Kannada (exhibit viewer, via @fontsource)", "5.x", "OFL-1.1",
     "https://github.com/notofonts"),
    ("YuNet face detector (keeps photos of people from being redrawn)", "2023mar", "MIT",
     "https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet"),
]
CORE_PY = [
    ("FastAPI / Starlette", "MIT / BSD-3-Clause"), ("Uvicorn", "BSD-3-Clause"), ("Pydantic", "MIT"),
    ("huggingface_hub", "Apache-2.0"), ("psutil", "BSD-3-Clause"), ("httpx / httpcore", "BSD-3-Clause"),
    ("anyio", "MIT"), ("PyYAML", "MIT"), ("tqdm", "MPL-2.0 AND MIT"), ("filelock", "Unlicense"),
]


def main() -> None:
    manifests = [json.loads(p.read_text()) for p in sorted(BACKENDS.glob("*.json"))]
    out: list[str] = []
    w = out.append
    w("# Third-party notices\n")
    w("OpenLift Studio is free software under the GNU General Public License v3.0 or later (see LICENSE).\n")
    w("The installer contains only OpenLift's own code and the components listed under *Bundled*. The research")
    w("projects and model weights listed under *Installed on demand* are **not** shipped with OpenLift: when you")
    w("install an engine in the Engines page, OpenLift downloads them from their original publishers (GitHub, PyPI,")
    w("Hugging Face) at the pinned versions shown, without modifying them. Each keeps its own licence, which you")
    w("accept by installing it. Entries marked **non-commercial** may not be used for commercial work without a")
    w("separate licence from their owners.\n")
    w("## Bundled\n")
    w("| Component | Version | Licence |")
    w("|---|---|---|")
    for name, ver, lic, url in BUNDLED:
        w(f"| [{name}]({url}) | {ver} | {lic} |")
    w("")
    w("Worker runtime (installed into the private Python environment on first start, from PyPI with pinned")
    w("hashes — see `worker/requirements-core.txt`): " + ", ".join(f"{n} ({l})" for n, l in CORE_PY) + ".\n")
    w("## Installed on demand\n")
    for m in manifests:
        flag = " — **non-commercial parts**" if m.get("non_commercial") else ""
        ext = " (external program you install yourself)" if m.get("external") else ""
        w(f"### {m['title']}{ext}{flag}\n")
        if m.get("license_notes"):
            w(m["license_notes"] + "\n")
        w("| Project | Version | Licence |")
        w("|---|---|---|")
        for u in m.get("upstream", []):
            w(f"| [{u['name']}]({u['url']}) | {u.get('version') or '—'} | {u.get('license') or '—'} |")
        if m.get("models"):
            w("")
            w("| Weights | Source | Licence |")
            w("|---|---|---|")
            for s in m["models"]:
                url = s.get("url") or (s.get("adapter_args") or {}).get("url")
                src = (f"[{s['repo']}](https://huggingface.co/{s['repo']})" if s.get("repo")
                       else f"[{url.split('/')[2]}]({url})" if url else "upstream release")
                lic = s.get("license") or "—"
                if "non-commercial" in lic.lower():
                    lic = lic.replace("(non-commercial)", "(**non-commercial**)")
                elif "BY-NC" in lic.upper():
                    lic += " (**non-commercial**)"
                gated = " (gated: accept on Hugging Face)" if s.get("gated") and "gated" not in s["title"].lower() else ""
                opt = "" if s.get("required", True) else " (optional)"
                w(f"| {s['title']}{opt}{gated} | {src} | {lic} |")
        w("")
    (ROOT / "THIRD_PARTY_NOTICES.md").write_text("\n".join(out))
    print(f"wrote THIRD_PARTY_NOTICES.md ({len(manifests)} tools)")


if __name__ == "__main__":
    main()
