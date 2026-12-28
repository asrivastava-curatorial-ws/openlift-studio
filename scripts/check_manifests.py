#!/usr/bin/env python3
"""Resolve every tool's pinned Python dependencies against the package index, for Linux and Windows,
without installing anything (uv pip compile). Catches conflicting pins — e.g. a package version
that needs numpy 2 in an environment pinned to numpy < 2 — before a user's install fails.

    python3 scripts/check_manifests.py [--upstream .upstream] [--only gsplat,iw3]

PyTorch is resolved from PyPI at the same version as the CUDA wheels (identical metadata apart from
the CUDA libraries). Steps that install without dependencies, build from source, or use an index
that cannot be reached are listed as skipped. Exit code 1 if any environment fails to resolve.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKENDS = ROOT / "worker" / "openlift_worker" / "backends"
PLATFORMS = {"linux": "x86_64-manylinux_2_35", "windows": "x86_64-pc-windows-msvc"}  # Ubuntu 22.04+ / Windows 10+


def applies(when: dict | None, platform: str, variant: str) -> bool:
    if not when:
        return True
    if "platform" in when and platform not in when["platform"]:
        return False
    if "torch_variant" in when and variant not in when["torch_variant"]:
        return False
    return True  # gpu_cc_min / gpu_cc_max: only pick between no-deps wheels


def requirements(m: dict, platform: str, variant: str, upstream: Path) -> tuple[list[str], list[str]]:
    reqs: list[str] = []
    skipped: list[str] = []
    layered = bool(m.get("base"))
    if layered:                          # an engine on top of another one: its few packages must fit the other's
        reqs, skipped = requirements(json.loads((BACKENDS / f"{m['base']}.json").read_text()), platform, variant, upstream)
        skipped = [f"{s} [{m['base']}]" for s in skipped]
    for st in m.get("steps", []):
        if not applies(st.get("when"), platform, variant) or (st.get("platforms") and platform not in st["platforms"]):
            continue
        t = st.get("type")
        if t == "torch":
            for name in ("torch", "torchvision", "torchaudio"):
                if st.get(name):
                    reqs.append(f"{name}=={st[name]}")
        elif t == "pip":
            pk = [p.replace("{src}", str(upstream)) for p in st.get("packages", [])]
            if st.get("no_deps") and not (layered and all("==" in p for p in pk)):
                skipped.append(f"{st.get('title')} (installed without dependencies)")
                continue
            if st.get("no_build_isolation"):
                skipped.append(f"{st.get('title')} (compiled against the environment's own PyTorch)")
                continue
            if st.get("index_url") == "@torch" or st.get("find_links"):
                skipped.append(f"{st.get('title')} (from {st.get('find_links') or 'the PyTorch index'})")
                continue
            it = iter(pk)
            for p in it:
                if p == "-r":
                    reqs.append("-r " + next(it))
                else:
                    reqs.append(p)
        elif t == "pip_local":
            skipped.append(f"{st.get('title')} (built from source)")
    reqs += list(m.get("top_up", []))   # added to installed environments later; must fit the same pins
    return reqs, skipped


def compile_reqs(uv: str, reqs: list[str], python: str, platform: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        rf = Path(td) / "requirements.in"
        rf.write_text("\n".join(reqs) + "\n")
        cmd = [uv, "pip", "compile", str(rf), "--python-version", python, "--python-platform", PLATFORMS[platform],
               "--no-header", "--quiet", "--no-annotate", "-o", str(Path(td) / "out.txt")]
        r = subprocess.run(cmd, capture_output=True, text=True)
        out = (Path(td) / "out.txt").read_text() if r.returncode == 0 else r.stderr
        return r.returncode == 0, out


# Releases that need NumPy 2 at runtime without saying so in their metadata, so a resolver happily pairs them
# with numpy 1.x and the import fails later ("pyarrow requires NumPy 2.0 or newer": IndicF5, 2.3.0 GPU run).
# The first version of each that does; checked by importing the wheels with numpy 1.26.4.
NUMPY2_AT_RUNTIME = {"pyarrow": (26, 0, 0)}


def runtime_conflicts(pins: dict[str, str]) -> list[str]:
    """Resolved pins that pass the resolver but fail to import beside numpy 1.x."""
    def ver(v: str) -> tuple[int, ...]:
        return tuple(int(x) for x in v.split("+")[0].split(".")[:3] if x.isdigit())
    if not pins.get("numpy") or ver(pins["numpy"])[:1] != (1,):
        return []
    return [f"{name} {pins[name]} needs NumPy 2 at runtime (pin {name} below {'.'.join(map(str, first))})"
            for name, first in NUMPY2_AT_RUNTIME.items() if name in pins and ver(pins[name]) >= first]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default=str(ROOT / ".upstream"), help="pinned upstream checkouts (scripts/fetch_upstream.sh)")
    ap.add_argument("--only", default="", help="comma-separated tool ids")
    ap.add_argument("--variant", default="cuda", choices=["cuda", "cpu", "pypi"])
    a = ap.parse_args()
    uv = shutil.which("uv") or shutil.which("openlift-uv")
    if not uv:
        print("uv is required", file=sys.stderr)
        return 2
    only = {x for x in a.only.split(",") if x}
    failed = 0
    for f in sorted(BACKENDS.glob("*.json")):
        m = json.loads(f.read_text())
        if m.get("external") or (only and m["id"] not in only):
            continue
        for platform in ("linux", "windows"):
            if platform not in m.get("platforms", ["linux", "windows"]):
                continue
            src = Path(a.upstream).resolve()
            reqs, skipped = requirements(m, platform, a.variant, src)
            if any(r.startswith("-r ") and not Path(r[3:]).exists() for r in reqs):
                print(f"SKIP  {m['id']:10s} {platform:7s} needs upstream sources (scripts/fetch_upstream.sh)")
                continue
            ok, out = compile_reqs(uv, reqs, m.get("python", "3.11"), platform)
            if ok:
                pins = {ln.split("==")[0]: ln.split("==")[1] for ln in out.splitlines() if "==" in ln and not ln.startswith("#")}
                key = ", ".join(f"{k} {pins[k]}" for k in ("torch", "numpy") if k in pins)
                problems = runtime_conflicts(pins)
                if problems:
                    failed += 1
                    print(f"FAIL  {m['id']:10s} {platform:7s} resolves, but will not import:\n"
                          + "\n".join("      " + x for x in problems))
                else:
                    print(f"OK    {m['id']:10s} {platform:7s} {len(pins):3d} packages ({key})")
            else:
                failed += 1
                print(f"FAIL  {m['id']:10s} {platform:7s}\n" + "\n".join("      " + ln for ln in out.strip().splitlines()))
            for s in skipped:
                print(f"      · skipped: {s}")
    print("all environments resolve" if not failed else f"{failed} environment(s) do not resolve")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
