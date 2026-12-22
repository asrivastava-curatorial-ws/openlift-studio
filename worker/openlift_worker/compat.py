"""Can this PC run an engine? A plain verdict per engine for the Engine Manager and the tools.

Statuses (worst first): unsupported_os, unsupported_gpu, insufficient_vram, insufficient_ram,
missing_dependencies, slow, experimental, optimised, compatible (and external for programs we do not
install). ``level`` is the colour: err, warn, info, ok.
"""

from __future__ import annotations

import shutil

from . import hardware, system
from .manifest import BackendManifest

LEVEL = {"unsupported_os": "err", "unsupported_gpu": "err", "insufficient_vram": "err", "insufficient_ram": "err",
         "missing_dependencies": "warn", "slow": "warn", "experimental": "warn", "optimised": "info",
         "compatible": "ok", "external": "info"}
ORDER = ["unsupported_os", "unsupported_gpu", "insufficient_vram", "insufficient_ram", "missing_dependencies",
         "slow", "experimental", "optimised", "compatible", "external"]
LICENCE_LABEL = {"foss": "FOSS", "open-weight": "Open weights", "research-only": "Research only",
                 "non-commercial": "Non-commercial", "restricted": "Restricted licence", "unverified": "Licence unverified"}
PLATFORM_LABEL = {"linux": "Linux", "windows": "Windows", "macos": "macOS"}


def compute_of(m: BackendManifest) -> list[str]:
    return m.compute or (["cuda"] if m.requires_gpu else ["cpu"])


def licence_class(m: BackendManifest) -> str:
    if m.licence_class:
        return m.licence_class
    return "non-commercial" if m.non_commercial else "unverified"


def evaluate(m: BackendManifest, prof: dict, installed: bool = False) -> dict:
    """{"status", "level", "label", "reasons": [...], "tested_here", "tier"}"""
    found: list[tuple[str, str, str]] = []   # (status, short label, reason)
    tier = prof["tier"]["id"]
    plat = prof["os"]["platform"]
    gpu = prof.get("main_gpu") or {}
    vram = float(prof.get("vram_gb") or 0)
    ram = float(prof["ram"]["total_gb"] or 0)
    compute = compute_of(m)

    if m.external:
        found.append(("external", "External program", f"{m.title} is installed separately; set its path in Settings."))
    if plat not in m.platforms:
        names = " and ".join(PLATFORM_LABEL.get(p, p) for p in m.platforms)
        found.append(("unsupported_os", f"{names} only", f"{m.title} runs on {names} only for now."))

    nvidia = gpu.get("vendor") == "nvidia" and prof["backends"].get("cuda")
    if "cuda" in compute and nvidia:
        cc = gpu.get("compute_capability")
        if m.min_compute_capability and cc and cc < m.min_compute_capability:
            if "cpu" in compute:
                found.append(("slow", "Runs on CPU here", f"This GPU (compute {cc}) is too old for {m.title}'s GPU code "
                              f"(needs {m.min_compute_capability}+), so it runs on the CPU: much slower."))
            else:
                found.append(("unsupported_gpu", "GPU too old", f"Needs an NVIDIA GPU with compute capability "
                              f"{m.min_compute_capability} or newer; this {gpu.get('name')} has {cc}."))
        if m.min_vram_gb and vram + 0.5 < m.min_vram_gb:
            if m.offload_min_vram_gb is not None and vram + 0.5 >= m.offload_min_vram_gb:
                found.append(("optimised", "Works with offloading", f"Needs {m.min_vram_gb:g} GB of VRAM for full speed; "
                              f"this GPU has {vram:.0f} GB, so parts are kept in system RAM (slower)."))
            elif "cpu" in compute:
                found.append(("slow", "Runs on CPU here", f"Needs {m.min_vram_gb:g} GB of VRAM for the GPU; this one has "
                              f"{vram:.0f} GB, so it runs on the CPU: much slower."))
            else:
                found.append(("insufficient_vram", f"Needs {m.min_vram_gb:g} GB VRAM",
                              f"Needs at least {m.min_vram_gb:g} GB of GPU memory; this {gpu.get('name')} has {vram:.0f} GB."))
        elif m.recommended_vram_gb and vram + 0.5 < m.recommended_vram_gb:
            found.append(("optimised", "Works with memory saving", f"Runs with memory-saving settings here "
                          f"({vram:.0f} GB; {m.recommended_vram_gb:g} GB recommended)."))
    elif "cpu" in compute:
        if "cuda" in compute:
            found.append(("slow", "CPU only here", "No NVIDIA GPU found: it runs on the CPU, which is much slower."))
    else:
        other = [g for g in prof.get("gpus", []) if g.get("vendor") in ("amd", "intel")]
        extra = (f" This PC's {other[0]['name']} is not supported by this engine yet." if other else "")
        found.append(("unsupported_gpu", "Needs an NVIDIA GPU", f"{m.title} needs an NVIDIA GPU (CUDA).{extra}"))

    if m.min_ram_gb and ram + 1 < m.min_ram_gb:
        found.append(("insufficient_ram", f"Needs {m.min_ram_gb:g} GB RAM",
                      f"Needs at least {m.min_ram_gb:g} GB of system RAM; this PC has {ram:.0f} GB."))
    elif m.recommended_ram_gb and ram + 1 < m.recommended_ram_gb:
        found.append(("optimised", "Tight on RAM", f"{m.recommended_ram_gb:g} GB of system RAM recommended; this PC has {ram:.0f} GB."))

    if not installed and not m.external:
        need = [s.version for s in m.steps if s.type == "cuda_toolkit" and s.version and
                (s.when is None or s.when.torch_variant is None or "cuda" in s.when.torch_variant)]
        if (m.needs_cuda_toolkit or need) and nvidia:
            want = max(need, key=system._version_tuple) if need else None
            have = [t for t in prof["cuda"].get("toolkits") or [] if want is None or system.cuda_meets(t["version"], want)]
            if not have:
                found.append(("missing_dependencies", f"Needs CUDA toolkit {want or ''}".strip(),
                              f"Installing builds GPU code and needs the CUDA toolkit {want or '12.x'} or newer "
                              "(Linux: sudo apt install cuda-toolkit-12-6 from NVIDIA's repository)."))
        if any(s.type == "git" for s in m.steps) and not shutil.which("git"):
            found.append(("missing_dependencies", "Needs git", "Installing fetches pinned sources and needs git."))

    tested_here = m.validation.status == "validated" and tier in m.validation.tiers
    if m.validation.status == "experimental":
        found.append(("experimental", "Experimental", "Works in testing but may fail on some inputs."))
    if not found:
        found.append(("compatible", "Compatible", ""))
    status, label, _ = min(found, key=lambda f: ORDER.index(f[0]))
    reasons = [r for _, _, r in sorted(found, key=lambda f: ORDER.index(f[0])) if r]
    if not tested_here and not m.external:
        reasons.append(f"Not yet tested on a {hardware.tier_label(tier)} PC." if m.validation.status == "validated"
                       else "Not yet tested on real hardware by the OpenLift team.")
    return {"status": status, "level": LEVEL[status], "label": label, "reasons": reasons,
            "ok": LEVEL[status] != "err", "tested_here": tested_here, "tier": tier}


def worst(verdicts: list[dict]) -> dict | None:
    if not verdicts:
        return None
    return min(verdicts, key=lambda v: ORDER.index(v["status"]))
