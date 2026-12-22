"""Hardware capability profile: what this PC can run, and live usage for the status bar.

The profile covers CPU (model, cores, instruction sets), RAM, every GPU we can see (NVIDIA through
nvidia-smi; AMD and Intel from the kernel's sysfs on Linux or from Windows' video-controller list),
compute backends, the precisions the main GPU supports, storage and CUDA. It maps the main GPU to a
hardware tier (CPU only … Enterprise 80 GB+), which the Engine Manager uses to say what fits.
Detection never raises: a missing tool just leaves that part empty.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import system

# id, label, lower bound of the main GPU's memory in GiB. Cards report a little under their nominal
# size (an RTX A4000 shows 16376 MiB = 15.99 GiB), so each bound sits below the nominal size.
TIERS: list[tuple[str, str, float]] = [
    ("cpu", "CPU only", 0.0),
    ("basic", "Basic · 4–6 GB", 3.5),
    ("entry", "Entry AI · 8 GB", 7.0),
    ("consumer", "Consumer · 12 GB", 10.0),
    ("consumer_plus", "Consumer Plus · 16 GB", 14.0),
    ("professional", "Professional · 24 GB", 20.0),
    ("advanced", "Advanced · 32 GB", 28.0),
    ("workstation", "Workstation · 48 GB", 40.0),
    ("enterprise", "Enterprise · 80 GB+", 64.0),
]
TIER_IDS = [t[0] for t in TIERS]
PCI_VENDORS = {"0x10de": "nvidia", "0x1002": "amd", "0x1022": "amd", "0x8086": "intel"}


def tier_for(vram_gb: float | None) -> dict:
    tid, label = TIERS[0][0], TIERS[0][1]
    for t, lab, lo in TIERS:
        if (vram_gb or 0.0) >= lo:
            tid, label = t, lab
    return {"id": tid, "label": label}


def tier_label(tid: str) -> str:
    return next((lab for t, lab, _ in TIERS if t == tid), tid)


def _run(cmd: list[str], timeout: float = 6) -> str | None:
    try:
        kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}  # CREATE_NO_WINDOW
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def _num(s: str) -> float | None:
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------------------------ CPU / RAM
def cpu_info() -> dict:
    name, flags = "", set()
    if sys.platform.startswith("linux"):
        try:
            txt = Path("/proc/cpuinfo").read_text(errors="replace")
            m = re.search(r"^(?:model name|Model|Hardware)\s*:\s*(.+)$", txt, re.M)
            name = m.group(1) if m else ""
            f = re.search(r"^(?:flags|Features)\s*:\s*(.+)$", txt, re.M)
            flags = set(f.group(1).split()) if f else set()
        except OSError:
            pass
    elif sys.platform == "darwin":
        name = (_run(["sysctl", "-n", "machdep.cpu.brand_string"]) or "").strip()
    elif sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                name = winreg.QueryValueEx(k, "ProcessorNameString")[0]
        except OSError:
            pass
    name = re.sub(r"\s+", " ", name or platform.processor() or "").strip()
    try:
        import psutil
        cores = psutil.cpu_count(logical=False)
    except Exception:
        cores = None
    isa = [f for f in ("sse4_2", "avx", "avx2", "fma", "f16c", "avx512f", "avx512_bf16", "amx_tile", "asimd", "sve")
           if f in flags]
    return {"name": name or "unknown CPU", "arch": platform.machine(), "cores": cores, "threads": os.cpu_count(),
            "isa": isa}


def ram_info() -> dict:
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {"total_gb": round(vm.total / 1024**3, 1), "available_gb": round(vm.available / 1024**3, 1)}
    except Exception:
        return {"total_gb": 0.0, "available_gb": 0.0}


# ----------------------------------------------------------------------------------------- GPUs
def nvidia_gpus() -> list[dict]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    out = _run([exe, "--query-gpu=index,name,memory.total,memory.used,compute_cap,driver_version,pci.bus_id",
                "--format=csv,noheader,nounits"])
    if out is None:  # older drivers do not know compute_cap
        out = _run([exe, "--query-gpu=index,name,memory.total,memory.used,driver_version,pci.bus_id",
                    "--format=csv,noheader,nounits"])
        if out:
            out = "\n".join(",".join(p[:4] + ["", *p[4:]]) for p in
                            ([x.strip() for x in line.split(",")] for line in out.strip().splitlines()))
    gpus = []
    for line in (out or "").strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 7:
            continue
        idx, total = _num(p[0]), _num(p[2])
        if idx is None or total is None:
            continue
        gpus.append({"vendor": "nvidia", "index": int(idx), "name": p[1], "vram_mb": int(total),
                     "vram_used_mb": int(_num(p[3]) or 0), "compute_capability": _num(p[4]), "driver": p[5],
                     "bus": p[6], "backend": "cuda", "integrated": False})
    return gpus


def cuda_driver_version() -> str | None:
    """CUDA version the driver supports (nvidia-smi's banner), e.g. "13.0"."""
    exe = shutil.which("nvidia-smi")
    out = _run([exe]) if exe else None
    m = re.search(r"CUDA Version:\s*([\d.]+)", out or "")
    return m.group(1) if m else None


def _sysfs_gpus() -> list[dict]:
    """AMD and Intel GPUs on Linux, from /sys/class/drm (NVIDIA comes from nvidia-smi)."""
    found = []
    base = Path("/sys/class/drm")
    if not base.is_dir():
        return found
    for card in sorted(base.glob("card[0-9]*")):
        if "-" in card.name:
            continue
        dev = card / "device"
        try:
            vendor = PCI_VENDORS.get((dev / "vendor").read_text().strip().lower())
            device = (dev / "device").read_text().strip().lower()
        except OSError:
            continue
        if vendor in (None, "nvidia"):
            continue
        vram = None
        for f in ("mem_info_vram_total", "lmem_total_bytes"):
            try:
                vram = int((dev / f).read_text().strip()) // (1024 * 1024)
                break
            except (OSError, ValueError):
                continue
        try:
            name = (dev / "product_name").read_text().strip()
        except OSError:
            name = ""
        integrated = vram is None or vram < 2048
        found.append({"vendor": vendor, "index": None, "name": name or f"{vendor.upper()} GPU ({device})",
                      "vram_mb": vram, "vram_used_mb": None, "compute_capability": None, "driver": None,
                      "bus": card.name, "integrated": integrated,
                      "backend": {"amd": "rocm", "intel": "xpu"}[vendor]})
    return found


def _windows_gpus() -> list[dict]:
    out = _run(["powershell", "-NoProfile", "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterCompatibility | ConvertTo-Json"],
               timeout=10)
    try:
        items = json.loads(out) if out else []
    except ValueError:
        return []
    items = items if isinstance(items, list) else [items]
    found = []
    for it in items:
        name = str(it.get("Name") or "")
        low = (name + " " + str(it.get("AdapterCompatibility") or "")).lower()
        vendor = "amd" if ("amd" in low or "radeon" in low) else "intel" if "intel" in low else None
        if vendor:  # VRAM is not reported reliably here (32-bit field)
            found.append({"vendor": vendor, "index": None, "name": name, "vram_mb": None, "vram_used_mb": None,
                          "compute_capability": None, "driver": None, "bus": None,
                          "integrated": vendor == "intel" and "arc" not in low,
                          "backend": {"amd": "rocm", "intel": "xpu"}[vendor]})
    return found


def precisions(gpu: dict | None, cpu: dict) -> dict:
    """What the main GPU (else the CPU) can compute natively. FP8 needs Ada/Hopper or newer: on an
    Ampere card such as the RTX A4000, FP8 weights save memory but give no speed-up."""
    if gpu and gpu.get("vendor") == "nvidia" and gpu.get("compute_capability"):
        cc = gpu["compute_capability"]
        return {"fp16": cc >= 5.3, "bf16": cc >= 8.0, "int8": cc >= 6.1, "fp8": cc >= 8.9, "fp4": cc >= 10.0,
                "tf32": cc >= 8.0, "device": "gpu"}
    isa = set(cpu.get("isa") or [])
    return {"fp16": "f16c" in isa or "asimd" in isa, "bf16": bool({"avx512_bf16", "amx_tile"} & isa),
            "int8": True, "fp8": False, "fp4": False, "tf32": False, "device": "cpu"}


# -------------------------------------------------------------------------------- the profile
_lock = threading.Lock()
_cache: dict = {}


def detect(storage: Path | None = None, gpu_index: int = 0, cuda_home: str = "") -> dict:
    cpu = cpu_info()
    nv = nvidia_gpus()
    others = _sysfs_gpus() if sys.platform.startswith("linux") else _windows_gpus() if sys.platform == "win32" else []
    gpus = nv + others
    main = next((g for g in nv if g["index"] == gpu_index), nv[0] if nv else None)
    if main is None:  # an AMD/Intel card with known dedicated memory still sets the tier
        dedicated = [g for g in others if g.get("vram_mb") and not g.get("integrated")]
        main = max(dedicated, key=lambda g: g["vram_mb"]) if dedicated else None
    vram_gb = round((main or {}).get("vram_mb", 0) / 1024, 2) if main and main.get("vram_mb") else 0.0
    backends = {
        "cuda": bool(nv),
        "rocm": any(g["vendor"] == "amd" for g in others) and (Path("/opt/rocm").exists() or bool(shutil.which("rocminfo"))),
        "xpu": any(g["vendor"] == "intel" for g in others) and bool(shutil.which("sycl-ls") or shutil.which("xpu-smi")),
        "cpu": True,
    }
    disk = {}
    for label, p in (("storage", storage),):
        if p:
            try:
                u = shutil.disk_usage(p)
                disk[label] = {"path": str(p), "free_gb": round(u.free / 1024**3, 1), "total_gb": round(u.total / 1024**3, 1)}
            except OSError:
                disk[label] = {"path": str(p), "free_gb": None, "total_gb": None}
    tier = tier_for(vram_gb if main and (main.get("vendor") == "nvidia" or not main.get("integrated")) else 0.0)
    prof = {
        "os": {"name": platform.system(), "release": platform.release(), "platform": system.platform_key(),
               "version": platform.version()[:120]},
        "cpu": cpu, "ram": ram_info(), "gpus": gpus, "main_gpu": main, "vram_gb": vram_gb, "tier": tier,
        "backends": backends, "precision": precisions(main, cpu), "multi_gpu": len(nv) > 1,
        "cuda": {"driver_supports": cuda_driver_version() if nv else None,
                 "toolkits": system.list_system_cudas(cuda_home)},
        "disk": disk, "detected_at": time.time(),
    }
    prof["signature"] = signature(prof)
    return prof


def signature(prof: dict) -> str:
    key = {"cpu": prof["cpu"]["name"], "threads": prof["cpu"]["threads"], "ram": round(prof["ram"]["total_gb"]),
           "gpus": sorted(f"{g['vendor']}|{g['name']}|{round((g.get('vram_mb') or 0) / 1024)}" for g in prof["gpus"])}
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def profile(data_dir: Path, storage: Path | None = None, gpu_index: int = 0, cuda_home: str = "",
            refresh: bool = False) -> dict:
    """The cached profile, with ``changed`` set when the hardware differs from what was seen last
    (``hardware.json`` in the data folder; acknowledge() records the new one)."""
    with _lock:
        if refresh or not _cache.get("profile") or _cache.get("args") != (str(storage), gpu_index, cuda_home):
            _cache["profile"] = detect(storage, gpu_index, cuda_home)
            _cache["args"] = (str(storage), gpu_index, cuda_home)
        prof = dict(_cache["profile"])
    seen = _read_seen(data_dir)
    if not seen:
        _write_seen(data_dir, prof)
        prof["changed"] = False
    else:
        prof["changed"] = seen.get("signature") != prof["signature"]
        prof["previous"] = seen.get("summary") if prof["changed"] else None
    return prof


def acknowledge(data_dir: Path) -> None:
    with _lock:
        prof = _cache.get("profile")
    if prof:
        _write_seen(data_dir, prof)


def summary(prof: dict) -> dict:
    g = prof.get("main_gpu") or {}
    return {"gpu": g.get("name"), "vram_gb": prof.get("vram_gb"), "driver": g.get("driver"),
            "tier": prof["tier"]["id"], "cpu": prof["cpu"]["name"], "ram_gb": prof["ram"]["total_gb"],
            "os": f"{prof['os']['name']} {prof['os']['release']}"}


def _read_seen(data_dir: Path) -> dict | None:
    try:
        return json.loads((Path(data_dir) / "hardware.json").read_text("utf-8"))
    except (OSError, ValueError):
        return None


def _write_seen(data_dir: Path, prof: dict) -> None:
    try:
        Path(data_dir).mkdir(parents=True, exist_ok=True)
        (Path(data_dir) / "hardware.json").write_text(json.dumps(
            {"signature": prof["signature"], "summary": summary(prof), "seen_at": time.time()}, indent=1), "utf-8")
    except OSError:
        pass


# ------------------------------------------------------------------------------- live usage
_stats_lock = threading.Lock()
_stats_cache: dict = {"t": 0.0, "value": None}


def nvidia_usage() -> list[dict]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    out = _run([exe, "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits"], timeout=4)
    rows = []
    for line in (out or "").strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 5 and _num(p[0]) is not None:
            rows.append({"index": int(_num(p[0])), "util": _num(p[1]), "vram_used_mb": _num(p[2]),
                         "vram_total_mb": _num(p[3]), "temp_c": _num(p[4])})
    return rows


def stats(storage: Path | None = None, max_age: float = 1.5) -> dict:
    """Live CPU, RAM, GPU and disk use (cached briefly so several windows can poll)."""
    with _stats_lock:
        now = time.time()
        if _stats_cache["value"] is not None and now - _stats_cache["t"] < max_age:
            return _stats_cache["value"]
        try:
            import psutil
            vm = psutil.virtual_memory()
            ram = {"used_gb": round((vm.total - vm.available) / 1024**3, 1), "total_gb": round(vm.total / 1024**3, 1)}
            cpu = psutil.cpu_percent(interval=None)
        except Exception:
            ram, cpu = {"used_gb": None, "total_gb": None}, None
        free = None
        if storage:
            try:
                free = round(shutil.disk_usage(storage).free / 1024**3, 1)
            except OSError:
                pass
        value = {"t": now, "cpu_percent": cpu, "ram": ram, "gpus": nvidia_usage(), "disk_free_gb": free}
        _stats_cache.update(t=now, value=value)
        return value


class PeakSampler:
    """Samples GPU memory in use (whole card) and system RAM in use while a job runs."""

    def __init__(self, gpu_index: int = 0, interval: float = 2.0):
        self.gpu_index = gpu_index
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.gpu_base = self.gpu_peak = None
        self.ram_base = self.ram_peak = None
        self.samples = 0

    def _sample(self) -> None:
        g = next((x for x in nvidia_usage() if x["index"] == self.gpu_index), None)
        if g and g.get("vram_used_mb") is not None:
            v = g["vram_used_mb"]
            self.gpu_base = v if self.gpu_base is None else self.gpu_base
            self.gpu_peak = v if self.gpu_peak is None else max(self.gpu_peak, v)
        try:
            import psutil
            vm = psutil.virtual_memory()
            r = (vm.total - vm.available) / 1024**3
            self.ram_base = r if self.ram_base is None else self.ram_base
            self.ram_peak = r if self.ram_peak is None else max(self.ram_peak, r)
        except Exception:
            pass
        self.samples += 1

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def start(self) -> "PeakSampler":
        self._sample()
        self._thread = threading.Thread(target=self._loop, name="openlift-peak", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.interval + 6)
        self._sample()
        out = {"samples": self.samples}
        if self.gpu_peak is not None:
            out.update(gpu_mem_peak_mb=int(self.gpu_peak), gpu_mem_before_mb=int(self.gpu_base or 0),
                       gpu_mem_job_mb=int(max(0, self.gpu_peak - (self.gpu_base or 0))))
        if self.ram_peak is not None:
            out.update(ram_peak_gb=round(self.ram_peak, 1), ram_before_gb=round(self.ram_base or 0, 1),
                       ram_job_gb=round(max(0.0, self.ram_peak - (self.ram_base or 0)), 1))
        return out
