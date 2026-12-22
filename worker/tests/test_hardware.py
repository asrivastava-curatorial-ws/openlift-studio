"""Hardware profile, tiers, compatibility verdicts and live stats (2.0)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openlift_worker import compat, hardware
from openlift_worker.manifest import BackendManifest, load_manifests
from openlift_worker.pipelines import CATALOG


def prof(vram_gb=16.0, ram_gb=64.0, cc=8.6, platform="linux", nvidia=True, others=(), toolkits=("12.6",)):
    gpu = {"vendor": "nvidia", "index": 0, "name": "NVIDIA RTX A4000", "vram_mb": int(vram_gb * 1024),
           "compute_capability": cc, "driver": "580.196.07", "integrated": False, "backend": "cuda"} if nvidia else None
    gpus = ([gpu] if gpu else []) + list(others)
    p = {"os": {"platform": platform, "name": "Linux", "release": "6.8"}, "cpu": {"name": "Xeon", "threads": 16, "isa": ["avx2"]},
         "ram": {"total_gb": ram_gb, "available_gb": ram_gb / 2}, "gpus": gpus, "main_gpu": gpu,
         "vram_gb": vram_gb if gpu else 0.0, "tier": hardware.tier_for(vram_gb if gpu else 0.0),
         "backends": {"cuda": bool(gpu), "rocm": False, "xpu": False, "cpu": True},
         "cuda": {"toolkits": [{"version": v, "cuda_home": f"/usr/local/cuda-{v}"} for v in toolkits]}}
    return p


@pytest.mark.parametrize("vram, tier", [(0, "cpu"), (2, "cpu"), (4, "basic"), (6, "basic"), (8, "entry"), (11.99, "consumer"),
                                        (15.99, "consumer_plus"), (23.99, "professional"), (31.8, "advanced"),
                                        (47.5, "workstation"), (79.6, "enterprise"), (141, "enterprise")])
def test_tiers_follow_reported_card_sizes(vram, tier):
    assert hardware.tier_for(vram)["id"] == tier


def test_nvidia_smi_parsing(monkeypatch):
    monkeypatch.setattr(hardware.shutil, "which", lambda name: "/usr/bin/" + name)
    out = "0, NVIDIA RTX A4000, 16376, 812, 8.6, 580.196.07, 00000000:65:00.0\n1, NVIDIA GeForce RTX 3060, 12288, 3, 8.6, 580.196.07, 00000000:17:00.0\n"
    monkeypatch.setattr(hardware, "_run", lambda cmd, timeout=6: out if "--query-gpu" in " ".join(cmd) else None)
    g = hardware.nvidia_gpus()
    assert [x["name"] for x in g] == ["NVIDIA RTX A4000", "NVIDIA GeForce RTX 3060"]
    assert g[0]["vram_mb"] == 16376 and g[0]["compute_capability"] == 8.6 and g[1]["index"] == 1
    assert hardware.precisions(g[0], {"isa": []}) | {} == {"fp16": True, "bf16": True, "int8": True, "fp8": False,
                                                           "fp4": False, "tf32": True, "device": "gpu"}


def test_profile_detects_changes_and_acknowledges(tmp_path, monkeypatch):
    seq = [{"name": "Xeon", "threads": 8}, {"name": "Xeon", "threads": 8}, {"name": "Ryzen", "threads": 32}]
    monkeypatch.setattr(hardware, "nvidia_gpus", lambda: [])
    monkeypatch.setattr(hardware, "_sysfs_gpus", lambda: [])
    calls = {"n": 0}

    def cpu():
        c = seq[min(calls["n"], len(seq) - 1)]
        calls["n"] += 1
        return {**c, "arch": "x86_64", "cores": 4, "isa": []}
    monkeypatch.setattr(hardware, "cpu_info", cpu)
    p1 = hardware.profile(tmp_path, refresh=True)
    assert p1["changed"] is False and p1["tier"]["id"] == "cpu"
    assert hardware.profile(tmp_path, refresh=True)["changed"] is False
    p3 = hardware.profile(tmp_path, refresh=True)
    assert p3["changed"] is True and p3["previous"]["cpu"] == "Xeon"
    hardware.acknowledge(tmp_path)
    assert hardware.profile(tmp_path)["changed"] is False
    assert json.loads((tmp_path / "hardware.json").read_text())["summary"]["cpu"] == "Ryzen"


def test_stats_are_cached_and_complete(tmp_path):
    s = hardware.stats(tmp_path, max_age=0)
    assert set(s) >= {"cpu_percent", "ram", "gpus", "disk_free_gb"} and s["ram"]["total_gb"] > 0
    assert hardware.stats(tmp_path, max_age=60)["t"] == hardware.stats(tmp_path, max_age=60)["t"]


def m(**kw) -> BackendManifest:
    base = {"id": "x", "title": "X", "summary": "", "platforms": ["linux"], "requires_gpu": True,
            "min_vram_gb": 12, "recommended_vram_gb": 24, "min_ram_gb": 16}
    return BackendManifest.model_validate({**base, **kw})


def test_compat_verdicts():
    assert compat.evaluate(m(), prof(16))["status"] == "optimised"
    assert compat.evaluate(m(), prof(24))["status"] == "compatible"
    v = compat.evaluate(m(), prof(8))
    assert v["status"] == "insufficient_vram" and v["level"] == "err" and "12 GB" in v["label"]
    assert compat.evaluate(m(offload_min_vram_gb=6), prof(8))["status"] == "optimised"
    assert compat.evaluate(m(), prof(nvidia=False))["status"] == "unsupported_gpu"
    amd = {"vendor": "amd", "name": "AMD Radeon RX 7900 XTX", "vram_mb": 24576, "integrated": False}
    assert "Radeon" in " ".join(compat.evaluate(m(), prof(nvidia=False, others=[amd]))["reasons"])
    assert compat.evaluate(m(compute=["cuda", "cpu"]), prof(nvidia=False))["status"] == "slow"
    assert compat.evaluate(m(), prof(24, ram_gb=8))["status"] == "insufficient_ram"
    assert compat.evaluate(m(), prof(24, platform="windows"))["status"] == "unsupported_os"
    assert compat.evaluate(m(min_compute_capability=8.9), prof(24, cc=8.6))["status"] == "unsupported_gpu"
    cpu_tool = m(requires_gpu=False, min_vram_gb=0, recommended_vram_gb=0, min_ram_gb=4)
    assert compat.evaluate(cpu_tool, prof(nvidia=False))["status"] == "compatible"
    tk = m(min_vram_gb=0, recommended_vram_gb=0, steps=[{"type": "cuda_toolkit", "version": "12.4"}])
    assert compat.evaluate(tk, prof(16, toolkits=("12.0",)))["status"] == "missing_dependencies"
    assert compat.evaluate(tk, prof(16, toolkits=("12.0",)), installed=True)["status"] == "compatible"
    assert compat.evaluate(tk, prof(16, toolkits=("12.6",)))["status"] == "compatible"


def test_every_shipped_engine_is_described_and_validated_where_tested():
    ms = load_manifests()
    p16 = prof(15.99, ram_gb=64)
    page = Path(__file__).resolve().parents[2] / "ui" / "src" / "components" / "EnginesPage.tsx"
    sections = page.read_text("utf-8").split("const CATEGORY", 1)[1].split("};", 1)[0]
    for e in ms.values():
        assert e.capabilities, e.id
        assert f"{e.category}:" in sections or f'"{e.category}":' in sections, (e.id, e.category)   # else it is not listed
        assert compat.licence_class(e) in compat.LICENCE_LABEL, e.id
        v = compat.evaluate(e, p16, installed=True)
        assert v["ok"], (e.id, v)
        if e.validation.status == "validated":
            assert v["tested_here"] and e.validation.runs and e.validation.date, e.id
            for run in e.validation.runs:               # each run names the tools it exercised (shown per tool)
                assert run.get("pipelines") and set(run["pipelines"]) <= set(CATALOG), (e.id, run)
    assert compat.evaluate(ms["trellis2"], prof(8), installed=True)["status"] == "insufficient_vram"
    assert compat.evaluate(ms["llm"], prof(nvidia=False), installed=True)["status"] == "slow"
    assert compat.evaluate(ms["llm"], prof(4), installed=True)["status"] == "optimised"
