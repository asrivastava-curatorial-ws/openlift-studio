"""Run an adapter whose upstream code names the 'cuda' device in a few places, on a PC without a GPU (tests only).

    python on_cpu.py <adapter.py> <spec.json>
"""
import runpy
import sys

import torch

for name in ("zeros", "ones", "empty", "arange", "linspace", "full"):
    real = getattr(torch, name)

    def patched(*a, _real=real, **k):
        if str(k.get("device", "")).startswith("cuda"):
            k["device"] = "cpu"
        return _real(*a, **k)
    setattr(torch, name, patched)
sys.argv = sys.argv[1:]
sys.path.insert(0, sys.argv[0].rsplit("/", 1)[0])
runpy.run_path(sys.argv[0], run_name="__main__")
