"""Pins that resolve but fail at import time.

pyarrow 26+ needs NumPy 2 at runtime without declaring it, so an environment pinned to numpy 1.x that pulls
in pyarrow (through `datasets`) must pin it below 26: in the 2.3.0 GPU run IndicF5's verification failed with
"pyarrow requires NumPy 2.0 or newer, found 1.26.4". scripts/check_manifests.py checks resolved sets too.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

BACKENDS = Path(__file__).resolve().parents[1] / "openlift_worker" / "backends"
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def pinned(m: dict) -> dict[str, str]:
    out = {}
    for st in m.get("steps", []):
        for pkg in st.get("packages", []) if st.get("type") == "pip" else []:
            if "==" in pkg and not pkg.startswith("{"):
                name, v = pkg.split("==", 1)
                out[name.strip().lower()] = v.strip()
    return out


def test_numpy1_environments_that_pull_in_pyarrow_pin_a_numpy1_pyarrow():
    for f in sorted(BACKENDS.glob("*.json")):
        m = json.loads(f.read_text())
        pins = pinned(m)
        if not pins.get("numpy", "").startswith("1.") or not ({"datasets", "pyarrow"} & set(pins)):
            continue
        assert "pyarrow" in pins, f"{m['id']}: pin pyarrow (< 26) next to numpy {pins['numpy']}"
        major = int(pins["pyarrow"].split(".")[0])
        assert major < 26, f"{m['id']}: pyarrow {pins['pyarrow']} needs NumPy 2 at runtime"


def test_the_resolver_check_flags_numpy2_only_releases():
    spec = importlib.util.spec_from_file_location("check_manifests", SCRIPTS / "check_manifests.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.runtime_conflicts({"numpy": "1.26.4", "pyarrow": "27.0.0"}) == [
        "pyarrow 27.0.0 needs NumPy 2 at runtime (pin pyarrow below 26.0.0)"]
    assert mod.runtime_conflicts({"numpy": "1.26.4", "pyarrow": "25.0.0"}) == []
    assert mod.runtime_conflicts({"numpy": "2.2.6", "pyarrow": "27.0.0"}) == []
