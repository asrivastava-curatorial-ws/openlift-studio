"""Finish a Gaussian splat for exhibits and the web: clean it up, crop it, make it small.

Environment: cad (numpy, scipy). No GPU needed.
Inputs: inputs.splat (.ply / .spz / .splat), or the previous step's output named by params.source_output.
Outputs: splat_path (cleaned .ply), spz_path (compressed .spz, about a tenth of the size)

Filters, in order: non-finite values, nearly transparent splats, giant splats, floaters (statistical
outliers), crop (automatic core, sphere or box), the table/floor plane, then fewer colour bands.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

import _ol
import _splat


def parse_box(text: str) -> list[float] | None:
    if not text or not str(text).strip():
        return None
    vals = [float(x) for x in str(text).replace(";", ",").replace(" ", ",").split(",") if x.strip()]
    if len(vals) != 6:
        _ol.fail("The crop box needs six numbers: min x, min y, min z, max x, max y, max z.")
    return vals


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    src = None
    if spec.inputs.get("splat"):
        src = spec.input_list("splat")[0]
    elif p.get("source_output"):
        val = spec.outputs.get(p["source_output"])
        src = Path(val) if val else None
    if src is None or not src.exists():
        _ol.fail("No splat to finish.")
    t0 = time.time()
    _ol.progress(0.05, f"Reading {src.name}")
    try:
        g = _splat.load(src)
    except Exception as e:  # noqa: BLE001
        _ol.fail(f"{src.name} could not be read as a Gaussian splat: {e}")
    n0 = _splat.count(g)
    steps: list[dict] = []
    meta = (spec.get("input_meta") or {}).get(str(src), {})
    if meta.get("inside"):        # a scene to stand in: its far, large splats are the walls and the sky, not floaters
        _ol.log("A scene to stand in: kept whole, only compressed.")
        p = {**p, "min_opacity": 0.0, "giants": False, "floaters": "off", "crop": "none", "remove_plane": False}

    def apply(name: str, keep: np.ndarray, detail: dict | None = None) -> None:
        nonlocal g
        removed = int((~keep).sum())
        steps.append({"filter": name, "removed": removed, **(detail or {})})
        if removed:
            g = _splat.subset(g, keep)

    apply("non-finite", _splat.finite_mask(g))
    min_op = float(p.get("min_opacity", 0.02))
    if min_op > 0:
        _ol.progress(0.15, "Removing nearly transparent splats")
        apply("transparent", _splat.sigmoid(g["opacities"]).reshape(-1) >= min_op, {"min_opacity": min_op})
    if p.get("giants", True):
        apply("giant", _splat.giant_mask(g))
    strength = p.get("floaters", "normal")
    if strength != "off":
        _ol.progress(0.3, f"Removing floaters ({strength})")
        info = {"strength": strength}
        apply("floaters", _splat.floaters_mask(g["means"], g["scales"], strength, info=info), info)
    crop = p.get("crop", "none")
    if crop != "none":
        _ol.progress(0.5, f"Cropping ({crop})")
        try:
            keep = _splat.crop_mask(g["means"], crop, float(p.get("crop_radius") or 0), parse_box(p.get("crop_box", "")))
        except ValueError as e:
            _ol.fail(str(e))
        apply("crop", keep, {"mode": crop})
    if p.get("remove_plane", False):
        _ol.progress(0.6, "Finding the table / floor plane")
        keep, info = _splat.plane_mask(g["means"])
        if info.get("plane") is None:
            _ol.warn("No dominant plane (table or floor) was found; nothing removed there.")
        apply("plane", keep, info)
    if _splat.count(g) == 0:
        _ol.fail("Every splat was removed. Use milder settings (fewer filters, a larger crop).")
    sh = p.get("sh_degree", "keep")
    if sh != "keep":
        g = _splat.reduce_sh(g, int(sh))
    od = spec.out_dir("finished")
    stem = src.stem
    up = (spec.get("annotations") or {}).get(str(src), {}).get("up") or meta.get("up") or "-Y"
    out_ply = od / f"{stem}_clean.ply"
    _ol.progress(0.75, f"Writing {out_ply.name}")
    n1 = _splat.write_ply(out_ply, g)
    cams = src.parent / "cameras.json"
    if cams.exists():           # the viewer starts at the capture's photo viewpoints
        shutil.copyfile(cams, od / "cameras.json")
    more = {k: meta[k] for k in ("inside", "eye") if meta.get(k)}
    _ol.artifact("splat", out_ply, f"Cleaned splat ({n1:,} splats)", count=n1, up=up, **more)
    _ol.output("splat_path", str(out_ply))
    sizes = {"source": src.stat().st_size, "ply": out_ply.stat().st_size}
    if p.get("spz", True):
        out_spz = od / f"{stem}.spz"
        _ol.progress(0.88, f"Compressing to {out_spz.name}")
        _splat.write_spz(out_spz, g)
        sizes["spz"] = out_spz.stat().st_size
        _ol.artifact("splat", out_spz, f"Compressed splat, SPZ ({sizes['spz'] / 1e6:.1f} MB)", count=n1, up=up, **more)
        _ol.output("spz_path", str(out_spz))
    report = {"source": str(src), "splats_in": n0, "splats_out": n1, "filters": steps,
              "sh_degree": _splat.sh_degree(g["shN"].shape[1]), "bytes": sizes, "up": up,
              "seconds": round(time.time() - t0, 1)}
    (od / "finish_report.json").write_text(json.dumps(report, indent=2), "utf-8")
    _ol.artifact("file", od / "finish_report.json", "Finishing report")
    _ol.metric("splats", f"{n0:,} → {n1:,}")
    for s in steps:
        if s["removed"]:
            _ol.metric(f"removed ({s['filter']})", f"{s['removed']:,}")
    if "spz" in sizes:
        _ol.metric("size", f"{sizes['source'] / 1e6:.1f} MB → {sizes['spz'] / 1e6:.2f} MB (SPZ)")
    _ol.progress(1.0, "Finished")


if __name__ == "__main__":
    main()
