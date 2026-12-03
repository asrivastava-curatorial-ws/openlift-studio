"""Solve camera poses with COLMAP (pycolmap) and write an undistorted dataset.

Environment: sfm.
Inputs:  outputs.images_dir, outputs.from_video
Outputs: dataset_dir (images/ + sparse/0 with PINHOLE cameras), registered, total
"""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path

import _ol


def run_in_thread(fn, label: str, f0: float, f1: float, expected_s: float):
    """Run a blocking pycolmap call in a thread and show time-based progress meanwhile."""
    result: dict = {}

    def target():
        try:
            result["value"] = fn()
        except BaseException as e:  # noqa: BLE001
            result["error"] = e

    t = threading.Thread(target=target, daemon=True)
    start = time.monotonic()
    t.start()
    while t.is_alive():
        t.join(timeout=1.0)
        el = time.monotonic() - start
        frac = 1 - pow(2.71828, -el / max(expected_s, 1.0))  # asymptotic: never claims "done" early
        _ol.progress(f0 + (f1 - f0) * 0.95 * frac, f"{label} ({el:.0f}s)")
    if "error" in result:
        raise result["error"]
    return result.get("value")


def main() -> None:
    import pycolmap

    spec = _ol.load_spec()
    out = spec.outputs
    images_dir = Path(out.get("images_dir") or "")
    if not images_dir.is_dir():
        _ol.fail("No prepared images found (prepare step missing).")
    from_video = bool(out.get("from_video"))
    names = sorted(p.name for p in images_dir.glob("*.jpg"))
    n = len(names)
    matcher = spec.params.get("matcher", "auto")
    if matcher == "auto":
        matcher = "sequential" if from_video else "exhaustive"
    work = spec.step_dir
    db = work / "database.db"
    if db.exists():
        db.unlink()
    sparse = work / "sparse"
    shutil.rmtree(sparse, ignore_errors=True)
    sparse.mkdir(parents=True)

    device = pycolmap.Device.auto
    use_gpu = bool(getattr(pycolmap, "has_cuda", False))
    _ol.log(f"pycolmap {pycolmap.__version__}; CUDA SIFT: {'yes' if use_gpu else 'no (CPU)'}; {n} images; matcher={matcher}")

    # 1. Features --------------------------------------------------------------
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "OPENCV" if from_video else "SIMPLE_RADIAL"
    ext = pycolmap.FeatureExtractionOptions()
    ext.max_image_size = 3200
    ext.sift.max_num_features = 8192
    mode = pycolmap.CameraMode.SINGLE if from_video else pycolmap.CameraMode.AUTO
    per_img = 0.25 if use_gpu else 1.2
    run_in_thread(lambda: pycolmap.extract_features(db, images_dir, camera_mode=mode, reader_options=reader,
                                                    extraction_options=ext, device=device),
                  "Detecting features", 0.0, 0.25, n * per_img)

    # 2. Matching ----------------------------------------------------------------
    mopts = pycolmap.FeatureMatchingOptions()
    if matcher == "sequential":
        pairing = pycolmap.SequentialPairingOptions()
        pairing.overlap = 15
        pairing.quadratic_overlap = True
        fn = lambda: pycolmap.match_sequential(db, matching_options=mopts, pairing_options=pairing, device=device)
        expected = n * 15 * (0.01 if use_gpu else 0.08)
    else:
        fn = lambda: pycolmap.match_exhaustive(db, matching_options=mopts, device=device)
        expected = n * n / 2 * (0.004 if use_gpu else 0.04)
    run_in_thread(fn, "Matching images", 0.25, 0.5, expected)

    # 3. Incremental mapping -------------------------------------------------
    opts = pycolmap.IncrementalPipelineOptions()
    opts.multiple_models = False
    opts.extract_colors = True
    registered = {"n": 0}

    def next_image():
        registered["n"] += 1
        _ol.progress(0.5 + 0.42 * min(1.0, registered["n"] / max(n, 1)),
                     f"Registering cameras {registered['n']}/{n}")

    _ol.progress(0.5, "Reconstructing cameras")
    recs = pycolmap.incremental_mapping(db, images_dir, sparse, options=opts, next_image_callback=next_image)
    if not recs:
        _ol.fail("COLMAP could not reconstruct any cameras. Use more overlapping, sharp photos (60–80% overlap), "
                 "avoid plain walls and moving objects.")
    best_id, best = max(recs.items(), key=lambda kv: kv[1].num_reg_images())
    reg = best.num_reg_images()
    pts = best.num_points3D()
    err = best.compute_mean_reprojection_error()
    _ol.log(best.summary())
    _ol.metric("registered_images", reg)
    _ol.metric("total_images", n)
    _ol.metric("points3D", pts)
    _ol.metric("mean_reprojection_error_px", round(float(err), 3))
    if reg < 3:
        _ol.fail(f"Only {reg} of {n} images could be placed. Capture more overlap.")
    if reg < 0.6 * n:
        _ol.warn(f"Only {reg} of {n} images were placed; the result may have gaps.")

    # 4. Undistort into a PINHOLE dataset (what gsplat / LichtFeld / 4DGS expect) ----
    dataset = spec.job_dir / "dataset"
    shutil.rmtree(dataset, ignore_errors=True)
    _ol.progress(0.93, "Undistorting images")
    pycolmap.undistort_images(dataset, sparse / str(best_id), images_dir)
    src_sparse = dataset / "sparse"
    dst = src_sparse / "0"
    if not dst.exists():
        dst.mkdir(parents=True)
        for f in list(src_sparse.iterdir()):
            if f.is_file():
                shutil.move(str(f), dst / f.name)
    # Classic text copy for tools that prefer it (and for humans).
    if not (dst / "cameras.bin").exists():
        _ol.fail("Undistortion did not produce a sparse model.")
    pts_ply = dataset / "points3D.ply"
    try:
        best.export_PLY(str(pts_ply))
        _ol.artifact("pointcloud", pts_ply, "Sparse point cloud")
    except Exception as e:  # noqa: BLE001
        _ol.log(f"(point cloud export skipped: {e})")
    for leftover in dataset.glob("run-colmap-*.sh"):
        leftover.unlink()
    shutil.rmtree(dataset / "stereo", ignore_errors=True)
    _ol.output("dataset_dir", str(dataset))
    _ol.output("registered", reg)
    _ol.progress(1.0, f"{reg}/{n} cameras solved, {pts} points")


if __name__ == "__main__":
    main()
