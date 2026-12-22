"""Solve camera poses with COLMAP (pycolmap) and write an undistorted dataset.

Environment: sfm.
Inputs:  outputs.images_dir, outputs.from_video, outputs.masks_dir (optional: "<image>.png", 0 = ignore)
Outputs: dataset_dir (images/ + sparse/0 with PINHOLE cameras, masks/ when masked), registered, total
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


def undistort_masks(pycolmap, rec, model_dir: Path, masks_dir: Path, dataset: Path, work: Path) -> None:
    """Undistort the masks exactly like the photos (same cameras, same output size) into dataset/masks."""
    import cv2
    import numpy as np
    src = work / "mask_src"
    shutil.rmtree(src, ignore_errors=True)
    src.mkdir()
    for img in rec.images.values():
        m = cv2.imread(str(masks_dir / f"{img.name}.png"), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        cv2.imwrite(str(src / img.name), cv2.cvtColor(m, cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_JPEG_QUALITY, 98])
    tmp = work / "mask_undist"
    shutil.rmtree(tmp, ignore_errors=True)
    pycolmap.undistort_images(tmp, model_dir, src)
    out = dataset / "masks"
    out.mkdir(exist_ok=True)
    n = 0
    for f in (tmp / "images").iterdir():
        m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if m is not None:
            cv2.imwrite(str(out / f"{f.name}.png"), np.where(m >= 128, 255, 0).astype(np.uint8))
            n += 1
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(src, ignore_errors=True)
    _ol.log(f"{n} masks undistorted for training")


def single_size(images_dir: Path, names: list[str]) -> tuple[int, int] | None:
    from PIL import Image
    sizes = set()
    for nm in names[:400]:
        try:
            with Image.open(images_dir / nm) as im:
                sizes.add(im.size)
        except OSError:
            continue
    return sizes.pop() if len(sizes) == 1 else None


def camera_mode(pycolmap, images_dir: Path, names: list[str], from_video: bool):
    """One shared camera for video frames and for photos without an EXIF focal length that all have the
    same size (renders, exported frames, turntable rigs). Without EXIF, COLMAP's AUTO mode gives every
    photo its own camera, which makes the solve fragile. Photos with EXIF keep AUTO (grouped per camera)."""
    if from_video:
        return pycolmap.CameraMode.SINGLE, "video frames: one shared camera"
    from PIL import Image
    sizes, with_focal = set(), 0
    for n in names[:400]:
        try:
            with Image.open(images_dir / n) as im:
                sizes.add(im.size)
                if im.getexif().get_ifd(0x8769).get(0x920A):
                    with_focal += 1
        except OSError:
            continue
    if len(sizes) == 1 and with_focal == 0:
        return pycolmap.CameraMode.SINGLE, "no EXIF focal length and one image size: one shared camera"
    return pycolmap.CameraMode.AUTO, f"{with_focal} of {len(names)} photos have an EXIF focal length: cameras grouped by EXIF"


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

    # 1–3. Features, matching and incremental mapping. Photos without an EXIF focal length start from
    # COLMAP's guess (1.2 × the image width), as "unknown": that works for most captures. When it places
    # fewer than 80 % of the photos, solve again with explicit focal-length guesses (wide, normal, long
    # lens), which also lets COLMAP verify matches with calibrated geometry, and keep the best solve.
    masks_dir = Path(out.get("masks_dir") or "")
    masked = masks_dir.is_dir() and any(masks_dir.glob("*.png"))
    if masked:
        _ol.log(f"Features only inside the object masks ({masks_dir})")
    mode, why = camera_mode(pycolmap, images_dir, names, from_video)
    _ol.log(f"Camera mode: {why}")
    plans: list[float | None] = [None]
    size = single_size(images_dir, names)
    if not from_video and mode == pycolmap.CameraMode.SINGLE and size:
        plans += [0.95, 1.3, 0.7]
    per_img = 0.25 if use_gpu else 1.2
    opts = pycolmap.IncrementalPipelineOptions()
    opts.multiple_models = False
    opts.extract_colors = True
    best_id, best, best_dir = None, None, sparse
    lo = 0.0
    for attempt, factor in enumerate(plans, 1):
        # the first solve uses the whole bar; a retry shares what is left of it, so progress never goes back
        hi = 0.92 if attempt == 1 else lo + (0.92 - lo) / (len(plans) - attempt + 1)
        span = lambda f, a=lo, b=hi: a + (b - a) * f
        tag = "" if factor is None else f" (focal guess {factor} × width)"
        if db.exists():
            db.unlink()
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = "OPENCV" if from_video else "SIMPLE_RADIAL"
        if masked:
            reader.mask_path = str(masks_dir)
        if factor is not None:
            w, h = size
            reader.camera_params = f"{factor * max(w, h):.2f},{w / 2:.2f},{h / 2:.2f},0"
            _ol.log(f"Solving again with a focal-length guess of {factor} × the image width")
        ext = pycolmap.FeatureExtractionOptions()
        ext.max_image_size = 3200
        ext.sift.max_num_features = 8192
        run_in_thread(lambda: pycolmap.extract_features(db, images_dir, camera_mode=mode, reader_options=reader,
                                                        extraction_options=ext, device=device),
                      "Detecting features" + tag, span(0.0), span(0.25), n * per_img)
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
        run_in_thread(fn, "Matching images" + tag, span(0.25), span(0.5), expected)
        registered = {"n": 0}

        def next_image(registered=registered, span=span):
            registered["n"] += 1
            _ol.progress(span(0.5 + 0.5 * min(1.0, registered["n"] / max(n, 1))),
                         f"Registering cameras {registered['n']}/{n}")

        _ol.progress(span(0.5), "Reconstructing cameras" + tag)
        out_dir = sparse if attempt == 1 else work / f"sparse_try{attempt}"
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True)
        recs = pycolmap.incremental_mapping(db, images_dir, out_dir, options=opts, next_image_callback=next_image)
        if recs:
            rid, rec = max(recs.items(), key=lambda kv: kv[1].num_reg_images())
            if best is None or rec.num_reg_images() > best.num_reg_images():
                best_id, best, best_dir = rid, rec, out_dir
        got = best.num_reg_images() if best is not None else 0
        _ol.log(f"solve {attempt}{tag}: {rec.num_reg_images() if recs else 0} of {n} photos placed")
        if got >= 0.8 * n:
            break
        lo = span(0.5 + 0.5 * min(1.0, registered["n"] / max(n, 1)))
    if best is None:
        _ol.fail("COLMAP could not reconstruct any cameras. Use more overlapping, sharp photos (60–80% overlap), "
                 "avoid plain walls and moving objects.")
    sparse = best_dir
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
    if masked:
        undistort_masks(pycolmap, best, sparse / str(best_id), masks_dir, dataset, work)
    for leftover in dataset.glob("run-colmap-*.sh"):
        leftover.unlink()
    shutil.rmtree(dataset / "stereo", ignore_errors=True)
    _ol.output("dataset_dir", str(dataset))
    _ol.output("registered", reg)
    _ol.progress(1.0, f"{reg}/{n} cameras solved, {pts} points")


if __name__ == "__main__":
    main()
