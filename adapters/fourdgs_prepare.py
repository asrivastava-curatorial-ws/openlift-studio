"""Prepare a 4DGaussians dataset from video(s): synchronised frames + COLMAP cameras.

Environment: sfm.
* Multi-camera rig (≥2 videos): writes the "MultipleView" layout that 4DGaussians reads
  (cam01/frame_00001.jpg …, sparse_/ from the first frame of every camera,
  points3D_multipleview.ply and poses_bounds_multipleview.npy in LLFF format).
* Single moving camera: frames + COLMAP solve, written as text with images in frame order,
  because 4DGaussians derives each frame's time from that order.
Outputs: dataset_dir, mode, fps
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

import _colmap
import _ol
from prepare_images import ffmpeg_exe, probe


def extract_frames(video: Path, out: Path, n: int, duration: float, max_size: int, prefix: str = "frame_") -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    rate = n / max(duration, 1e-3)
    scale = f"scale='if(gt(iw,ih),min({max_size},iw),-2)':'if(gt(iw,ih),-2,min({max_size},ih))'"
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-i", str(video), "-t", f"{duration:.3f}",
           "-vf", f"fps={rate:.6f},{scale}", "-frames:v", str(n), "-q:v", "2", "-start_number", "1",
           str(out / f"{prefix}%05d.jpg")]
    _ol.run(cmd)
    return sorted(out.glob(f"{prefix}*.jpg"))


def solve(images: Path, work: Path, single_camera: bool, sequential: bool, model: str):
    import pycolmap
    db = work / "database.db"
    if db.exists():
        db.unlink()
    sparse = work / "sparse"
    shutil.rmtree(sparse, ignore_errors=True)
    sparse.mkdir(parents=True)
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = model
    ext = pycolmap.FeatureExtractionOptions()
    ext.sift.max_num_features = 8192
    pycolmap.extract_features(db, images, camera_mode=pycolmap.CameraMode.SINGLE if single_camera else pycolmap.CameraMode.AUTO,
                              reader_options=reader, extraction_options=ext)
    if sequential:
        pairing = pycolmap.SequentialPairingOptions()
        pairing.overlap = 12
        pycolmap.match_sequential(db, pairing_options=pairing)
    else:
        pycolmap.match_exhaustive(db)
    opts = pycolmap.IncrementalPipelineOptions()
    opts.multiple_models = False
    opts.extract_colors = True
    # A small rig has few views: accept smaller initial models.
    opts.min_model_size = 2
    recs = pycolmap.incremental_mapping(db, images, sparse, options=opts)
    if not recs:
        return None, None
    best_id, best = max(recs.items(), key=lambda kv: kv[1].num_reg_images())
    return best, sparse / str(best_id)


def llff_poses_bounds(cams, imgs, pts) -> np.ndarray:
    """poses_bounds.npy rows ([3x5 pose|hwf] + near/far) in LLFF's convention, ordered by image name."""
    order = sorted(imgs.values(), key=lambda im: im.name)
    cam = cams[order[0].camera_id]
    h, w, f = cam.height, cam.width, cam.params[0]
    rows = []
    for im in order:
        c2w = np.linalg.inv(im.world_to_cam())[:3, :4]
        # COLMAP [right, down, forward] -> LLFF [down, right, backward]
        pose = np.concatenate([c2w[:, 1:2], c2w[:, 0:1], -c2w[:, 2:3], c2w[:, 3:4]], 1)
        pose = np.concatenate([pose, np.array([[h], [w], [f]])], 1)
        # depth bounds from the points this image observes
        R, t = im.R(), im.tvec
        z = (pts.xyz @ R.T + t)[:, 2]
        seen = np.isin(pts.ids, im.point3D_ids[im.point3D_ids >= 0])
        zs = z[seen & (z > 0)]
        if len(zs) < 5:
            zs = z[z > 0] if np.any(z > 0) else np.array([0.1, 10.0])
        near, far = np.percentile(zs, 0.1), np.percentile(zs, 99.9)
        rows.append(np.concatenate([pose.ravel(), [near, far]]))
    return np.array(rows)


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    videos = sorted(spec.input_list("videos"), key=lambda v: v.name)
    mode = p.get("mode", "auto")
    if mode == "auto":
        mode = "multiview" if len(videos) >= 2 else "monocular"
    if mode == "monocular" and len(videos) > 1:
        _ol.warn("Single-camera mode uses only the first video.")
        videos = videos[:1]
    n = int(p.get("max_frames", 150))
    max_size = int(p.get("max_size", 960))
    durations, fps_list = zip(*[probe(v) for v in videos])
    duration = min(durations)
    if duration <= 0:
        _ol.fail("Could not read the video duration.")
    fps = n / duration
    data = spec.job_dir / "dataset4d"
    shutil.rmtree(data, ignore_errors=True)
    data.mkdir(parents=True)
    work = spec.step_dir

    if mode == "multiview":
        if len(videos) < 2:
            _ol.fail("Multi-camera mode needs at least 2 videos.")
        if max(durations) - min(durations) > 2.0:
            _ol.warn("The videos differ in length by more than 2 s; they are cut to the shortest. "
                     "Start all cameras at the same moment for best results.")
        firsts = work / "first_frames"
        shutil.rmtree(firsts, ignore_errors=True)
        firsts.mkdir(parents=True)
        for i, v in enumerate(videos, start=1):
            frames = extract_frames(v, data / f"cam{i:02d}", n, duration, max_size)
            if len(frames) < n:
                _ol.warn(f"{v.name}: only {len(frames)} frames extracted")
            shutil.copyfile(frames[0], firsts / f"image{i}.jpg")
            _ol.progress(0.6 * i / len(videos), f"Extracted {len(frames)} frames from camera {i}/{len(videos)}")
        counts = {len(list((data / f"cam{i:02d}").glob("*.jpg"))) for i in range(1, len(videos) + 1)}
        if len(counts) != 1:
            m = min(counts)
            for i in range(1, len(videos) + 1):
                for f in sorted((data / f"cam{i:02d}").glob("*.jpg"))[m:]:
                    f.unlink()
        _ol.progress(0.65, "Solving the camera rig from the first frames")
        rec, model_dir = solve(firsts, work, single_camera=True, sequential=False, model="SIMPLE_PINHOLE")
        if rec is None or rec.num_reg_images() < len(videos):
            got = 0 if rec is None else rec.num_reg_images()
            _ol.fail(f"Only {got} of {len(videos)} cameras could be placed. The cameras need overlapping views "
                     "of the same static background (aim for 30–60° between neighbours).")
        sp = data / "sparse_"
        sp.mkdir()
        for f in ("cameras.bin", "images.bin", "points3D.bin"):
            shutil.copyfile(model_dir / f, sp / f)
        cams, imgs, pts = _colmap.read_model(sp)
        _colmap.write_points_ply(data / "points3D_multipleview.ply", pts.xyz, pts.rgb)
        np.save(data / "poses_bounds_multipleview.npy", llff_poses_bounds(cams, imgs, pts))
        _ol.metric("cameras", len(videos))
        _ol.metric("points3D", int(len(pts.ids)))
    else:
        frames_dir = work / "frames"
        shutil.rmtree(frames_dir, ignore_errors=True)
        frames = extract_frames(videos[0], frames_dir, n, duration, max_size)
        _ol.progress(0.3, f"Solving {len(frames)} frames (this can take a while)")
        rec, model_dir = solve(frames_dir, work, single_camera=True, sequential=True, model="OPENCV")
        if rec is None or rec.num_reg_images() < 0.5 * len(frames):
            _ol.fail("The camera path could not be solved. Move the camera slowly around the scene and keep "
                     "a static background in view.")
        import pycolmap
        und = work / "undistorted"
        shutil.rmtree(und, ignore_errors=True)
        pycolmap.undistort_images(und, model_dir, frames_dir)
        sparse_src = und / "sparse" if (und / "sparse" / "cameras.bin").exists() else und / "sparse" / "0"
        cams, imgs, pts = _colmap.read_model(sparse_src)
        shutil.move(str(und / "images"), data / "images")
        _colmap.write_model_text(data / "sparse" / "0", cams, imgs, pts, sort_by_name=True)
        reg = len(imgs)
        if reg < len(frames):
            _ol.warn(f"{len(frames) - reg} of {len(frames)} frames could not be placed and are skipped.")
        _ol.metric("frames_registered", reg)
    _ol.output("dataset_dir", str(data))
    _ol.output("mode", mode)
    _ol.output("fps", fps)
    _ol.progress(1.0, f"4D dataset ready ({mode})")


if __name__ == "__main__":
    main()
