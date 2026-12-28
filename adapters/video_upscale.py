"""Make videos larger and sharper, keeping their sound.

best   SeedVR2 3B (Apache-2.0): rebuilds detail over groups of frames, so it stays steady over time. NVIDIA GPU.
fast   Real-ESRGAN general v3 (BSD-3-Clause): frame by frame, many times faster, less detail.

Environment: diffusion. Inputs: videos (or outputs.video_path). Params: height (of the short side), quality.
Outputs: video_path, video_paths
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import _audio
import _diffusion as d
import _ol
import _video

SEED = ("seedvr2_ema_3b_fp8_e4m3fn.safetensors", "ema_vae_fp16.safetensors")


def settings(free: float, short: int) -> list[dict]:
    """From generous to frugal: frames looked at together, blocks kept in RAM, decoder tiles."""
    big = short > 1200
    plans = [{"batch": 45, "swap": 0, "tile": 1024}] if free >= 22 else []
    if free >= 14:
        plans.append({"batch": 13 if big else 21, "swap": 8, "tile": 768})
    if free >= 10:
        plans.append({"batch": 9, "swap": 20, "tile": 640})
    return [*plans, {"batch": 5, "swap": 32, "tile": 512}]


def seedvr2(spec, src: Path, silent: Path, short: int, lo: float, hi: float) -> None:
    folder = Path(d.need(spec, "seedvr2-3b", "SeedVR2"))
    code = spec.src / "SeedVR2"
    links = spec.step_dir / "seedvr2-models"         # it writes a small check file next to the weights
    links.mkdir(exist_ok=True)
    for name in SEED:
        f = next(iter(folder.rglob(name)), None)
        if f is None:
            _ol.fail(f"{name} is missing: download SeedVR2 again in Engines.")
        if not (links / name).exists():
            try:
                (links / name).symlink_to(f)
            except OSError:
                links = folder
                break
    _audio.env_path()
    phases = {"Encoding": 0.0, "Upscaling": 0.22, "Decoding": 0.55}
    share = {"Encoding": 0.22, "Upscaling": 0.33, "Decoding": 0.40}
    n = max(1, round(_video.probe(src)["seconds"] * _video.probe(src)["fps"]))
    state = {"chunk": 0, "chunks": 1, "phase": ""}

    def on_line(line: str, _cr: bool) -> None:
        m = re.search(r"(Encoding|Upscaling|Decoding) batch (\d+)/(\d+)", line)
        if not m:
            return
        phase, i, k = m.group(1), int(m.group(2)), int(m.group(3))
        if phase == "Encoding" and state["phase"] not in ("", "Encoding"):
            state["chunk"] += 1
        state["phase"] = phase
        x = (state["chunk"] + phases[phase] + share[phase] * i / max(1, k)) / max(state["chunks"], state["chunk"] + 1)
        _ol.progress(lo + (hi - lo) * min(0.99, x), f"{src.name}: {phase.lower()} {i} of {k}"
                     + (f", part {state['chunk'] + 1} of {state['chunks']}" if state["chunks"] > 1 else ""))
    plans = settings(d.free_gb(), short)
    for j, plan in enumerate(plans):
        b = plan["batch"]
        chunk = b * max(1, 180 // b)                 # at most about 180 frames in memory
        state.update(chunk=0, chunks=max(1, -(-n // chunk)), phase="")
        silent.unlink(missing_ok=True)
        _ol.log(f"SeedVR2: {b} frames together, {plan['swap']} blocks in RAM, {plan['tile']}px decoder tiles")
        rc = _ol.run([sys.executable, "-u", "inference_cli.py", src, "--output", silent, "--output_format", "mp4",
                      "--video_backend", "ffmpeg", "--model_dir", links, "--dit_model", SEED[0], "--resolution", short,
                      "--batch_size", b, "--uniform_batch_size", "--temporal_overlap", 3 if b > 5 else 1, "--prepend_frames", 4,
                      "--chunk_size", chunk if n > chunk else 0, "--seed", int(spec.params.get("seed", 42)), "--dit_offload_device", "cpu",
                      "--vae_offload_device", "cpu", "--blocks_to_swap", plan["swap"], "--vae_encode_tiled",
                      "--vae_encode_tile_size", plan["tile"], "--vae_decode_tiled", "--vae_decode_tile_size", plan["tile"]],
                     cwd=code, env={**os.environ, "HF_HUB_OFFLINE": "1"}, on_line=on_line, check=False)
        if rc == 0 and silent.exists():
            return
        oom = any("out of memory" in ln.lower() for ln in _ol.recent_output())
        if not oom or j == len(plans) - 1:
            _ol.fail("SeedVR2 stopped" + (" because the GPU ran out of memory. Choose a smaller size, or ‘Fast’."
                                          if oom else _ol.error_hint()))
        _ol.log("Out of GPU memory; trying again with more frugal settings")


def esrgan(spec, src: Path, silent: Path, info: dict, W: int, H: int, lo: float, hi: float) -> None:
    import torch
    from spandrel import ModelLoader
    folder = Path(d.need(spec, "realesr-general", "Real-ESRGAN general v3"))
    net = ModelLoader(device="cpu").load_from_file(str(folder if folder.is_file() else d.one_file(folder, "*.pth")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    net.to(dev, dt).eval()
    total = max(1, round(info["seconds"] * info["fps"]))
    # it always enlarges 4×: feed it a picture of at most half the wanted size, so nothing is computed for nothing
    s = min(1.0, max(W / 4, H / 4) * 1.5 / max(info["width"], info["height"]))
    w, h = max(16, round(info["width"] * s / 2) * 2), max(16, round(info["height"] * s / 2) * 2)
    out = _video.Writer(silent, W, H, info["fps"], crf=15)
    for i, f in enumerate(_video.frames(src, w, h)):
        with torch.inference_mode():
            x = torch.from_numpy(f.copy()).to(dev).permute(2, 0, 1)[None].to(dt) / 255
            y = torch.nn.functional.interpolate(net(x).float(), size=(H, W), mode="bicubic", antialias=True)
            out.add([y[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()])
        if i % 8 == 0:
            _ol.progress(lo + (hi - lo) * min(0.98, i / total), f"{src.name}: frame {i + 1} of {total}")
    out.close()


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    files = spec.input_list("videos") or [Path(x) for x in (spec.outputs.get("video_paths") or [spec.outputs.get("video_path")]) if x]
    if not files:
        _ol.fail("Add a video first.")
    want, quality = int(p.get("height", 1080)), str(p.get("upscaler") or "best")
    od = spec.out_dir("videos")
    made, t0 = [], time.time()
    for k, src in enumerate(files):
        info = _video.probe(src)
        short = min(info["width"], info["height"])
        if want <= short:
            _ol.warn(f"{src.name} already has {short} lines; it was left as it is.")
            made.append(src)
            continue
        s = want / short
        W, H = round(info["width"] * s / 2) * 2, round(info["height"] * s / 2) * 2
        lo, hi = 0.02 + 0.93 * k / len(files), 0.02 + 0.93 * (k + 1) / len(files)
        silent = spec.step_dir / f"{src.stem}-silent.mp4"
        if quality == "best":
            seedvr2(spec, src.resolve(), silent, want, lo, hi)
        else:
            esrgan(spec, src, silent, info, W, H, lo, hi)
        out = d.unique(od, f"{src.stem}-{want}p", ".mp4")
        _audio.run_ffmpeg(["-i", silent, "-i", src, "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
                           "-map_metadata", "1", "-movflags", "+faststart", out], f"Adding the sound to {out.name}")
        silent.unlink(missing_ok=True)
        side = src.with_suffix(".json")
        if side.exists():                         # keep the record of how the video was made
            try:
                rec = json.loads(side.read_text("utf-8"))
                if isinstance(rec, dict) and rec.get("app"):
                    out.with_suffix(".json").write_text(json.dumps({**rec, "upscaled": want}, indent=1, ensure_ascii=False), "utf-8")
            except (OSError, ValueError):
                pass
        i2 = _video.probe(out)
        _ol.artifact("video", out, f"{src.stem} · {i2['width']} × {i2['height']}")
        made.append(out)
    _ol.metric("model", "SeedVR2 3B" if quality == "best" else "Real-ESRGAN general v3")
    _ol.metric("seconds", round(time.time() - t0, 1))
    _ol.output("video_path", str(made[0]))
    _ol.output("video_paths", [str(x) for x in made])
    _ol.progress(1.0, f"{len(made)} video(s), {want} lines")


if __name__ == "__main__":
    main()
