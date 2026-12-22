"""Sound effects from a description, or the soundtrack of a silent video, with MMAudio (large 44.1 kHz v2).

Environment: mmaudio (MMAudio at a pinned commit, PyTorch, open_clip, PyAV, soundfile, imageio-ffmpeg).
Inputs: inputs.video (optional) — the sound is made to match it.
Params: prompt, negative, duration (no video), variants, loop, video_sound (replace | mix), format, steps, cfg, seed.
Models: mmaudio-large-44k-v2 (HF snapshot: weights/mmaudio_large_44k_v2.pth), mmaudio-vae-44k and mmaudio-synchformer
        (files under <models>/mmaudio/), dfn5b-clip and bigvgan-v2-44k (read from the Hugging Face cache by
        open_clip and BigVGAN themselves, offline).
Outputs: sound_paths, sound_path, video_paths, video_path
"""

from __future__ import annotations

import os
import random
import re
import tempfile
from pathlib import Path

import numpy as np

import _audio
import _ol

PIECE, OVERLAP, SINGLE_MAX = 8.0, 1.5, 12.0  # seconds: MMAudio is trained on 8-second clips


def pieces(total: float) -> list[tuple[float, float]]:
    """(start, length) of overlapping pieces covering `total` seconds."""
    if total <= SINGLE_MAX:
        return [(0.0, total)]
    out, t = [], 0.0
    while True:
        if t + PIECE >= total:
            out.append((max(0.0, total - PIECE), min(PIECE, total)))
            break
        out.append((t, PIECE))
        t += PIECE - OVERLAP
    return out


def join(parts: list[tuple[float, np.ndarray]], sr: int, total: float) -> np.ndarray:
    """Overlap-add pieces (start seconds, mono audio) with equal-power crossfades over the overlaps."""
    n = int(round(total * sr))
    out = np.zeros(n, np.float32)
    weight = np.zeros(n, np.float32)
    for start, a in parts:
        s = int(round(start * sr))
        a = a[: max(0, n - s)]
        w = np.ones(len(a), np.float32)
        f = min(int(OVERLAP * sr), len(a) // 2)
        if f > 1:
            ramp = np.sin(np.linspace(0, np.pi / 2, f, dtype=np.float32)) ** 2
            if s > 0:
                w[:f] = ramp
            if s + len(a) < n:
                w[-f:] = ramp[::-1]
        out[s: s + len(a)] += a * w
        weight[s: s + len(a)] += w
    return out / np.maximum(weight, 1e-6)


def cut(video: Path, start: float, length: float, folder: Path) -> Path:
    """A piece of the video, re-encoded so it starts exactly at `start` (MMAudio reads from the beginning)."""
    out = folder / f"piece-{start:08.3f}.mp4"
    _audio.run_ffmpeg(["-ss", f"{start:.3f}", "-i", video, "-t", f"{length:.3f}", "-an", "-c:v", "libx264",
                       "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p", out], f"Cutting {video.name}")
    return out


class Model:
    def __init__(self, spec: _ol.Spec, steps: int):
        models = spec.get("models") or {}
        root = Path((spec.get("paths") or {}).get("models") or os.environ.get("OPENLIFT_MODELS") or ".") / "mmaudio"
        snap = models.get("mmaudio-large-44k-v2")
        weights = Path(snap) / "weights" / "mmaudio_large_44k_v2.pth" if snap else None
        vae, synch = root / "v1-44.pth", root / "synchformer_state_dict.pth"
        missing = [x for x in (weights, vae, synch) if x is None or not Path(x).is_file()]
        if missing or not models.get("dfn5b-clip") or not models.get("bigvgan-v2-44k"):
            _ol.fail("MMAudio's weights are not all downloaded: open Engines → MMAudio and download them.")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")  # open_clip and BigVGAN find their files in the HF cache
        import torch
        from mmaudio.eval_utils import ModelConfig, generate, load_video
        from mmaudio.model.flow_matching import FlowMatching
        from mmaudio.model.networks import get_my_mmaudio
        from mmaudio.model.utils.features_utils import FeaturesUtils
        self.torch, self.generate, self.load_video = torch, generate, load_video
        if not torch.cuda.is_available():
            _ol.fail("MMAudio needs an NVIDIA GPU (about 6 GB of memory).")
        self.device, self.dtype = "cuda", torch.bfloat16
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.cfg = ModelConfig(model_name="large_44k_v2", model_path=weights, vae_path=vae, bigvgan_16k_path=None,
                               mode="44k", synchformer_ckpt=synch)
        self.seq = self.cfg.seq_cfg
        self.net = get_my_mmaudio(self.cfg.model_name).to(self.device, self.dtype).eval()
        self.net.load_weights(torch.load(self.cfg.model_path, map_location=self.device, weights_only=True))
        self.fm = FlowMatching(min_sigma=0, inference_mode="euler", num_steps=steps)
        self.features = FeaturesUtils(tod_vae_ckpt=str(vae), synchformer_ckpt=str(synch), enable_conditions=True,
                                      mode="44k", bigvgan_vocoder_ckpt=None, need_vae_encoder=False)
        self.features = self.features.to(self.device, self.dtype).eval()
        self.sr = int(self.seq.sampling_rate)

    def make(self, prompts: list[str], negative: str, seconds: float, seed: int, cfg: float,
             video: Path | None = None) -> np.ndarray:
        """One clip per prompt: [len(prompts), samples] mono at self.sr."""
        torch = self.torch
        clip = sync = None
        if video is not None:
            info = self.load_video(video, seconds)
            seconds = info.duration_sec
            clip = info.clip_frames.unsqueeze(0).repeat(len(prompts), 1, 1, 1, 1)
            sync = info.sync_frames.unsqueeze(0).repeat(len(prompts), 1, 1, 1, 1)
        self.seq.duration = seconds
        self.net.update_seq_lengths(self.seq.latent_seq_len, self.seq.clip_seq_len, self.seq.sync_seq_len)
        rng = torch.Generator(device=self.device)
        rng.manual_seed(int(seed))
        with torch.inference_mode():
            audios = self.generate(clip, sync, prompts, negative_text=[negative] * len(prompts),
                                   feature_utils=self.features, net=self.net, fm=self.fm, rng=rng, cfg_strength=cfg)
        a = audios.float().cpu().numpy()
        return a.reshape(a.shape[0], -1)[:, : int(round(seconds * self.sr))]


def slug(text: str, fallback: str) -> str:
    s = re.sub(r"[^\w]+", "-", text.lower()).strip("-")[:40].strip("-")
    return s or fallback


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    videos = spec.input_list("video")
    video = videos[0] if videos else None
    prompt = " ".join(str(p.get("prompt") or "").split())
    if video is None and len(prompt) < 3:
        _ol.fail("Describe the sound, or add a video.")
    n = int(p.get("variants", 2))
    seed = int(p.get("seed", -1))
    seed = random.randint(0, 2**31 - 1) if seed < 0 else seed
    _ol.progress(0.02, "Loading MMAudio")
    m = Model(spec, int(p.get("steps", 25)))
    sr = m.sr
    total = _audio.video_duration(video) if video else float(p.get("duration", 8.0))
    plan = pieces(total)
    _ol.log(f"{total:.1f} s in {len(plan)} piece(s), {n} version(s), seed {seed}")
    results = [[] for _ in range(n)]
    with tempfile.TemporaryDirectory(prefix="ol-sfx-") as tmp:
        for k, (start, length) in enumerate(plan):
            _ol.progress(0.08 + 0.8 * k / len(plan), f"Making the sound {start:.0f}–{start + length:.0f} s")
            src = cut(video, start, length, Path(tmp)) if video is not None and len(plan) > 1 else video
            audio = m.make([prompt] * n, str(p.get("negative") or ""), length, seed, float(p.get("cfg", 4.5)), src)
            for v in range(n):
                results[v].append((start, audio[v]))
    out_dir = spec.out_dir("sounds")
    name = slug(prompt, video.stem if video else "sound") if not video else slug(video.stem, "video")
    fmt = p.get("format", "wav")
    sounds, vids = [], []
    for v in range(n):
        mono = join(results[v], sr, total) if len(plan) > 1 else results[v][0][1]
        data = mono.reshape(-1, 1)
        if p.get("loop") and video is None:
            data, _ = _audio.make_loop(data, sr, min(2.0, total / 4))
        data, _ = _audio.limit(data, sr, -1.0)
        k = 1
        while (out_dir / f"{name}-{k}.{fmt}").exists():
            k += 1
        path = _audio.save(out_dir / f"{name}-{k}.{fmt}", data, sr)
        sounds.append(str(path))
        _ol.artifact("audio", path, f"{path.stem} · {len(data) / sr:.1f} s · seed {seed}")
        if video is not None:
            _ol.progress(0.9, "Putting the sound on the video")
            track = _audio.channels(data, 2)
            if p.get("video_sound", "replace") == "mix":
                try:
                    orig, _ = _audio.load(video, sr=sr)
                    orig = _audio.channels(orig, 2)[: len(track)]
                    track = track.copy()
                    track[: len(orig)] = track[: len(orig)] * 0.7 + orig * 0.7
                    track, _ = _audio.limit(track, sr, -1.0)
                except _audio.NoAudio:
                    pass
            vid = spec.out_dir("videos") / f"{video.stem}-sound-{k}.mp4"
            _audio.mux_video(video, track, sr, vid)
            vids.append(str(vid))
            _ol.artifact("video", vid, f"{vid.stem} · new soundtrack")
    _ol.output("sound_paths", sounds)
    _ol.output("sound_path", sounds[0])
    _ol.output("audio_path", sounds[0])
    if vids:
        _ol.output("video_paths", vids)
        _ol.output("video_path", vids[0])
    _ol.metric("length", f"{total:.1f} s")
    _ol.metric("seed", seed)
    _ol.progress(1.0, "Done")


if __name__ == "__main__":
    main()
