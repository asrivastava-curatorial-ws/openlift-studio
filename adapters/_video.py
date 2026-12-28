"""Shared by the video adapters: writing and reading MP4 through ffmpeg, and the video models themselves.

Environment: diffusion (diffusers, transformers, PyTorch, imageio-ffmpeg).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

import _audio
import _diffusion as d
import _ol

NEGATIVE = ("blurry, low quality, compression artefacts, text, subtitles, watermark, logo, static picture, frozen, flicker, "
            "distorted shapes, extra limbs, deformed hands, cluttered background, overexposed")
MODELS = {
    "fast": {"title": "FastWan 2.2 5B (3 steps)", "licence": "Apache-2.0"},
    "wan": {"title": "Wan 2.2 TI2V 5B", "licence": "Apache-2.0"},
    "hunyuan": {"title": "HunyuanVideo 1.5 (480p, step-distilled)", "licence": "Tencent Hunyuan Community Licence"},
}


# ----------------------------------------------------------------------------- files
class Writer:
    """Frames → H.264 MP4 that every browser and media player opens."""

    def __init__(self, path: Path, w: int, h: int, fps: float, crf: int = 16, note: str = ""):
        self.path, self.n = Path(path), 0
        w2, h2 = w // 2 * 2, h // 2 * 2
        self.proc = subprocess.Popen(
            [_audio.ffmpeg(), "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-", "-vf",
             f"crop={w2}:{h2}:0:0,scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
             "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
             "-metadata", f"comment={note or 'Made with OpenLift Studio'}", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def add(self, frames) -> None:
        try:
            for f in frames:
                self.proc.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
                self.n += 1
        except BrokenPipeError:
            _ol.fail(f"The video encoder stopped: {self.proc.stderr.read().decode('utf-8', 'replace')[-400:]}")

    def close(self) -> Path:
        self.proc.stdin.close()
        err = self.proc.stderr.read().decode("utf-8", "replace")
        if self.proc.wait() != 0:
            _ol.fail(f"The video could not be written: {err[-400:]}")
        return self.path


def probe(path: str | Path) -> dict:
    """width, height, fps, seconds, sound of a video file."""
    import re
    r = subprocess.run([_audio.ffmpeg(), "-hide_banner", "-i", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    t = r.stderr.decode("utf-8", "replace")
    v = re.search(r"Stream #[^\n]*Video:[^\n]*", t)
    size = re.search(r"[ ,](\d{2,5})x(\d{2,5})[ ,\[]", v.group(0)) if v else None
    if not size:
        _ol.fail(f"{Path(path).name} has no picture that ffmpeg can read.")
    fps = re.search(r"([\d.]+) (?:fps|tbr)", v.group(0))
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", t)
    w, h = int(size.group(1)), int(size.group(2))
    if re.search(r"rotation of -?(90|270)", t):
        w, h = h, w
    return {"width": w, "height": h, "fps": float(fps.group(1)) if fps else 25.0, "sound": "Audio:" in t,
            "seconds": int(dur.group(1)) * 3600 + int(dur.group(2)) * 60 + float(dur.group(3)) if dur else 0.0}


def frames(path: str | Path, w: int, h: int, fps: float | None = None, start: float = 0.0, seconds: float = 0.0):
    """Yield RGB frames scaled to w × h."""
    cmd = [_audio.ffmpeg(), "-hide_banner", "-nostdin", "-loglevel", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    if seconds:
        cmd += ["-t", f"{seconds:.3f}"]
    vf = f"scale={w}:{h}:flags=lanczos" + (f",fps={fps:g}" if fps else "")
    p = subprocess.Popen([*cmd, "-i", str(path), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        while True:
            b = p.stdout.read(w * h * 3)
            if len(b) < w * h * 3:
                break
            yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    finally:
        p.kill()
        p.wait()


def record(path: Path, data: dict) -> Path:
    """How a video was made, next to it: <name>.json."""
    side = Path(path).with_suffix(".json")
    side.write_text(json.dumps({"app": "OpenLift Studio", "generated": True, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                "digitalSourceType": d.SOURCE_TYPE + "trainedAlgorithmicMedia", **data}, indent=1,
                               ensure_ascii=False), "utf-8")
    return side


# ----------------------------------------------------------------------------- the models
def quiet(pipe):
    pipe.set_progress_bar_config(disable=True)
    return pipe


class Film:
    """Common part: descriptions → numbers, then the video model, then tiled decoding, each on its own so that
    16 GB is enough. ``shoot`` returns uint8 frames [n, h, w, 3]."""
    fps, max_frames, multiple, default_steps = 24, 121, 32, 30

    def __init__(self, spec, key: str):
        self.spec, self.key, self.m = spec, key, MODELS[key]
        self.torch, self.device, self.dtype = d.torch_setup()
        self.embeds: list[dict] = []
        self.pipe = self.fit = None

    def decode(self, z):
        """Latents → frames, in tiles as large as the memory allows."""
        torch, vae = self.torch, self.pipe.vae
        if self.device == "cuda" and self.fit.way == 0:
            self.pipe.transformer.to("cpu")          # room for the decoder
            d.forget()
        free = d.free_gb()
        sizes = [0] if self.device == "cpu" else ([0, 512, 256] if free >= 22 else [512, 256] if free >= 9 else [256])
        for i, tile in enumerate(sizes):
            try:
                self.tile(vae, tile)
                with torch.inference_mode():
                    x = vae.decode(self.scaled(z), return_dict=False)[0]
                    out = (x[0].float().clamp(-1, 1).add(1).mul(127.5).round().byte().permute(1, 2, 3, 0).cpu().numpy())
                break
            except Exception as e:  # noqa: BLE001 - only out-of-memory is handled
                if not d.is_oom(e):
                    raise
                if i == len(sizes) - 1:
                    _ol.fail(f"The GPU ran out of memory while decoding ({d.free_gb():.1f} GB free). Choose the smaller size.")
            d.forget()
        if self.device == "cuda" and self.fit.way == 0:
            self.pipe.transformer.to("cuda")
        return out

    def tile(self, vae, size: int) -> None:
        raise NotImplementedError

    def scaled(self, z):
        raise NotImplementedError

    def close(self) -> None:
        self.pipe = self.fit = None
        d.forget()


class Wan(Film):
    """Wan 2.2 5B: text, or a first frame and text, → up to 121 frames at 24 per second, 1280 × 704.
    "fast" uses FastVideo's distilled weights: 3 steps, no negative prompt."""

    def __init__(self, spec, key: str):
        super().__init__(spec, key)
        self.default_steps = 3 if key == "fast" else 30
        self.base = d.need(spec, "fastwan22-5b", "FastWan 2.2 5B")

    def size(self, ratio: float, quality: str) -> tuple[int, int]:
        area = 1280 * 704 if quality == "720p" else 832 * 480
        area = int(os.environ.get("OPENLIFT_TEST_AREA") or area)
        h = round((area / ratio) ** 0.5 / 32) * 32
        w = round((area * ratio) ** 0.5 / 32) * 32
        return max(64, w), max(64, h)

    def read(self, prompts: list[str]) -> None:
        torch = self.torch
        from diffusers import WanPipeline
        from transformers import AutoTokenizer, UMT5EncoderModel
        _ol.progress(0.02, "Reading the description")
        text = UMT5EncoderModel.from_pretrained(self.base, subfolder="text_encoder", dtype=self.dtype)
        pipe = WanPipeline(tokenizer=AutoTokenizer.from_pretrained(self.base, subfolder="tokenizer"), text_encoder=text, vae=None,
                           scheduler=None, transformer=None, expand_timesteps=True)
        dev = "cuda" if self.device == "cuda" and d.module_gb(text) + 0.9 < d.free_gb() else "cpu"
        text.to(dev)
        guided = self.key != "fast"
        with torch.inference_mode():
            for p in prompts:
                e, n = pipe.encode_prompt(p, NEGATIVE if guided else None, do_classifier_free_guidance=guided,
                                          max_sequence_length=512, device=dev)
                self.embeds.append({"prompt_embeds": e.cpu(), **({"negative_prompt_embeds": n.cpu()} if guided else {})})
        del pipe, text
        d.forget()

    def load(self, w: int, h: int, n: int) -> None:
        torch = self.torch
        from diffusers import (AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler,
                               WanImageToVideoPipeline, WanTransformer3DModel)
        _ol.progress(0.06, f"Loading {self.m['title']}")
        t0 = time.time()
        src = self.base if self.key == "fast" else d.need(self.spec, "wan22-5b", "Wan 2.2 5B")
        net = WanTransformer3DModel.from_pretrained(src, subfolder="transformer", torch_dtype=self.dtype)
        vae = AutoencoderKLWan.from_pretrained(self.base, subfolder="vae", torch_dtype=torch.float32)
        if self.key == "fast":
            class ThreeSteps(FlowMatchEulerDiscreteScheduler):
                """FastVideo's sampler: predict the finished video, add noise again, three times (1000, 757, 522)."""

                def set_timesteps(self, num_inference_steps=None, device=None, **kw):
                    super().set_timesteps(sigmas=[1.0, 0.757, 0.522], device=device)
            sched = ThreeSteps(shift=1.0, stochastic_sampling=True)
        else:
            sched = UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=5.0)
        self.pipe = quiet(WanImageToVideoPipeline(tokenizer=None, text_encoder=None, vae=vae, scheduler=sched, transformer=net,
                                                  expand_timesteps=True))
        _ol.log(f"{self.m['title']} loaded in {time.time() - t0:.0f}s")
        tokens = (w // 32) * (h // 32) * ((n - 1) // 4 + 1)
        self.fit = d.Fit(self.pipe, 1.2 + 9.5e-5 * tokens, "Choose the smaller size or a shorter video.")

    def tile(self, vae, size: int) -> None:
        if size:
            vae.enable_tiling(size, size, size - 64, size - 64)
        else:
            vae.disable_tiling()

    def scaled(self, z):
        torch, vae = self.torch, self.pipe.vae
        dev = self.device
        mean = torch.tensor(vae.config.latents_mean, device=dev, dtype=vae.dtype).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=dev, dtype=vae.dtype).view(1, -1, 1, 1, 1)
        return z.to(dev, vae.dtype) * std + mean

    def shoot(self, which: int, w: int, h: int, n: int, seed: int, bar, image=None, steps: int = 0):
        torch = self.torch
        from diffusers import WanPipeline
        pipe = self.pipe
        if image is None:                    # the same parts, driven without a first frame
            pipe = quiet(WanPipeline(tokenizer=None, text_encoder=None, vae=pipe.vae, scheduler=pipe.scheduler,
                                     transformer=pipe.transformer, expand_timesteps=True))
        pipe.progress_bar = bar
        guided = self.key != "fast"
        kw = {"image": image} if image is not None else {}

        def make():
            torch.manual_seed(seed + 1)      # the three-step sampler adds fresh noise from the global generator
            emb = {k: v.to(self.device) for k, v in self.embeds[which].items()}
            return pipe(**emb, **kw, width=w, height=h, num_frames=n, num_inference_steps=steps or self.default_steps,
                        guidance_scale=5.0 if guided else 1.0, generator=torch.Generator("cpu").manual_seed(seed),
                        output_type="latent").frames
        return self.decode(self.fit.run(make))


class Hunyuan(Film):
    """HunyuanVideo 1.5, 480p image → video, step-distilled (12 steps). Always starts from a picture."""
    multiple = 16

    def __init__(self, spec, key: str):
        super().__init__(spec, key)
        self.default_steps = 12
        self.base = d.need(spec, "hunyuan15-i2v", "HunyuanVideo 1.5")

    def size(self, ratio: float, quality: str) -> tuple[int, int]:
        from diffusers.pipelines.hunyuan_video1_5.image_processor import HunyuanVideo15ImageProcessor
        side = int(json.loads((Path(self.base) / "transformer" / "config.json").read_text("utf-8")).get("target_size") or 640)
        h, w = HunyuanVideo15ImageProcessor(vae_scale_factor=16).calculate_default_height_width(
            height=1000, width=round(1000 * ratio), target_size=side)
        return int(w), int(h)

    def read(self, prompts: list[str]) -> None:
        torch = self.torch
        from diffusers import HunyuanVideo15ImageToVideoPipeline as Pipe
        _ol.progress(0.02, "Reading the description")
        from transformers import AutoTokenizer, ByT5Tokenizer, Qwen2_5_VLTextModel, T5EncoderModel
        quant = {}
        if self.device == "cuda":
            from transformers import BitsAndBytesConfig
            quant = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                               bnb_4bit_compute_dtype=self.dtype)}
        text = Qwen2_5_VLTextModel.from_pretrained(self.base, subfolder="text_encoder", dtype=self.dtype, **quant)
        glyph = T5EncoderModel.from_pretrained(self.base, subfolder="text_encoder_2", dtype=self.dtype).to(self.device)
        tok, tok2 = (AutoTokenizer.from_pretrained(self.base, subfolder="tokenizer"),
                     ByT5Tokenizer.from_pretrained(self.base, subfolder="tokenizer_2"))
        with torch.inference_mode():          # the pipeline's own prompt functions; no video parts are loaded yet
            for p in [*prompts, ""]:
                e, em = Pipe._get_mllm_prompt_embeds(text_encoder=text, tokenizer=tok, prompt=[p], device=self.device)
                g, gm = Pipe._get_byt5_prompt_embeds(tokenizer=tok2, text_encoder=glyph, prompt=[p], device=self.device)
                self.embeds.append({"prompt_embeds": e.cpu(), "prompt_embeds_mask": em.cpu(), "prompt_embeds_2": g.cpu(),
                                    "prompt_embeds_mask_2": gm.cpu()})
        self.nothing = {f"negative_{k}": v for k, v in self.embeds.pop().items()}
        del text, glyph
        d.forget()

    def load(self, w: int, h: int, n: int) -> None:
        from diffusers import HunyuanVideo15ImageToVideoPipeline as Pipe
        _ol.progress(0.06, f"Loading {self.m['title']}")
        t0 = time.time()
        self.pipe = quiet(Pipe.from_pretrained(self.base, text_encoder=None, tokenizer=None, text_encoder_2=None, tokenizer_2=None,
                                               torch_dtype=self.dtype))
        _ol.log(f"{self.m['title']} loaded in {time.time() - t0:.0f}s")
        tokens = (w // 16) * (h // 16) * ((n - 1) // 4 + 1)
        self.fit = d.Fit(self.pipe, 1.2 + 6.5e-5 * tokens, "Choose a shorter video.")

    def tile(self, vae, size: int) -> None:
        if size:
            vae.enable_tiling(size, size, size // vae.spatial_compression_ratio, size // vae.spatial_compression_ratio, 0.25)
        else:
            vae.disable_tiling()

    def scaled(self, z):
        vae = self.pipe.vae
        return z.to(self.device, vae.dtype) / vae.config.scaling_factor

    def shoot(self, which: int, w: int, h: int, n: int, seed: int, bar, image=None, steps: int = 0):
        torch = self.torch
        if image is None:
            _ol.fail("HunyuanVideo starts from a picture: add one, or choose ‘Paint the first frame’.")
        self.pipe.progress_bar = bar

        def make():
            emb = {k: v.to(self.device) for k, v in {**self.embeds[which], **self.nothing}.items()}
            return self.pipe(image=image, **emb, num_frames=n, num_inference_steps=steps or self.default_steps,
                             generator=torch.Generator("cpu").manual_seed(seed), output_type="latent").frames
        return self.decode(self.fit.run(make))


def film(spec, wanted: str) -> Film:
    models = spec.get("models") or {}
    key = wanted if wanted in MODELS else ("fast" if models.get("fastwan22-5b") or not models.get("hunyuan15-i2v") else "hunyuan")
    return (Hunyuan if key == "hunyuan" else Wan)(spec, key)


def same_colours(new: np.ndarray, last: np.ndarray) -> np.ndarray:
    """A clip that continues another one starts a shade off: match its first frame's colours to the last frame it
    continues, with one steady correction for the whole clip."""
    a, b = new[0].reshape(-1, 3).astype(np.float32), last.reshape(-1, 3).astype(np.float32)
    ma, mb, sa, sb = a.mean(0), b.mean(0), a.std(0) + 1e-3, b.std(0) + 1e-3
    gain = np.clip(sb / sa, 0.9, 1.1)
    if np.abs(mb - ma).max() < 0.4 and np.abs(gain - 1).max() < 0.004:
        return new
    lut = np.stack([np.clip((np.arange(256) - ma[c]) * gain[c] + mb[c], 0, 255).round().astype(np.uint8) for c in range(3)])
    return np.stack([lut[c][new[..., c]] for c in range(3)], -1)
