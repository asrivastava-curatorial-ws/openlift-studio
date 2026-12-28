"""Shared by the image and video adapters: loading pipelines from local downloads, fitting them on the GPU,
progress, picture sizes, and pictures that carry a record of how they were made.

Environment: diffusion (diffusers, transformers, PyTorch).
"""

from __future__ import annotations

import gc
import json
import re
import time
from pathlib import Path

import _ol

GB = 1024**3
RATIOS = {"1:1": (1, 1), "4:3": (4, 3), "3:2": (3, 2), "16:9": (16, 9), "21:9": (21, 9), "2:1": (2, 1), "3:4": (3, 4),
          "2:3": (2, 3), "9:16": (9, 16), "A4 portrait": (210, 297), "A4 landscape": (297, 210)}
SOURCE_TYPE = "http://cv.iptc.org/newscodes/digitalsourcetype/"     # IPTC: how a picture came about
XMP = ('<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?><x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
       'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" '
       'xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" Iptc4xmpExt:DigitalSourceType="{kind}"/>'
       '</rdf:RDF></x:xmpmeta><?xpacket end="w"?>')


def torch_setup():
    """(torch, device, dtype). Without a GPU everything still runs, slowly: used by the tests."""
    import torch
    cuda = torch.cuda.is_available()
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
    return torch, ("cuda" if cuda else "cpu"), (torch.bfloat16 if cuda else torch.float32)


def need(spec, model_id: str, title: str) -> str:
    folder = (spec.get("models") or {}).get(model_id)
    if not folder:
        _ol.fail(f"{title} is not downloaded: open Engines → Image and video studio and download it.")
    return str(folder)


def one_file(folder: str | Path, pattern: str) -> Path:
    files = sorted(Path(folder).rglob(pattern))
    if not files:
        _ol.fail(f"No {pattern} in {folder}: download this model again in Engines.")
    return files[0]


# ----------------------------------------------------------------------------- memory
def module_gb(m) -> float:
    try:
        return sum(p.numel() * p.element_size() for p in list(m.parameters()) + list(m.buffers())) / GB
    except Exception:  # noqa: BLE001
        return 0.0


def free_gb() -> float:
    import torch
    return torch.cuda.mem_get_info()[0] / GB if torch.cuda.is_available() else 0.0


def free_ram_gb() -> float:
    try:
        import psutil
        return psutil.virtual_memory().available / GB
    except Exception:  # noqa: BLE001
        return 0.0


def forget() -> None:
    """Give the memory of dropped models back before the next one is loaded."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def is_oom(e: BaseException) -> bool:
    return "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError"


class Fit:
    """Puts a pipeline where it fits, and uses a more frugal way when the memory runs out after all.

    0  everything on the GPU
    1  one part at a time on the GPU (the main model, then the decoder)
    2  the main model block by block from RAM: slower, but a model larger than the GPU still runs
    """

    WAYS = ("all on the GPU", "one part at a time on the GPU", "block by block from RAM (slower)")

    def __init__(self, pipe, work_gb: float, hint: str = "Choose a smaller size, or close other programs that use the GPU."):
        self.pipe, self.work, self.hint, self.way = pipe, work_gb, hint, -1
        self.place()

    def parts(self) -> dict:
        import torch
        return {k: v for k, v in self.pipe.components.items() if isinstance(v, torch.nn.Module)}

    def place(self, at_least: int = 0) -> None:
        import torch
        if not torch.cuda.is_available():
            self.way = 0
            return
        parts = self.parts()
        gb = {k: module_gb(v) for k, v in parts.items()}
        if self.way >= 0:                               # move everything back to RAM before choosing again
            self.pipe.remove_all_hooks()
            for m in parts.values():
                m.to("cpu")
            forget()
        free, total, big = free_gb(), sum(gb.values()), max(gb.values(), default=0.0)
        way = 0 if total + self.work <= free else 1 if big + self.work <= free else 2
        self.way = max(way, at_least)
        if self.way == 0:
            self.pipe.to("cuda")
        elif self.way == 1:
            self.pipe.enable_model_cpu_offload()
        else:
            main = max(gb, key=gb.get)
            for k, m in parts.items():
                if k != main:
                    m.to("cuda")
            from diffusers.hooks import apply_group_offloading
            apply_group_offloading(parts[main], onload_device=torch.device("cuda"), offload_device=torch.device("cpu"),
                                   offload_type="block_level", num_blocks_per_group=1, use_stream=True,
                                   low_cpu_mem_usage=free_ram_gb() < 1.6 * gb[main] + 4)
        sizes = ", ".join(f"{k} {v:.1f}" for k, v in sorted(gb.items(), key=lambda x: -x[1]) if v >= 0.05)
        _ol.log(f"GPU memory: {free:.1f} GB free; model parts in GB: {sizes} → {self.WAYS[self.way]}")

    def run(self, make):
        while True:
            try:
                return make()
            except Exception as e:  # noqa: BLE001 - only out-of-memory is handled, everything else is raised again
                if not is_oom(e):
                    raise
                if self.way >= 2:
                    _ol.fail(f"The GPU ran out of memory ({free_gb():.1f} GB free). {self.hint}")
            forget()
            _ol.log(f"Out of GPU memory; trying again {self.WAYS[self.way + 1]}")
            self.place(self.way + 1)


class StepBar:
    """Takes the place of diffusers' console bar and reports each step to OpenLift."""

    def __init__(self, start: float, end: float, label: str):
        self.start, self.end, self.label, self.total, self.i, self.t0 = start, end, label, 1, 0, time.time()

    def __call__(self, iterable=None, total=None, **_):
        self.total, self.i, self.t0 = max(1, int(total or 1)), 0, time.time()
        _ol.progress(self.start, self.label)
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def update(self, n: int = 1):
        self.i += n
        left = (time.time() - self.t0) / self.i * (self.total - self.i)
        _ol.progress(self.start + (self.end - self.start) * min(1.0, self.i / self.total),
                     f"{self.label}: step {self.i} of {self.total}" + (f", about {left:.0f} s left" if left > 8 else ""))


# ----------------------------------------------------------------------------- sizes
def fit_size(ratio: tuple[float, float], megapixels: float, multiple: int = 16) -> tuple[int, int]:
    """(width, height) of about this many megapixels, in steps the model accepts."""
    rw, rh = ratio
    h = (megapixels * 1_048_576 * rh / rw) ** 0.5
    w = h * rw / rh

    def snap(x):
        return max(multiple * 4, int(round(x / multiple)) * multiple)
    return snap(w), snap(h)


def slug(text: str, default: str = "picture") -> str:
    s = "-".join(re.findall(r"[a-z0-9]+", (text or "").lower())[:6])[:48].strip("-")
    return s or default


# ----------------------------------------------------------------------------- pictures with their record
def picture_info(record: dict, composite: bool = False):
    from PIL.PngImagePlugin import PngInfo
    info = PngInfo()
    info.add_text("Software", "OpenLift Studio")
    info.add_text("OpenLift", json.dumps(record, ensure_ascii=True))
    info.add_itxt("XML:com.adobe.xmp", XMP.format(kind=SOURCE_TYPE + (
        "compositeWithTrainedAlgorithmicMedia" if composite else "trainedAlgorithmicMedia")))
    return info


def save_picture(image, path: Path, record: dict, composite: bool = False) -> None:
    """PNG with how it was made (prompt, model, seed) and the IPTC mark for AI-made pictures."""
    record = {"app": "OpenLift Studio", "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "generated": not composite, **record}
    image.save(path, pnginfo=picture_info(record, composite))


def unique(folder: Path, stem: str, ext: str) -> Path:
    p, k = folder / f"{stem}{ext}", 2
    while p.exists():
        p, k = folder / f"{stem}-{k}{ext}", k + 1
    return p


def load_image(path: str | Path, max_side: int = 0):
    """RGB, upright (EXIF), optionally limited in size."""
    from PIL import Image, ImageOps
    try:
        im = ImageOps.exif_transpose(Image.open(path))
    except Exception as e:  # noqa: BLE001
        _ol.fail(f"{Path(path).name} could not be read as a picture ({e}).")
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
    im = im.convert("RGB")
    if max_side and max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    return im


# ----------------------------------------------------------------------------- image models
IMAGE_MODELS = {
    "klein": {"id": "flux2-klein-4b", "title": "FLUX.2 klein 4B", "steps": 4, "licence": "Apache-2.0"},
    "zimage": {"id": "z-image-turbo", "title": "Z-Image Turbo", "steps": 9, "licence": "Apache-2.0"},
    "qwen": {"id": "qwen-image-2512", "title": "Qwen-Image 2512", "steps": 4, "licence": "Apache-2.0",
             "with": ["qwen-image-base", "qwen-image-lightning"]},
    "qwen-edit": {"id": "qwen-image-edit-2511", "title": "Qwen-Image-Edit 2511", "steps": 4, "licence": "Apache-2.0",
                  "with": ["qwen-image-base", "qwen-image-edit-base", "qwen-image-edit-lightning"]},
}
# the scheduler settings Qwen-Image-Lightning was distilled with (ModelTC, generate_with_diffusers.py)
LIGHTNING = {"base_image_seq_len": 256, "base_shift": 1.0986122886681098, "invert_sigmas": False, "max_image_seq_len": 8192,
             "max_shift": 1.0986122886681098, "num_train_timesteps": 1000, "shift": 1.0, "shift_terminal": None,
             "stochastic_sampling": False, "time_shift_type": "exponential", "use_beta_sigmas": False,
             "use_dynamic_shifting": True, "use_exponential_sigmas": False, "use_karras_sigmas": False}


def pick_image_model(spec, wanted: str, order: list[str]) -> str:
    models = spec.get("models") or {}
    if wanted not in ("", "auto", None):
        return wanted
    for k in order:
        if all(models.get(i) for i in [IMAGE_MODELS[k]["id"], *IMAGE_MODELS[k].get("with", [])]):
            return k
    return order[-1]


def to(x, device):
    import torch
    if isinstance(x, torch.Tensor):
        return x.to(device)
    return [to(v, device) for v in x] if isinstance(x, list) else x


class Painter:
    """An image model used in two stages, so that 16 GB (and with patience 8 GB) is enough: the text encoder turns
    every description into numbers and is dropped again; then the picture model is loaded and paints."""

    def __init__(self, spec, key: str, panorama: bool = False, inpaint: bool = False):
        self.spec, self.key, self.m = spec, key, IMAGE_MODELS[key]
        self.torch, self.device, self.dtype = torch_setup()
        self.panorama, self.inpaint = panorama, inpaint
        self.embeds: list[dict] = []
        self.pipe = self.fit = None

    # -- 1. descriptions → numbers
    def _reader(self):
        t = self.m["title"]
        if self.key in ("qwen", "qwen-edit"):
            from transformers import Qwen2_5_VLForConditionalGeneration
            base = need(self.spec, "qwen-image-base", "Qwen-Image’s text encoder")
            quant = {}
            if self.device == "cuda":
                from transformers import BitsAndBytesConfig
                quant = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                                   bnb_4bit_compute_dtype=self.dtype)}
            text = Qwen2_5_VLForConditionalGeneration.from_pretrained(base, subfolder="text_encoder", dtype=self.dtype, **quant)
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(base, subfolder="tokenizer")
            if self.key == "qwen":
                from diffusers import QwenImagePipeline
                return QwenImagePipeline(scheduler=None, vae=None, text_encoder=text, tokenizer=tok, transformer=None)
            from diffusers import QwenImageEditPlusPipeline
            from transformers import AutoProcessor
            proc = AutoProcessor.from_pretrained(str(Path(need(self.spec, "qwen-image-edit-base", "Qwen-Image-Edit’s settings")) / "processor"))
            return QwenImageEditPlusPipeline(scheduler=None, vae=None, text_encoder=text, tokenizer=tok, processor=proc, transformer=None)
        from diffusers import Flux2KleinPipeline, ZImagePipeline
        cls = Flux2KleinPipeline if self.key == "klein" else ZImagePipeline
        return cls.from_pretrained(need(self.spec, self.m["id"], t), transformer=None, vae=None, torch_dtype=self.dtype)

    def read(self, prompts: list[str], images: list | None = None) -> None:
        """``images``: what Qwen-Image-Edit looks at together with the instruction."""
        torch = self.torch
        _ol.progress(0.03, "Reading the description")
        pipe = self._reader()
        gb = module_gb(pipe.text_encoder)
        dev = "cuda" if self.device == "cuda" and (gb + 0.9 < free_gb() or self.key in ("qwen", "qwen-edit")) else "cpu"
        if dev == "cuda" and self.key not in ("qwen", "qwen-edit"):      # the 4-bit one is there already
            pipe.text_encoder.to("cuda")
        with torch.inference_mode():
            for text in prompts:
                if self.key == "klein":
                    e, _ = pipe.encode_prompt(text, device=dev)
                    out = {"prompt_embeds": e}
                elif self.key == "zimage":
                    e, _ = pipe.encode_prompt(text, device=dev, do_classifier_free_guidance=False)
                    out = {"prompt_embeds": e}
                else:
                    kw = {}
                    if self.key == "qwen-edit":
                        from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import CONDITION_IMAGE_SIZE, calculate_dimensions
                        kw["image"] = []
                        for im in images or []:
                            cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, im.width / im.height)
                            kw["image"].append(pipe.image_processor.resize(im, ch, cw))
                    e, mask = pipe.encode_prompt(prompt=text, device=dev, **kw)
                    out = {"prompt_embeds": e, "prompt_embeds_mask": mask if mask is not None else
                           torch.ones(e.shape[:2], dtype=torch.long, device=e.device)}
                self.embeds.append({k: to(v, "cpu") for k, v in out.items()})
        del pipe
        forget()

    # -- 2. the picture model
    def _qwen(self):
        from diffusers import (AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, GGUFQuantizationConfig,
                               QwenImageEditPlusPipeline, QwenImagePipeline, QwenImageTransformer2DModel)
        edit = self.key == "qwen-edit"
        base = need(self.spec, "qwen-image-base", "Qwen-Image’s text encoder")
        cfg = need(self.spec, "qwen-image-edit-base", "Qwen-Image-Edit’s settings") if edit else base
        gguf = one_file(need(self.spec, self.m["id"], self.m["title"]), "*.gguf")
        transformer = QwenImageTransformer2DModel.from_single_file(
            str(gguf), quantization_config=GGUFQuantizationConfig(compute_dtype=self.dtype), config=str(cfg),
            subfolder="transformer", torch_dtype=self.dtype)
        kw = {"scheduler": FlowMatchEulerDiscreteScheduler.from_config(LIGHTNING), "text_encoder": None, "tokenizer": None,
              "vae": AutoencoderKLQwenImage.from_pretrained(base, subfolder="vae", torch_dtype=self.dtype), "transformer": transformer}
        pipe = QwenImageEditPlusPipeline(processor=None, **kw) if edit else QwenImagePipeline(**kw)
        lora = one_file(need(self.spec, "qwen-image-edit-lightning" if edit else "qwen-image-lightning", "The 4-step Lightning LoRA"),
                        "*4steps*.safetensors")
        pipe.load_lora_weights(str(lora.parent), weight_name=lora.name, adapter_name="lightning")
        if self.panorama:
            pano = one_file(need(self.spec, "qwen-360", "The 360° LoRA"), "*2512*.safetensors")
            pipe.load_lora_weights(str(pano.parent), weight_name=pano.name, adapter_name="pano")
            pipe.set_adapters(["lightning", "pano"], [1.0, 1.0])
        return pipe

    def load(self, megapixels: float = 1.0) -> None:
        t0 = time.time()
        _ol.progress(0.08, f"Loading {self.m['title']}")
        if self.key in ("qwen", "qwen-edit"):
            self.pipe = self._qwen()
        else:
            import diffusers
            cls = {"klein": diffusers.Flux2KleinInpaintPipeline if self.inpaint else diffusers.Flux2KleinPipeline,
                   "zimage": diffusers.ZImagePipeline}[self.key]
            self.pipe = cls.from_pretrained(need(self.spec, self.m["id"], self.m["title"]), text_encoder=None, tokenizer=None,
                                            torch_dtype=self.dtype)
        self.pipe.set_progress_bar_config(disable=True)
        _ol.log(f"{self.m['title']} loaded in {time.time() - t0:.0f}s")
        self.fit = Fit(self.pipe, 1.1 + 0.9 * megapixels)
        spare = free_gb() - (0 if self.fit.way == 0 else module_gb(self.pipe.transformer))
        if (megapixels > 1.6 or (self.device == "cuda" and spare < 1.2 + 2.2 * megapixels)) and hasattr(self.pipe.vae, "enable_tiling"):
            self.pipe.vae.enable_tiling()

    def paint(self, which: int, bar: StepBar, seed: int, steps: int = 0, **args):
        """One picture for description number ``which``."""
        torch = self.torch
        self.pipe.progress_bar = bar
        kw = {**model_arguments(self.key, steps or self.m["steps"]), **args}

        def make():
            emb = {k: to(v, self.device) for k, v in self.embeds[which].items()}
            return self.pipe(**emb, generator=torch.Generator("cpu").manual_seed(seed), **kw).images[0]
        return self.fit.run(make)

    def close(self) -> None:
        self.pipe = self.fit = None
        forget()


def model_arguments(key: str, steps: int) -> dict:
    """Each model's own recommended guidance: all four are distilled and run without classifier-free guidance."""
    if key == "zimage":
        return {"num_inference_steps": steps, "guidance_scale": 0.0}
    if key == "klein":
        return {"num_inference_steps": steps, "guidance_scale": 1.0}
    return {"num_inference_steps": steps, "true_cfg_scale": 1.0}
