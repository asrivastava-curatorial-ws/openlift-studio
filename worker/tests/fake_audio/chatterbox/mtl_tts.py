"""Stand-in for chatterbox.mtl_tts at commit ab55923c (from_local(..., t3_model), prepare_conditionals, generate)."""
from pathlib import Path

import numpy as np
import perth
import torch

from _log import fail, log

SUPPORTED_LANGUAGES = {k: k for k in ("ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko",
                                      "ms", "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh")}


class ChatterboxMultilingualTTS:
    def __init__(self, device):
        self.sr = 24000
        self.device = device
        self.conds = None
        self.watermarker = perth.PerthImplicitWatermarker()

    @classmethod
    def from_local(cls, ckpt_dir, device, t3_model=None):
        ckpt = Path(ckpt_dir)
        for f in ("ve.pt", "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json"):
            assert (ckpt / f).exists(), f"{f} missing"
        name = {"v3": "t3_mtl23ls_v3.safetensors", "v2": "t3_mtl23ls_v2.safetensors"}.get(t3_model, t3_model)
        assert (ckpt / name).exists(), f"{name} missing"
        log("chatterbox_load", t3_model=t3_model, device=device)
        return cls(device)

    def prepare_conditionals(self, wav_fpath, exaggeration=0.5):
        assert Path(wav_fpath).is_file()
        self.conds = str(wav_fpath)
        log("chatterbox_conditionals", reference=Path(wav_fpath).name, exaggeration=exaggeration)

    def generate(self, text, language_id, audio_prompt_path=None, exaggeration=0.5, cfg_weight=0.5,
                 temperature=0.8, **k):
        if language_id not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language_id '{language_id}'")
        assert self.conds or audio_prompt_path, "Please `prepare_conditionals` first"
        if fail("oom"):
            raise RuntimeError("CUDA out of memory (stand-in)")
        log("chatterbox_generate", text=text, language_id=language_id, exaggeration=exaggeration, cfg_weight=cfg_weight)
        n = int(self.sr * (0.25 + 0.06 * len(text)))
        t = np.arange(n) / self.sr
        wav = (0.25 * np.sin(2 * np.pi * 180 * t) * (np.sin(np.pi * t / t[-1]) if n > 1 else 1)).astype(np.float32)
        return torch.Tensor(self.watermarker.apply_watermark(wav, sample_rate=self.sr)).unsqueeze(0)
