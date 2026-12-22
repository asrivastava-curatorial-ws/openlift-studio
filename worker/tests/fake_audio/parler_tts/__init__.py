"""Stand-in for parler-tts 0.2.3: from_pretrained, config.sampling_rate / text_encoder, and generate()."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import torch
from _log import fail, log


class ParlerTTSForConditionalGeneration:
    def __init__(self, path):
        self.config = SimpleNamespace(sampling_rate=44100, text_encoder=SimpleNamespace(_name_or_path="google/flan-t5-large"))

    @classmethod
    def from_pretrained(cls, path, torch_dtype=None, **k):
        assert Path(path).is_dir(), path
        log("parler_load", dtype=torch_dtype)
        return cls(path)

    def to(self, device):
        log("parler_to", device=device)
        return self

    def eval(self):
        return self

    def generate(self, input_ids=None, attention_mask=None, prompt_input_ids=None, prompt_attention_mask=None, **k):
        if fail("generate"):
            raise RuntimeError("CUDA out of memory (stand-in)")
        n = int(44100 * 0.05 * prompt_input_ids.shape[-1])
        t = np.arange(n) / 44100
        log("parler_generate", prompt_len=int(prompt_input_ids.shape[-1]))
        return torch.Tensor((0.25 * np.sin(2 * np.pi * 220 * t))[None].astype(np.float32))
