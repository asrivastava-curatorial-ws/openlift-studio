"""Stand-in for chatterbox.vc at commit ab55923c: ChatterboxVC(s3gen, device, ref_dict), set_target_voice, generate."""
from pathlib import Path

import numpy as np
import perth
import soundfile as sf
import torch

from _log import log


class ChatterboxVC:
    def __init__(self, s3gen, device, ref_dict=None):
        assert s3gen.loaded, "S3Gen weights not loaded"
        self.sr = 24000
        self.device = device
        self.ref_dict = ref_dict
        self.watermarker = perth.PerthImplicitWatermarker()
        log("vc_init", device=device, builtin_voice=ref_dict is not None)

    def set_target_voice(self, wav_fpath):
        assert Path(wav_fpath).is_file()
        self.ref_dict = {"ref": str(wav_fpath)}
        log("vc_target", reference=Path(wav_fpath).name)

    def generate(self, audio, target_voice_path=None):
        if target_voice_path:
            self.set_target_voice(target_voice_path)
        assert self.ref_dict is not None
        a, sr = sf.read(str(audio), dtype="float32", always_2d=True)
        seconds = len(a) / sr
        log("vc_generate", seconds=round(seconds, 3))
        n = int(round(seconds * self.sr * 1.01))          # the real model's length differs a little
        wav = (0.2 * np.sin(2 * np.pi * 220 * np.arange(n) / self.sr)).astype(np.float32)
        return torch.Tensor(self.watermarker.apply_watermark(wav, sample_rate=self.sr)).unsqueeze(0)
