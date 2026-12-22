"""Stand-in for resemble-perth: PerthImplicitWatermarker marks the audio (here: logs it, scales by 0.999)."""
import numpy as np

from _log import log


class PerthImplicitWatermarker:
    def apply_watermark(self, wav, sample_rate=None, watermark=None):
        wav = np.asarray(wav, np.float32)
        log("perth_watermark", samples=int(wav.size), sr=sample_rate)
        return wav * np.float32(0.999)
