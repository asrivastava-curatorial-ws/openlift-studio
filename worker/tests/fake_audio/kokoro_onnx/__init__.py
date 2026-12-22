"""Stand-in for kokoro-onnx 0.6.1's Kokoro class (same constructor and create() signature)."""
from pathlib import Path

import numpy as np

from _log import log

SAMPLE_RATE = 24000


class Kokoro:
    def __init__(self, model_path, voices_path, espeak_config=None, vocab_config=None):
        assert Path(model_path).is_file() and Path(voices_path).is_file()
        log("kokoro_init", model=Path(model_path).name, voices=Path(voices_path).name)

    def get_voices(self):
        return ["af_heart", "am_michael", "hf_alpha", "hm_omega"]

    def create(self, text, voice, speed=1.0, lang="en-us", is_phonemes=False, trim=True, sentence_pause=0.25,
               clause_pause=0.1, continuous=False):
        log("kokoro_create", text=text, voice=voice, speed=speed, lang=lang)
        n = int(SAMPLE_RATE * 0.06 * len(text) / speed)
        t = np.arange(n) / SAMPLE_RATE
        return (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32), SAMPLE_RATE
