"""Stand-in for faster-whisper 1.2.1's WhisperModel: a fixed transcript with word timings."""
import os
from dataclasses import dataclass
from pathlib import Path

from _log import fail, log

__version__ = "1.2.1"


@dataclass
class Word:
    start: float
    end: float
    word: str
    probability: float


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str
    words: list


@dataclass
class TranscriptionInfo:
    language: str
    language_probability: float
    duration: float


SCRIPT = [(0.5, "Welcome to the museum of science and industry, where engines and machines tell their stories."),
          (6.0, "यह भाप इंजन उन्नीस सौ तेईस में बना था।")]


class WhisperModel:
    def __init__(self, model_size_or_path, device="auto", device_index=0, compute_type="default", cpu_threads=0, **k):
        assert Path(model_size_or_path).is_dir()
        if device == "cuda" and fail("cuda"):
            raise RuntimeError("Library libcudnn_ops.so.9 is not found (stand-in)")
        log("whisper_load", model=Path(model_size_or_path).name, device=device, compute_type=compute_type,
            ld=os.environ.get("LD_LIBRARY_PATH", ""))

    def transcribe(self, audio, language=None, task="transcribe", beam_size=5, initial_prompt=None,
                   word_timestamps=False, vad_filter=False, condition_on_previous_text=True,
                   hallucination_silence_threshold=None, **k):
        name = Path(audio).name if isinstance(audio, (str, os.PathLike)) else f"samples[{len(audio)}]"
        log("whisper_transcribe", audio=name, language=language, task=task, initial_prompt=initial_prompt,
            word_timestamps=word_timestamps, vad_filter=vad_filter)
        if fail("decode") and "broken" in name:   # faster-whisper 1.2.1 with PyAV 19 (2.2.0 smoke test)
            raise TypeError("open() got an unexpected keyword argument 'metadata_errors'")

        def gen():
            if fail("generate"):                               # decoding is lazy: GPU-library errors surface here
                raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
            for i, (t0, text) in enumerate(SCRIPT):
                words, t = [], t0
                for w in text.split():
                    words.append(Word(round(t, 2), round(t + 0.4, 2), " " + w, 0.9))
                    t += 0.45
                yield Segment(i, t0, round(t, 2), " " + text, words if word_timestamps else None)
        return gen(), TranscriptionInfo(language or "en", 0.97, 12.0)
