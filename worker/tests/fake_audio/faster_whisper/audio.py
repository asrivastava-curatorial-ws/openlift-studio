"""Stand-in for faster_whisper.audio: decode_audio reads WAV/FLAC with soundfile (the real one uses PyAV)."""
import numpy as np
import soundfile as sf

from _log import fail, log


def decode_audio(input_file, sampling_rate=16000, split_stereo=False):
    if fail("nosound"):
        raise ValueError("no audio stream (stand-in)")
    a, sr = sf.read(str(input_file), dtype="float32", always_2d=True)
    a = a.mean(axis=1)
    if sr != sampling_rate:
        n = int(round(len(a) * sampling_rate / sr))
        a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)
    log("decode_audio", file=str(input_file).rsplit("/", 1)[-1], sr=sampling_rate, samples=len(a))
    return a
