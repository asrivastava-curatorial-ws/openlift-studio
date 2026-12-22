"""Stand-in for acestep.inference (ACE-Step 1.5 at 2e59c9d): the dataclasses carry upstream's exact field
names and defaults (generated from its source), so an argument ACE-Step does not know fails here too.
generate_music writes short WAV files and records what it was asked in $FAKE_ACESTEP_LOG."""
# flake8: noqa
from __future__ import annotations

import json
import math
import os
import struct
import uuid
import wave
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from acestep import _log


@dataclass
class GenerationParams:
    task_type: Any = "text2music"
    instruction: Any = "Fill the audio semantic mask based on the given conditions:"
    reference_audio: Any = None
    src_audio: Any = None
    audio_codes: Any = ""
    caption: Any = ""
    global_caption: Any = ""
    lyrics: Any = ""
    instrumental: Any = False
    vocal_language: Any = "unknown"
    bpm: Any = None
    keyscale: Any = ""
    timesignature: Any = ""
    duration: Any = -1.0
    enable_normalization: Any = True
    normalization_db: Any = -1.0
    fade_in_duration: Any = 0.0
    fade_out_duration: Any = 0.0
    latent_shift: Any = 0.0
    latent_rescale: Any = 1.0
    inference_steps: Any = 8
    seed: Any = -1
    guidance_scale: Any = 7.0
    use_adg: Any = False
    cfg_interval_start: Any = 0.0
    cfg_interval_end: Any = 1.0
    shift: Any = 1.0
    infer_method: Any = "ode"
    sampler_mode: Any = "euler"
    velocity_norm_threshold: Any = 0.0
    velocity_ema_factor: Any = 0.0
    dcw_enabled: Any = None
    dcw_mode: Any = "double"
    dcw_scaler: Any = 0.05
    dcw_high_scaler: Any = 0.02
    dcw_wavelet: Any = "haar"
    timesteps: Any = None
    repainting_start: Any = 0.0
    repainting_end: Any = -1
    chunk_mask_mode: Any = "auto"
    repaint_latent_crossfade_frames: Any = 10
    repaint_wav_crossfade_sec: Any = 0.0
    repaint_mode: Any = "balanced"
    repaint_strength: Any = 0.5
    retake_seed: Any = None
    retake_variance: Any = 0.0
    flow_edit_morph: Any = False
    flow_edit_source_caption: Any = ""
    flow_edit_source_lyrics: Any = ""
    flow_edit_n_min: Any = 0.0
    flow_edit_n_max: Any = 1.0
    flow_edit_n_avg: Any = 1
    audio_cover_strength: Any = 1.0
    cover_noise_strength: Any = 0.0
    thinking: Any = True
    lm_temperature: Any = 0.85
    lm_cfg_scale: Any = 2.0
    lm_top_k: Any = 0
    lm_top_p: Any = 0.9
    lm_negative_prompt: Any = "NO USER INPUT"
    use_cot_metas: Any = True
    use_cot_caption: Any = True
    use_cot_lyrics: Any = False
    use_cot_language: Any = True
    use_constrained_decoding: Any = True
    cot_bpm: Any = None
    cot_keyscale: Any = ""
    cot_timesignature: Any = ""
    cot_duration: Any = None
    cot_vocal_language: Any = "unknown"
    cot_caption: Any = ""
    cot_lyrics: Any = ""
    def to_dict(self):
        return dict(self.__dict__)


@dataclass
class GenerationConfig:
    batch_size: Any = 2
    allow_lm_batch: Any = False
    use_random_seed: Any = True
    seeds: Any = None
    lm_batch_chunk_size: Any = 8
    constrained_decoding_debug: Any = False
    audio_format: Any = "flac"
    mp3_bitrate: Any = "128k"
    mp3_sample_rate: Any = 48000


@dataclass
class CreateSampleResult:
    caption: Any = ""
    lyrics: Any = ""
    bpm: Any = None
    duration: Any = None
    keyscale: Any = ""
    language: Any = ""
    timesignature: Any = ""
    instrumental: Any = False
    status_message: Any = ""
    success: Any = True
    error: Any = None


@dataclass
class GenerationResult:
    audios: Any = field(default_factory=list)
    status_message: Any = ""
    extra_outputs: Any = field(default_factory=dict)
    success: Any = True
    error: Any = None


def _write_wav(path, seconds, sr, freq):
    n = int(seconds * sr)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            v = int(12000 * math.sin(2 * math.pi * freq * i / sr))
            frames += struct.pack("<hh", v, v)
        w.writeframes(bytes(frames))


def create_sample(llm_handler, query, instrumental=False, vocal_language=None, temperature=0.85, top_k=None,
                  top_p=None, repetition_penalty=1.0, use_constrained_decoding=True, constrained_decoding_debug=False):
    _log("create_sample", query=query, instrumental=instrumental, vocal_language=vocal_language, temperature=temperature)
    if not llm_handler.llm_initialized:
        return CreateSampleResult(success=False, error="LM not initialized")
    return CreateSampleResult(caption="gentle folk lullaby, soft female vocals, acoustic guitar",
                              lyrics="[Verse]\nTwinkle above the hills\n[Chorus]\nSleep now, little one",
                              bpm=72, duration=12.0, keyscale="D major", language=vocal_language or "en",
                              timesignature="3", instrumental=False, success=True)


def generate_music(dit_handler, llm_handler, params, config, save_dir=None, progress=None):
    assert isinstance(params, GenerationParams) and isinstance(config, GenerationConfig)
    if os.environ.get("FAKE_ACESTEP_FAIL") == "generate":
        return GenerationResult(success=False, error="CUDA out of memory (fake)")
    _log("generate_music", params=params.to_dict(), config=dict(config.__dict__),
         lm=bool(llm_handler is not None and llm_handler.llm_initialized), save_dir=save_dir)
    if progress:
        progress(0.1, "Phase 1: Generating CoT metadata (once for all items)...")
        progress(0.51, desc="Preparing inputs...")
        progress(0.8, desc="Decoding audio...")
        progress(0.99, desc="Preparing audio data...")
    sr = 48000
    seconds = params.duration if params.duration and params.duration > 0 else 2.0
    if params.task_type == "repaint" and params.src_audio:
        with wave.open(params.src_audio, "rb") as w:
            src = w.getnframes() / w.getframerate()
        seconds = max(src, params.repainting_end) + max(0.0, -params.repainting_start)
    elif params.task_type == "cover" and params.src_audio:
        with wave.open(params.src_audio, "rb") as w:
            seconds = w.getnframes() / w.getframerate()
    seconds = min(seconds, 3.0)
    seeds = list(config.seeds or [1000 + i for i in range(config.batch_size)])
    audios = []
    frames = int(seconds * 25)
    for i in range(config.batch_size):
        path = os.path.join(save_dir, f"{uuid.uuid4().hex}.{config.audio_format}")
        _write_wav(path, seconds, sr, 220.0 * (i + 1))
        audios.append({"path": path, "tensor": np.zeros((2, int(seconds * sr)), np.float32), "key": "k",
                        "sample_rate": sr, "params": {**params.to_dict(), "seed": seeds[i]}})
    b = config.batch_size
    extra = {"pred_latents": np.random.rand(b, frames, 64).astype(np.float32),
              "encoder_hidden_states": np.zeros((b, 4, 8), np.float32), "encoder_attention_mask": np.ones((b, 4), np.float32),
              "context_latents": np.zeros((b, frames, 8), np.float32), "lyric_token_idss": np.zeros((b, 6), np.int64),
              "lm_metadata": {"bpm": 96, "keyscale": "A minor", "timesignature": "4"} if llm_handler is not None and llm_handler.llm_initialized else None,
              "time_costs": {"pipeline_total_time": 3.5}}
    if os.environ.get("FAKE_ACESTEP_SAVE_MEMORY"):
        for k in ("encoder_hidden_states", "encoder_attention_mask", "context_latents", "lyric_token_idss"):
            extra.pop(k)
    return GenerationResult(audios=audios, status_message="ok", extra_outputs=extra, success=True, error=None)
