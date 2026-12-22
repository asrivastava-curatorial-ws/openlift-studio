"""Put a narration over a music bed (the music dips automatically while the voice speaks), optionally onto a
video, and level the result for kiosks.

Environment: audiotools.
Inputs: inputs.voice (narration: audio, or a video whose sound is the voice), inputs.music (optional music bed),
        inputs.video (optional picture to put the mix on).
Params: intro, outro, fade_out, voice_start, music_level, duck_depth, duck_attack, duck_release, loop_music,
        video_sound (replace | keep), preset / target_lufs / true_peak, format.
Outputs: mix_path, video_path (with a video)
"""

from __future__ import annotations

import math

import numpy as np

import _audio
import _ol
from audio_finish import mmss, settings, unique

SR = 48000


def voice_activity(voice: np.ndarray, sr: int, attack: float, release: float) -> np.ndarray:
    """0..1 per sample: 1 while the voice speaks. Short pauses (under 0.35 s) count as speech, so the music
    does not pump between words; attack and release shape how fast it dips and comes back."""
    lev, fps = _audio.envelope(voice, sr, 0.02)
    if not len(lev) or lev.max() < -70:
        return np.zeros(len(voice), np.float32)
    thr = max(lev.max() - 40.0, -55.0)
    on = lev > thr
    hold = int(0.35 * fps)
    idx = np.flatnonzero(on)
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= hold:
            on[a:b] = True
    a_k = 1 - math.exp(-1 / max(1e-3, attack * fps))
    r_k = 1 - math.exp(-1 / max(1e-3, release * fps))
    sm = np.zeros(len(on), np.float32)
    s = 0.0
    for i, v in enumerate(on):
        target = 1.0 if v else 0.0
        s += (target - s) * (a_k if target > s else r_k)
        sm[i] = s
    t_frames = (np.arange(len(sm)) + 0.5) / fps
    return np.interp(np.arange(len(voice)) / sr, t_frames, sm).astype(np.float32)


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    voices, musics, videos = spec.input_list("voice"), spec.input_list("music"), spec.input_list("video")
    if not voices:
        _ol.fail("Add the narration (an audio file).")
    if not musics and not videos:
        _ol.fail("Add a music bed, a video, or both.")
    target, ceiling = settings(p)
    _ol.progress(0.02, "Reading the narration")
    try:
        voice, _ = _audio.load(voices[0], sr=SR)
    except _audio.NoAudio:
        _ol.fail(f"{voices[0].name} has no sound.")
    voice = _audio.channels(voice, 2)
    voice, _, _ = _audio.trim_silence(voice, SR)
    v_l = _audio.loudness(voice, SR)
    if not math.isfinite(v_l):
        _ol.fail("The narration is silent.")

    video = videos[0] if videos else None
    intro, outro = float(p.get("intro", 2.0)), float(p.get("outro", 3.0))
    if video is not None:
        total = _audio.video_duration(video)
        start = float(p.get("voice_start", intro))
        if start + len(voice) / SR > total + 0.05:
            _ol.warn(f"The narration ({mmss(len(voice) / SR)}) runs past the end of the video ({mmss(total)}) "
                     f"from {start:.1f} s; it is cut at the end of the video.")
    else:
        start = intro
        total = intro + len(voice) / SR + outro
    n = int(round(total * SR))
    placed = np.zeros((n, 2), np.float32)
    a = int(round(start * SR))
    if a < n:
        seg = voice[: n - a]
        placed[a: a + len(seg)] = seg

    mix = placed.copy()
    if musics:
        _ol.progress(0.25, "Reading the music")
        try:
            music, _ = _audio.load(musics[0], sr=SR)
        except _audio.NoAudio:
            _ol.fail(f"{musics[0].name} has no sound.")
        music = _audio.channels(music, 2)
        m_l = _audio.loudness(music, SR)
        if len(music) < n:
            if p.get("loop_music", True):
                music = _audio.loop_to(music, n, SR, 1.5)
            else:
                music = np.concatenate([music, np.zeros((n - len(music), 2), np.float32)])
        music = music[:n]
        base = (v_l + float(p.get("music_level", -6.0)) - m_l) if math.isfinite(m_l) else 0.0
        _ol.progress(0.45, "Finding where the voice speaks")
        act = voice_activity(placed, SR, float(p.get("duck_attack", 0.15)), float(p.get("duck_release", 0.6)))
        gain_db = base - float(p.get("duck_depth", 12.0)) * act
        music = music * (10 ** (gain_db / 20))[:, None]
        music = _audio.fade(music, SR, 0.5, min(float(p.get("fade_out", 3.0)), total / 3))
        mix += music
        _ol.metric("ducking", f"{float(p.get('duck_depth', 12.0)):.0f} dB under the voice")

    if video is not None and p.get("video_sound", "replace") == "keep":
        try:  # the video's own sound stays underneath, 12 dB down, before the whole mix is levelled
            orig, _ = _audio.load(video, sr=SR)
            orig = _audio.channels(orig, 2)[:n]
            mix[: len(orig)] += orig * 10 ** (-12 / 20)
        except _audio.NoAudio:
            pass

    _ol.progress(0.65, "Levelling the mix")
    mix, info = _audio.normalise(mix, SR, target, ceiling)
    fmt = p.get("format", "wav")
    out = unique(spec.out_dir("audio"), f"{voices[0].stem}-mix", fmt)
    _audio.save(out, mix, SR)
    _ol.artifact("audio", out, f"{out.stem} · {_audio.fmt_lufs(info['lufs_after'])} LUFS · {mmss(total)}")
    _ol.output("mix_path", str(out))
    _ol.output("audio_path", str(out))
    _ol.metric("loudness", f"{_audio.fmt_lufs(info['lufs_after'])} LUFS")
    _ol.metric("peak", f"{info['tp_after']:.1f} dBTP")
    _ol.metric("length", mmss(total))
    if video is not None:
        _ol.progress(0.8, "Putting the mix on the video")
        vid = unique(spec.out_dir("videos"), f"{video.stem}-narrated", "mp4")
        _audio.mux_video(video, mix, SR, vid)
        _ol.artifact("video", vid, f"{vid.stem} · narration{' + music' if musics else ''}")
        _ol.output("video_path", str(vid))
    _ol.progress(1.0, "Mixed")


if __name__ == "__main__":
    main()
