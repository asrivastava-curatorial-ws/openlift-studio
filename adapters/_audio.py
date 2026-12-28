"""Audio helpers shared by OpenLift's audio adapters.

Decoding any audio or video file to float32, writing WAV / FLAC / MP3 / OGG / Opus / M4A, loudness
(ITU-R BS.1770 / EBU R128) and true peak, a look-ahead peak limiter, silence trimming, fades and
seamless loops. Needs numpy and soundfile; ffmpeg comes from imageio-ffmpeg when it is installed,
otherwise from PATH; pyloudnorm and scipy are used when present (the audio tools environment has both).
Arrays are float32, shaped [samples, channels].
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

import _ol

SF_READ = {".wav", ".flac", ".ogg", ".oga", ".aif", ".aiff", ".mp3"}
FORMATS = {  # extension -> (ffmpeg codec args, label)
    "wav": ([], "WAV 24-bit"),
    "flac": ([], "FLAC"),
    "mp3": (["-c:a", "libmp3lame", "-b:a", "320k"], "MP3 320 kb/s"),
    "ogg": (["-c:a", "libvorbis", "-q:a", "6"], "Ogg Vorbis"),
    "opus": (["-c:a", "libopus", "-b:a", "160k", "-ar", "48000"], "Opus 160 kb/s"),
    "m4a": (["-c:a", "aac", "-b:a", "256k"], "AAC 256 kb/s"),
}
AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".aif", ".aiff", ".wma"}
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpg", ".mpeg", ".wmv"}


class NoAudio(Exception):
    pass


def ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001 - not installed, or no binary for this platform
        exe = shutil.which("ffmpeg")
        if not exe:
            _ol.fail("ffmpeg is missing from this tool's environment. Reinstall the tool from Engines.")
        return exe


def run_ffmpeg(args: list, what: str) -> None:
    cmd = [ffmpeg(), "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *map(str, args)]
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").strip()
        if "does not contain any stream" in err or "matches no streams" in err:
            raise NoAudio(what)
        raise RuntimeError(f"{what}: ffmpeg failed: {err[-600:]}")


def load(path: str | Path, sr: int | None = None, mono: bool = False) -> tuple[np.ndarray, int]:
    """Any audio file, or the sound of a video file, as float32 [n, ch]. Raises NoAudio for silent videos."""
    import soundfile as sf
    path = Path(path)
    data = rate = None
    if path.suffix.lower() in SF_READ:
        try:
            data, rate = sf.read(str(path), dtype="float32", always_2d=True)
        except Exception:  # noqa: BLE001 - unusual codec inside a known container: let ffmpeg decode it
            data = None
    if data is None:
        with tempfile.TemporaryDirectory(prefix="ol-audio-") as tmp:
            wav = Path(tmp) / "decoded.wav"
            run_ffmpeg(["-i", path, "-vn", "-map", "0:a:0", "-c:a", "pcm_f32le", wav], f"Reading the sound of {path.name}")
            data, rate = sf.read(str(wav), dtype="float32", always_2d=True)
    if mono and data.shape[1] > 1:
        data = data.mean(axis=1, keepdims=True)
    if sr and rate != sr:
        data = resample(data, rate, sr)
        rate = sr
    return np.ascontiguousarray(data, dtype=np.float32), int(rate)


def has_audio(path: str | Path) -> bool:
    try:
        load(path)
        return True
    except NoAudio:
        return False


def resample(data: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return data
    from scipy.signal import resample_poly
    f = Fraction(sr_to, sr_from).limit_denominator(1000)
    return resample_poly(data, f.numerator, f.denominator, axis=0).astype(np.float32)


def channels(data: np.ndarray, n: int) -> np.ndarray:
    if data.shape[1] == n:
        return data
    if n == 1:
        return data.mean(axis=1, keepdims=True)
    if data.shape[1] == 1:
        return np.repeat(data, n, axis=1)
    return data[:, :n]


def save(path: str | Path, data: np.ndarray, sr: int) -> Path:
    """Write by extension: .wav (24-bit PCM), .flac (24-bit), else encoded by ffmpeg (see FORMATS)."""
    import soundfile as sf
    path = Path(path)
    ext = path.suffix.lower().lstrip(".")
    data = np.clip(np.nan_to_num(data), -1.0, 1.0)
    if ext in ("wav", "flac"):
        sf.write(str(path), data, sr, subtype="PCM_24")
        return path
    if ext not in FORMATS:
        raise ValueError(f"unknown audio format: {ext}")
    with tempfile.TemporaryDirectory(prefix="ol-audio-") as tmp:
        wav = Path(tmp) / "mix.wav"
        sf.write(str(wav), data, sr, subtype="FLOAT")
        run_ffmpeg(["-i", wav, *FORMATS[ext][0], path], f"Encoding {path.name}")
    return path


def mux_video(video: Path, audio: np.ndarray, sr: int, out: Path) -> Path:
    """Copy the picture of `video` (no re-encoding) and give it this soundtrack (AAC 256 kb/s)."""
    import soundfile as sf
    with tempfile.TemporaryDirectory(prefix="ol-mux-") as tmp:
        wav = Path(tmp) / "track.wav"
        sf.write(str(wav), np.clip(audio, -1, 1), sr, subtype="FLOAT")
        run_ffmpeg(["-i", video, "-i", wav, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-af", "apad",
                    "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", out], f"Writing {out.name}")
    return out


def video_duration(path: Path) -> float:
    """Length of a video in seconds (ffmpeg -i reports it on stderr)."""
    r = subprocess.run([ffmpeg(), "-hide_banner", "-i", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    text = r.stderr.decode("utf-8", "replace")
    import re
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
    if not m:
        raise RuntimeError(f"Could not read the length of {path.name}")
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


# ----------------------------------------------------------------------------- measuring
def db(x: float) -> float:
    return 20 * math.log10(x) if x > 0 else -math.inf


def loudness(data: np.ndarray, sr: int) -> float:
    """Integrated loudness in LUFS (ITU-R BS.1770-4, gated). -inf for silence or clips under 0.4 s."""
    if len(data) < int(0.4 * sr) + 1:
        return -math.inf
    import pyloudnorm
    x = data[:, 0] if data.shape[1] == 1 else data
    with np.errstate(divide="ignore"):
        return float(pyloudnorm.Meter(sr).integrated_loudness(x))


def true_peak(data: np.ndarray, sr: int, block_s: float = 10.0) -> float:
    """True peak in dBTP: 4x oversampled, in blocks so long files stay within memory."""
    from scipy.signal import resample_poly
    if not len(data):
        return -math.inf
    peak = float(np.max(np.abs(data)))
    if sr >= 176400:
        return db(peak)
    step, pad = int(block_s * sr), 64
    for i in range(0, len(data), step):
        a, b = max(0, i - pad), min(len(data), i + step + pad)
        up = resample_poly(data[a:b], 4, 1, axis=0)
        peak = max(peak, float(np.max(np.abs(up[(i - a) * 4: (i - a + min(step, len(data) - i)) * 4]))))
    return db(peak)


# ----------------------------------------------------------------------------- processing
def limit(data: np.ndarray, sr: int, ceiling_db: float = -1.0, lookahead_ms: float = 5.0) -> tuple[np.ndarray, float]:
    """Look-ahead peak limiter. The gain curve is a moving average of a moving minimum of the needed
    reduction, so it never lets a sample through above the ceiling and never steps abruptly.
    Returns (audio, largest reduction in dB)."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    c = 10 ** ((ceiling_db - 0.2) / 20)  # 0.2 dB headroom for inter-sample peaks; checked afterwards
    peak = np.max(np.abs(data), axis=1)
    if not len(peak) or float(peak.max()) <= c:
        return data, 0.0
    need = np.minimum(1.0, c / np.maximum(peak, 1e-12)).astype(np.float32)
    h = max(1, int(sr * lookahead_ms / 1000))
    g = minimum_filter1d(need, size=2 * h + 1, mode="nearest")
    g = uniform_filter1d(g, size=h | 1, mode="nearest")  # half-width h/2 <= h keeps g <= need everywhere
    g = np.minimum(g, need)
    out = data * g[:, None]
    tp = true_peak(out, sr)
    if tp > ceiling_db:
        out *= 10 ** ((ceiling_db - tp) / 20)
    return out.astype(np.float32), float(-db(float(g.min())))


def normalise(data: np.ndarray, sr: int, target_lufs: float, ceiling_db: float = -1.0) -> tuple[np.ndarray, dict]:
    """Bring integrated loudness to target_lufs, keeping true peaks under ceiling_db with the limiter.
    If limiting costs more than 0.5 LU, the gain is raised once more to make up for it."""
    before = loudness(data, sr)
    info = {"lufs_before": before, "tp_before": true_peak(data, sr)}
    if not math.isfinite(before):
        info.update(lufs_after=before, tp_after=info["tp_before"], gain_db=0.0, limited_db=0.0)
        return data, info
    gain_db = target_lufs - before
    out, red = limit(data * 10 ** (gain_db / 20), sr, ceiling_db)
    after = loudness(out, sr)
    if math.isfinite(after) and target_lufs - after > 0.5:
        gain_db += min(6.0, target_lufs - after)
        out, red = limit(data * 10 ** (gain_db / 20), sr, ceiling_db)
        after = loudness(out, sr)
    info.update(lufs_after=after, tp_after=true_peak(out, sr), gain_db=gain_db, limited_db=red)
    return out, info


def trim_silence(data: np.ndarray, sr: int, threshold_db: float = -50.0, pad_s: float = 0.05) -> tuple[np.ndarray, float, float]:
    """Cut silence at both ends (below threshold_db, or 45 dB under the peak if that is higher).
    Returns (audio, seconds cut at the start, seconds cut at the end)."""
    env = np.max(np.abs(data), axis=1)
    if not len(env) or env.max() <= 0:
        return data, 0.0, 0.0
    thr = max(10 ** (threshold_db / 20), float(env.max()) * 10 ** (-45 / 20))
    loud = np.flatnonzero(env > thr)
    if not len(loud):
        return data, 0.0, 0.0
    pad = int(pad_s * sr)
    a, b = max(0, loud[0] - pad), min(len(data), loud[-1] + pad + 1)
    return data[a:b], a / sr, (len(data) - b) / sr


def fade(data: np.ndarray, sr: int, fade_in: float = 0.0, fade_out: float = 0.0) -> np.ndarray:
    """Equal-power (sine) fades."""
    out = data.copy()
    n = len(out)
    fi, fo = min(n, int(fade_in * sr)), min(n, int(fade_out * sr))
    if fi > 1:
        out[:fi] *= np.sin(np.linspace(0, np.pi / 2, fi, dtype=np.float32))[:, None]
    if fo > 1:
        out[n - fo:] *= np.cos(np.linspace(0, np.pi / 2, fo, dtype=np.float32))[:, None]
    return out


def make_loop(data: np.ndarray, sr: int, crossfade_s: float = 2.0) -> tuple[np.ndarray, float]:
    """A seamless loop: the last `crossfade` seconds are blended (equal power) into the first ones, and the
    result starts where that blend ends, so playing it on repeat has no click and no gap.
    Returns (loop, crossfade actually used in seconds); the loop is that much shorter than the input."""
    n = len(data)
    L = min(int(crossfade_s * sr), n // 3)
    if L < int(0.01 * sr):
        return data, 0.0
    t = np.linspace(0, np.pi / 2, L, dtype=np.float32)[:, None]
    head, tail = data[:L], data[n - L:]
    blend = tail * np.cos(t) + head * np.sin(t)
    return np.concatenate([data[L:n - L], blend]).astype(np.float32), L / sr


def loop_to(data: np.ndarray, n: int, sr: int, crossfade_s: float = 1.0) -> np.ndarray:
    """Repeat audio (with crossfaded joins) until it is n samples long."""
    if len(data) >= n:
        return data[:n]
    loop, _ = make_loop(data, sr, crossfade_s)
    reps = int(np.ceil(n / max(1, len(loop))))
    return np.tile(loop, (reps, 1))[:n]


def envelope(data: np.ndarray, sr: int, frame_s: float = 0.02) -> tuple[np.ndarray, float]:
    """RMS level per frame in dBFS (frames of frame_s seconds). Returns (levels, frame rate)."""
    hop = max(1, int(sr * frame_s))
    x = np.mean(data.astype(np.float64) ** 2, axis=1)
    n = len(x) // hop
    if n == 0:
        return np.array([-120.0]), 1 / frame_s
    rms = np.sqrt(x[: n * hop].reshape(n, hop).mean(axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-6)), sr / hop


def fmt_lufs(v: float) -> str:
    return "silent" if not math.isfinite(v) else f"{v:.1f}"


def env_path() -> None:
    """Some tools call ``ffmpeg`` by that name: put the bundled one on PATH under it (its own file name has a version)."""
    try:
        exe = Path(ffmpeg())
    except SystemExit:
        return
    folder = exe.parent
    if exe.stem != "ffmpeg":
        folder = Path(tempfile.gettempdir()) / f"openlift-ffmpeg-{os.getpid()}"
        link = folder / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        try:
            folder.mkdir(parents=True, exist_ok=True)
            if not link.exists():
                try:
                    link.symlink_to(exe)
                except OSError:                     # Windows without developer mode
                    shutil.copy2(exe, link)
            import atexit
            atexit.register(shutil.rmtree, folder, ignore_errors=True)
        except OSError:
            folder = exe.parent
    os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")
