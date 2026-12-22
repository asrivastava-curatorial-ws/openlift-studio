"""Stand-in for MMAudio's eval_utils at commit 974010a: ModelConfig, generate(), load_video()."""
import dataclasses
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

import torch
from _log import fail, log


@dataclasses.dataclass
class SequenceConfig:
    duration: float
    sampling_rate: int
    spectrogram_frame_rate: int
    latent_downsample_rate: int = 2
    clip_frame_rate: int = 8
    sync_frame_rate: int = 25
    sync_num_frames_per_segment: int = 16
    sync_step_size: int = 8
    sync_downsample_rate: int = 2

    @property
    def num_audio_frames(self) -> int:
        return int(self.duration * self.sampling_rate)

    @property
    def latent_seq_len(self) -> int:
        return int(np.ceil(self.duration * self.sampling_rate / self.spectrogram_frame_rate / self.latent_downsample_rate))

    @property
    def clip_seq_len(self) -> int:
        return int(self.duration * self.clip_frame_rate)

    @property
    def sync_seq_len(self) -> int:
        return int(self.duration * self.sync_frame_rate / 8)


CONFIG_44K = SequenceConfig(duration=8.0, sampling_rate=44100, spectrogram_frame_rate=512)


@dataclasses.dataclass
class ModelConfig:
    model_name: str
    model_path: Path
    vae_path: Path
    bigvgan_16k_path: Optional[Path]
    mode: str
    synchformer_ckpt: Path = Path('./ext_weights/synchformer_state_dict.pth')

    @property
    def seq_cfg(self) -> SequenceConfig:
        return CONFIG_44K


@dataclasses.dataclass
class VideoInfo:
    duration_sec: float
    fps: float
    clip_frames: object
    sync_frames: object
    all_frames: object = None


def load_video(video_path: Path, duration_sec: float, load_all_frames: bool = True) -> VideoInfo:
    import imageio_ffmpeg
    r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(video_path)], capture_output=True, text=True)
    dur = r.stderr.split("Duration: ")[1].split(",")[0].split(":")
    real = int(dur[0]) * 3600 + int(dur[1]) * 60 + float(dur[2])
    d = min(duration_sec, real)
    log("load_video", path=Path(video_path).name, asked=round(duration_sec, 3), got=round(d, 3))
    return VideoInfo(d, 25.0, torch.Tensor(np.zeros((int(d * 8), 3, 4, 4), np.float32)),
                     torch.Tensor(np.zeros((int(d * 25), 3, 4, 4), np.float32)))


def generate(clip_video, sync_video, text, *, negative_text=None, feature_utils, net, fm, rng, cfg_strength,
             clip_batch_size_multiplier=40, sync_batch_size_multiplier=40, image_input=False):
    if fail("generate"):
        raise RuntimeError("CUDA out of memory (stand-in)")
    n = net.seq_len_audio
    log("generate", batch=len(text), text=text[0], negative=negative_text[0] if negative_text else None,
        video=clip_video is not None, video_batch=None if clip_video is None else clip_video.shape[0],
        cfg=cfg_strength, steps=fm.num_steps, samples=n)
    t = np.arange(n) / 44100
    out = np.stack([(0.2 + 0.05 * i) * np.sin(2 * np.pi * (300 + 40 * i) * t) for i in range(len(text))])
    return torch.Tensor(out[:, None, :].astype(np.float32))
