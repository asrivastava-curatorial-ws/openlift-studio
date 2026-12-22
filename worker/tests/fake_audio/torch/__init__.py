"""A very small stand-in for the parts of PyTorch the audio adapters touch (no real tensors)."""
import os
from types import SimpleNamespace

import numpy as np

from _log import log

float32, float16, bfloat16 = "float32", "float16", "bfloat16"


class _Cuda:
    @staticmethod
    def is_available():
        return os.environ.get("FAKE_CUDA", "1") != "0"

    @staticmethod
    def get_device_properties(i):
        return SimpleNamespace(total_memory=int(float(os.environ.get("FAKE_VRAM_GB", "16")) * 2**30), name="Fake GPU")


cuda = _Cuda()
backends = SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
                           cudnn=SimpleNamespace(allow_tf32=False))


class inference_mode:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __call__(self, fn):
        return fn


class Tensor:
    def __init__(self, a):
        self.a = np.asarray(a)

    @property
    def shape(self):
        return self.a.shape

    def to(self, *a, **k):
        return self

    def cpu(self):
        return self

    def float(self):
        return Tensor(self.a.astype(np.float32))

    def numpy(self):
        return self.a

    def unsqueeze(self, d):
        return Tensor(np.expand_dims(self.a, d))

    def squeeze(self, d=None):
        return Tensor(np.squeeze(self.a, d) if d is not None else np.squeeze(self.a))

    def detach(self):
        return self

    def repeat(self, *reps):
        return Tensor(np.tile(self.a, reps))


class Generator:
    def __init__(self, device=None):
        self.device = device

    def manual_seed(self, s):
        log("torch_seed", seed=int(s))
        return self


def load(path, map_location=None, weights_only=False):
    log("torch_load", path=str(path), weights_only=weights_only)
    name = str(path).rsplit("/", 1)[-1]
    if name == "s3gen.pt":                       # Chatterbox's S3Gen weights
        return {"fake": "s3gen"}
    if name == "conds.pt":                       # Chatterbox's built-in voice
        return {"gen": {"builtin": 1}, "t3": {}}
    return {"path": str(path)}


def manual_seed(s):
    log("torch_seed", seed=int(s))
