"""Stand-in for transformers' AutoTokenizer and set_seed, as Indic Parler-TTS uses them."""
from pathlib import Path

import numpy as np

import torch
from _log import log


class _Enc(dict):
    def __getattr__(self, k):
        return self[k]

    def to(self, device):
        return self


class _Tok:
    def __init__(self, path):
        self.path = path

    def __call__(self, text, return_tensors=None):
        log("tokenize", tokenizer=Path(self.path).name, text=text)
        ids = torch.Tensor(np.arange(len(text))[None])
        return _Enc(input_ids=ids, attention_mask=ids)


class AutoTokenizer:
    @staticmethod
    def from_pretrained(path, **k):
        assert Path(path).is_dir(), path
        return _Tok(path)


def set_seed(s):
    log("set_seed", seed=int(s))


class _IndicF5:
    """Stand-in for IndicF5's custom model (trust_remote_code): model(text, ref_audio_path=, ref_text=) → int16.
    Like the real model.py it fetches its files with hf_hub_download while loading: its own weights and vocabulary
    by config.name_or_path (the local folder) and the Vocos vocoder by repo id."""
    def __init__(self, path):
        from huggingface_hub import hf_hub_download   # bound at load time, as model.py does at import
        self.path = path
        got = [hf_hub_download(str(path), filename="model.safetensors"),
               hf_hub_download(str(path), filename="checkpoints/vocab.txt"),
               hf_hub_download(repo_id="charactr/vocos-mel-24khz", cache_dir=None, filename="config.yaml"),
               hf_hub_download(repo_id="charactr/vocos-mel-24khz", cache_dir=None, filename="pytorch_model.bin")]
        assert all(Path(g).is_file() for g in got)
        log("indicf5_files", files=[Path(g).name for g in got])

    def to(self, device):
        log("indicf5_to", device=str(device))
        return self

    def __call__(self, text, ref_audio_path=None, ref_text=None):
        import numpy as np
        from pathlib import Path
        assert Path(ref_audio_path).is_file() and ref_text, "IndicF5 needs the reference audio and its transcript"
        log("indicf5_generate", text=text, reference=Path(ref_audio_path).name, ref_text=ref_text)
        n = int(24000 * (0.3 + 0.05 * len(text)))
        return (8000 * np.sin(2 * np.pi * 200 * np.arange(n) / 24000)).astype(np.int16)


class AutoModel:
    @staticmethod
    def from_pretrained(path, trust_remote_code=False, **k):
        from pathlib import Path
        assert trust_remote_code, "IndicF5 loads its own model code"
        assert (Path(path) / "model.safetensors").exists() and (Path(path) / "model.py").exists()
        log("indicf5_load", path=Path(path).name)
        return _IndicF5(path)
