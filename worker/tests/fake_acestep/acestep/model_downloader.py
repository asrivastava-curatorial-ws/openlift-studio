"""Stand-in for acestep.model_downloader: the presence checks (never downloads)."""
from pathlib import Path

MAIN_MODEL_COMPONENTS = ["acestep-v15-turbo", "vae", "Qwen3-Embedding-0.6B", "acestep-5Hz-lm-1.7B"]


def _has_weights(p: Path) -> bool:
    return p.is_dir() and any(f.suffix in (".safetensors", ".bin", ".pt") for f in p.rglob("*"))


def check_main_model_exists(checkpoints_dir=None):
    return all(_has_weights(Path(checkpoints_dir) / c) for c in MAIN_MODEL_COMPONENTS)


def check_model_exists(model_name, checkpoints_dir=None):
    return bool(model_name) and _has_weights(Path(checkpoints_dir) / model_name)
