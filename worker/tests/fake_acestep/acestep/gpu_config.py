"""Stand-in for acestep.gpu_config: ACE-Step's tier table for the sizes the tests use."""
import os
from dataclasses import dataclass, field
from typing import Dict, List

from acestep import _log

VALID_LM_BACKENDS = {"vllm", "pt", "mlx"}


@dataclass
class GPUConfig:
    tier: str
    gpu_memory_gb: float
    max_duration_with_lm: int
    max_duration_without_lm: int
    max_batch_size_with_lm: int
    max_batch_size_without_lm: int
    init_lm_default: bool
    available_lm_models: List[str]
    recommended_lm_model: str
    lm_backend_restriction: str
    recommended_backend: str
    offload_to_cpu_default: bool
    offload_dit_to_cpu_default: bool
    quantization_default: bool
    compile_model_default: bool
    lm_memory_gb: Dict[str, float] = field(default_factory=dict)
    save_memory_mode: bool = False


def get_gpu_config(gpu_memory_gb=None):
    v = float(os.environ.get("FAKE_ACESTEP_VRAM", "15.99")) if gpu_memory_gb is None else gpu_memory_gb
    if v <= 0:
        return GPUConfig("cpu", 0, 240, 360, 1, 1, False, [], "", "pt_only", "pt", True, True, True, True)
    if v <= 6:   # tiers 1–2: no LM
        return GPUConfig("tier2", v, 480, 600, 1, 1, False, [], "", "all", "pt", True, True, True, True)
    if v < 12:   # tier 4
        return GPUConfig("tier4", v, 480, 600, 2, 4, True, ["acestep-5Hz-lm-0.6B"], "acestep-5Hz-lm-0.6B", "all", "vllm",
                         True, True, True, True)
    if v < 16:   # tier 5
        return GPUConfig("tier5", v, 480, 600, 4, 4, True, ["acestep-5Hz-lm-0.6B", "acestep-5Hz-lm-1.7B"],
                         "acestep-5Hz-lm-1.7B", "all", "vllm", True, False, True, True)
    return GPUConfig("tier6b", v, 480, 480, 8, 8, True, ["acestep-5Hz-lm-0.6B", "acestep-5Hz-lm-1.7B", "acestep-5Hz-lm-4B"],
                     "acestep-5Hz-lm-1.7B", "all", "vllm", False, False, False, True)


_GLOBAL = None


def set_global_gpu_config(config):
    global _GLOBAL
    _GLOBAL = config


def get_global_gpu_config():
    return _GLOBAL or get_gpu_config()


def get_lm_model_size(model_path):
    for s in ("0.6B", "1.7B", "4B"):
        if s in model_path:
            return s
    return "unknown"


def is_lm_model_size_allowed(disk_model_name, tier_available_models):
    return any(get_lm_model_size(disk_model_name) == get_lm_model_size(t) for t in tier_available_models or [])


def find_best_lm_model_on_disk(recommended_model, disk_models):
    if not recommended_model or not disk_models:
        return disk_models[0] if disk_models else None
    if recommended_model in disk_models:
        return recommended_model
    same = [m for m in disk_models if get_lm_model_size(m) == get_lm_model_size(recommended_model)]
    return max(same, key=len) if same else disk_models[0]


def resolve_lm_backend(requested_backend, gpu_config=None):
    b = (requested_backend or "").strip().lower()
    return b if b in VALID_LM_BACKENDS else "pt"
