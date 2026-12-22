"""Stand-in for acestep.llm_inference.LLMHandler (the 5 Hz planner LM)."""
import os

from acestep import _log


class LLMHandler:
    def __init__(self):
        self.llm_initialized = False

    def get_available_5hz_lm_models(self):
        d = os.environ.get("ACESTEP_CHECKPOINTS_DIR", "")
        return sorted(x for x in os.listdir(d) if x.startswith("acestep-5Hz-lm-") and os.path.isdir(os.path.join(d, x)))

    def initialize(self, checkpoint_dir, lm_model_path, backend="vllm", device="auto", offload_to_cpu=False, dtype=None):
        _log("llm_initialize", checkpoint_dir=checkpoint_dir, lm_model_path=lm_model_path, backend=backend,
             device=device, offload_to_cpu=offload_to_cpu)
        fail = os.environ.get("FAKE_ACESTEP_FAIL")
        if fail == "lm" or (fail == "vllm" and backend == "vllm"):
            return f"❌ {backend} failed (fake)", False
        self.llm_initialized = True
        return "ok", True
