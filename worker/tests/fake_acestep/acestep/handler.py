"""Stand-in for acestep.handler.AceStepHandler (the DiT song model)."""
import os

from acestep import _log


class AceStepHandler:
    def __init__(self):
        self.model = None

    def is_flash_attention_available(self, device=None):
        return True

    def initialize_service(self, project_root, config_path, device="auto", use_flash_attention=False, compile_model=False,
                           offload_to_cpu=False, offload_dit_to_cpu=False, quantization=None, prefer_source=None,
                           use_mlx_dit=True, vae_checkpoint=None):
        ckpt = os.environ.get("ACESTEP_CHECKPOINTS_DIR")
        _log("initialize_service", project_root=project_root, config_path=config_path, device=device,
             use_flash_attention=use_flash_attention, compile_model=compile_model, offload_to_cpu=offload_to_cpu,
             offload_dit_to_cpu=offload_dit_to_cpu, quantization=quantization, checkpoints_dir=ckpt,
             hf_offline=os.environ.get("HF_HUB_OFFLINE"))
        if os.environ.get("FAKE_ACESTEP_FAIL") == "dit":
            return "Error initializing model: CUDA out of memory (fake)\n\nTraceback: ...", False
        # ACE-Step rewrites its model code files in the checkpoint folder: they must be real files there
        code = os.path.join(ckpt, config_path, "modeling_acestep.py")
        with open(code, "w", encoding="utf-8") as f:
            f.write("# synced by ACE-Step\n")
        self.model = object()
        self.quantization = quantization
        return "ok", True

    # LoRA / LoKr adapters (acestep/core/generation/handler/lora: lifecycle.load_lora, controls.set_lora_scale,
    # controls.set_use_lora) — same signatures and message conventions
    def load_lora(self, lora_path: str) -> str:
        _log("load_lora", path=lora_path, quantization=self.quantization)
        if self.quantization is not None:
            return "❌ LoRA is not supported with quantization"
        return f"✅ LoRA loaded from {lora_path}"

    def set_lora_scale(self, adapter_name_or_scale, scale=None) -> str:
        _log("set_lora_scale", value=adapter_name_or_scale if scale is None else scale)
        return "✅ scale set"

    def set_use_lora(self, use_lora: bool) -> str:
        _log("set_use_lora", use=use_lora)
        return "✅ LoRA enabled" if use_lora else "✅ LoRA disabled"

    def get_lyric_timestamp(self, pred_latent, encoder_hidden_states, encoder_attention_mask, context_latents,
                            lyric_token_ids, total_duration_seconds, vocal_language="en", inference_steps=8, seed=42,
                            custom_layers_config=None):
        _log("get_lyric_timestamp", rows=int(pred_latent.shape[0]), total=total_duration_seconds,
             vocal_language=vocal_language, inference_steps=inference_steps)
        return {"success": True, "lrc_text": "[00:00.50]Twinkle above the hills\n[00:01.60]Sleep now, little one\n",
                "error": None}

    # lyric_score.LyricScoreMixin.get_lyric_score: same signature and result
    def get_lyric_score(self, pred_latent, encoder_hidden_states, encoder_attention_mask, context_latents, lyric_token_ids,
                        vocal_language="en", inference_steps=8, seed=42, custom_layers_config=None):
        assert pred_latent.shape[0] == 1 and lyric_token_ids.shape[0] == 1
        self._scored = getattr(self, "_scored", 0) + 1
        scores = [float(x) for x in os.environ.get("FAKE_ACESTEP_SCORES", "0.5").split(",")]
        _log("get_lyric_score", n=self._scored, inference_steps=inference_steps, vocal_language=vocal_language)
        return {"lm_score": 0.1, "dit_score": scores[(self._scored - 1) % len(scores)], "success": True, "error": None}
