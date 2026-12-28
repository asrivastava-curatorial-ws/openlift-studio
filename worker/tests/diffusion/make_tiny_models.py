"""Tiny random-weight copies of the image and video models, saved in the folder layout of the real downloads, so
OpenLift's adapters run through the real diffusers and transformers on a CPU. Pictures come out as noise; what is
tested is every argument, component, size rule and file.

    python make_tiny_models.py <out folder> <ggml-vocab-qwen2.gguf from llama.cpp>

Needs the packages of the diffusion engine and gguf.
"""
import json
import sys
from pathlib import Path

import torch
from diffusers import (AutoencoderKL, AutoencoderKLFlux2, AutoencoderKLHunyuanVideo15, AutoencoderKLQwenImage,
                       AutoencoderKLWan, ClassifierFreeGuidance, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline,
                       Flux2Transformer2DModel, HunyuanVideo15ImageToVideoPipeline, HunyuanVideo15Pipeline,
                       HunyuanVideo15Transformer3DModel, QwenImageEditPlusPipeline, QwenImagePipeline,
                       QwenImageTransformer2DModel, UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel,
                       ZImagePipeline, ZImageTransformer2DModel)
from transformers import (ByT5Tokenizer, PreTrainedTokenizerFast, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration,
                          Qwen2_5_VLTextConfig, Qwen2_5_VLTextModel, Qwen2Tokenizer, Qwen2VLImageProcessor, Qwen3Config,
                          Qwen3ForCausalLM, Qwen3Model, SiglipImageProcessor, SiglipVisionConfig, SiglipVisionModel,
                          T5Config, T5EncoderModel, UMT5Config, UMT5EncoderModel)

CHAT = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{% if m.content is string %}{{ m.content }}{% else %}"
        "{% for c in m.content %}{% if c.type == 'text' %}{{ c.text }}{% else %}<|vision_start|><|image_pad|><|vision_end|>"
        "{% endif %}{% endfor %}{% endif %}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n"
        "{% if enable_thinking is defined and not enable_thinking %}<think>\n\n</think>\n\n{% endif %}{% endif %}")


def qwen_tokenizer(folder: Path, vocab_gguf: str) -> Qwen2Tokenizer:
    import gguf
    r = gguf.GGUFReader(vocab_gguf)
    tokens = r.fields["tokenizer.ggml.tokens"].contents()
    types = r.fields["tokenizer.ggml.token_type"].contents()
    merges = r.fields["tokenizer.ggml.merges"].contents()
    special = {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
               "<|image_pad|>", "<|video_pad|>"}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(tokens) if types[i] == 1}, ensure_ascii=False))
    (folder / "merges.txt").write_text("#version: 0.2\n" + "\n".join(merges) + "\n")
    tk = Qwen2Tokenizer(vocab=str(folder / "vocab.json"), merges=str(folder / "merges.txt"))
    tk.add_special_tokens({"additional_special_tokens": sorted(special - {"<|endoftext|>"})})
    tk.eos_token, tk.pad_token = "<|im_end|>", "<|endoftext|>"
    tk.chat_template = CHAT
    return tk


def word_tokenizer() -> PreTrainedTokenizerFast:
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2, **{chr(i): i - 29 for i in range(32, 127)}}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    t.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    return PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", eos_token="</s>", unk_token="<unk>")


def main(out: Path, vocab: str) -> None:
    torch.manual_seed(0)
    tk = qwen_tokenizer(out / "_tok", vocab)
    n_vocab = 151936
    qwen3 = dict(intermediate_size=16, hidden_size=16, num_attention_heads=2, num_key_value_heads=2, vocab_size=n_vocab,
                 max_position_embeddings=2048, head_dim=8)

    # FLUX.2 klein: text features from layers 9, 18 and 27, as the real one
    Flux2KleinPipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True), tokenizer=tk,
        text_encoder=Qwen3ForCausalLM(Qwen3Config(num_hidden_layers=28, **qwen3)),
        transformer=Flux2Transformer2DModel(patch_size=1, in_channels=16, num_layers=1, num_single_layers=1,
                                            attention_head_dim=16, num_attention_heads=2, joint_attention_dim=48,
                                            timestep_guidance_channels=256, axes_dims_rope=[4, 4, 4, 4], guidance_embeds=False),
        vae=AutoencoderKLFlux2(in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",) * 4,
                               up_block_types=("UpDecoderBlock2D",) * 4, block_out_channels=(4, 4, 4, 4), layers_per_block=1,
                               latent_channels=4, norm_num_groups=1, use_quant_conv=False, use_post_quant_conv=False),
        is_distilled=True).save_pretrained(out / "flux2-klein-4b")

    t = ZImageTransformer2DModel(all_patch_size=(2,), all_f_patch_size=(1,), in_channels=16, dim=32, n_layers=2,
                                 n_refiner_layers=1, n_heads=2, n_kv_heads=2, norm_eps=1e-5, qk_norm=True, cap_feat_dim=16,
                                 rope_theta=256.0, t_scale=1000.0, axes_dims=[8, 4, 4], axes_lens=[1024, 512, 512])
    with torch.no_grad():
        t.x_pad_token.fill_(1.0)
        t.cap_pad_token.fill_(1.0)
    ZImagePipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=False, shift=3.0), tokenizer=tk, transformer=t,
        text_encoder=Qwen3Model(Qwen3Config(num_hidden_layers=2, **qwen3)),
        vae=AutoencoderKL(in_channels=3, out_channels=3, down_block_types=["DownEncoderBlock2D"] * 4,
                          up_block_types=["UpDecoderBlock2D"] * 4, block_out_channels=[8, 8, 8, 8], layers_per_block=1,
                          latent_channels=16, norm_num_groups=8, sample_size=32, scaling_factor=0.3611, shift_factor=0.1159)
        ).save_pretrained(out / "z-image-turbo")

    # Qwen-Image: base parts from one download, the transformer as GGUF, a small extra for the Edit version
    def qwen_transformer():
        torch.manual_seed(0)
        return QwenImageTransformer2DModel(patch_size=2, in_channels=64, out_channels=16, num_layers=1, attention_head_dim=16,
                                           num_attention_heads=4, joint_attention_dim=16, guidance_embeds=False,
                                           axes_dims_rope=(8, 4, 4))
    vl = Qwen2_5_VLForConditionalGeneration(Qwen2_5_VLConfig(
        text_config={"hidden_size": 16, "intermediate_size": 16, "num_hidden_layers": 2, "num_attention_heads": 2,
                     "num_key_value_heads": 2, "rope_scaling": {"mrope_section": [1, 1, 2], "rope_type": "default", "type": "default"},
                     "rope_theta": 1000000.0, "vocab_size": 152064},
        vision_config={"depth": 2, "hidden_size": 16, "intermediate_size": 16, "num_heads": 2, "out_hidden_size": 16},
        image_token_id=tk.convert_tokens_to_ids("<|image_pad|>"), video_token_id=tk.convert_tokens_to_ids("<|video_pad|>"),
        vision_start_token_id=tk.convert_tokens_to_ids("<|vision_start|>"),
        vision_end_token_id=tk.convert_tokens_to_ids("<|vision_end|>"), vocab_size=152064))
    vae = AutoencoderKLQwenImage(base_dim=8, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1,
                                 temperal_downsample=[False, True, True], latents_mean=[0.0] * 16, latents_std=[1.0] * 16)
    sched = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
    QwenImagePipeline(scheduler=sched, vae=vae, text_encoder=vl, tokenizer=tk, transformer=qwen_transformer()
                      ).save_pretrained(out / "qwen-image-base")
    from transformers import Qwen2VLProcessor
    from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor
    proc = Qwen2VLProcessor(image_processor=Qwen2VLImageProcessor(), tokenizer=tk, video_processor=Qwen2VLVideoProcessor(),
                            chat_template=CHAT)
    QwenImageEditPlusPipeline(scheduler=sched, vae=vae, text_encoder=vl, tokenizer=tk, processor=proc,
                              transformer=qwen_transformer()).save_pretrained(out / "_edit")
    import shutil
    for part in ("transformer/config.json", "scheduler/scheduler_config.json", "model_index.json"):
        dst = out / "qwen-image-edit-base" / part
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(out / "_edit" / part, dst)
    shutil.copytree(out / "_edit" / "processor", out / "qwen-image-edit-base" / "processor", dirs_exist_ok=True)
    shutil.rmtree(out / "_edit")
    import gguf
    import numpy as np
    for name, stem in (("qwen-image-2512-gguf", "qwen-image-2512-Q4_K_M"), ("qwen-image-edit-2511-gguf", "qwen-image-edit-2511-Q4_K_M")):
        (out / name).mkdir(exist_ok=True)
        w = gguf.GGUFWriter(str(out / name / f"{stem}.gguf"), "qwen_image")
        for k, v in qwen_transformer().state_dict().items():
            a = v.float().numpy()
            if a.ndim == 2 and a.shape[-1] % 32 == 0 and "img_in" not in k and "norm" not in k:
                q = gguf.quants.quantize(a, gguf.GGMLQuantizationType.Q8_0)
                w.add_tensor(k, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
            else:
                w.add_tensor(k, a.astype(np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
    shutil.rmtree(out / "qwen-image-base" / "transformer" / "x", ignore_errors=True)
    for f in (out / "qwen-image-base" / "transformer").glob("*.safetensors"):
        f.unlink()
    from safetensors.torch import save_file
    lora = {}
    for part in ("to_q", "to_k", "to_v"):
        lora[f"transformer_blocks.0.attn.{part}.lora_down.weight"] = torch.randn(4, 64) * 0.01
        lora[f"transformer_blocks.0.attn.{part}.lora_up.weight"] = torch.randn(64, 4) * 0.01
        lora[f"transformer_blocks.0.attn.{part}.alpha"] = torch.tensor(4.0)
    for name, f in (("qwen-image-lightning", "Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors"),
                    ("qwen-image-edit-lightning", "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"),
                    ("qwen-360", "qwen-360-diffusion-2512-int8-bf16-v2.safetensors")):
        (out / name).mkdir(exist_ok=True)
        save_file({k: v.to(torch.bfloat16) if v.ndim else v for k, v in lora.items()}, str(out / name / f))

    # Wan 2.2 TI2V 5B: one transformer that takes text and an optional first frame
    WanPipeline(
        tokenizer=word_tokenizer(), vae=AutoencoderKLWan(
            base_dim=3, z_dim=48, in_channels=12, out_channels=12, is_residual=True, patch_size=2, latents_mean=[0.0] * 48,
            latents_std=[1.0] * 48, dim_mult=[1, 1, 1, 1], num_res_blocks=1, scale_factor_spatial=16, scale_factor_temporal=4,
            temperal_downsample=[False, True, True]),
        text_encoder=UMT5EncoderModel(UMT5Config(vocab_size=128, d_model=16, d_kv=8, d_ff=16, num_layers=1, num_heads=2)),
        transformer=WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=48,
                                          out_channels=48, text_dim=16, freq_dim=256, ffn_dim=32, num_layers=1,
                                          cross_attn_norm=True, qk_norm="rms_norm_across_heads", rope_max_seq_len=32),
        scheduler=UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=5.0),
        transformer_2=None, boundary_ratio=None, expand_timesteps=True).save_pretrained(out / "wan22-ti2v-5b")

    # HunyuanVideo 1.5, 480p: text → video and image → video
    def hy(task, in_channels):
        torch.manual_seed(0)
        return dict(
            transformer=HunyuanVideo15Transformer3DModel(
                in_channels=in_channels, out_channels=4, num_attention_heads=2, attention_head_dim=8, num_layers=1,
                num_refiner_layers=1, mlp_ratio=2.0, patch_size=1, patch_size_t=1, text_embed_dim=16, text_embed_2_dim=32,
                image_embed_dim=16, rope_axes_dim=(2, 2, 4), target_size=64, task_type=task),
            vae=AutoencoderKLHunyuanVideo15(in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(16, 16, 16, 16, 16),
                                            layers_per_block=1, spatial_compression_ratio=16, temporal_compression_ratio=4,
                                            downsample_match_channel=False, upsample_match_channel=False),
            scheduler=FlowMatchEulerDiscreteScheduler(shift=5.0),
            text_encoder=Qwen2_5_VLTextModel(Qwen2_5_VLTextConfig(
                hidden_size=16, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                rope_scaling={"mrope_section": [1, 1, 2], "rope_type": "default", "type": "default"}, rope_theta=1000000.0,
                vocab_size=152064)),
            tokenizer=tk, text_encoder_2=T5EncoderModel(T5Config(vocab_size=1510, d_model=32, d_kv=8, d_ff=16, num_layers=1, num_heads=2)),
            tokenizer_2=ByT5Tokenizer(), guider=ClassifierFreeGuidance(guidance_scale=1.0))
    HunyuanVideo15Pipeline(**hy("t2v", 9)).save_pretrained(out / "hunyuan15-t2v")
    HunyuanVideo15ImageToVideoPipeline(
        **hy("i2v", 9), feature_extractor=SiglipImageProcessor(size={"height": 32, "width": 32}),
        image_encoder=SiglipVisionModel(SiglipVisionConfig(hidden_size=16, intermediate_size=16, num_hidden_layers=1,
                                                           num_attention_heads=2, image_size=32, patch_size=8))
        ).save_pretrained(out / "hunyuan15-i2v")
    print("written:", ", ".join(sorted(p.name for p in out.iterdir() if not p.name.startswith("_"))))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
