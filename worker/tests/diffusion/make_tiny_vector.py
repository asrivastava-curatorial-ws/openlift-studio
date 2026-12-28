"""A tiny OmniSVG 8B in the layout of the real download. Its weights are set so that it always draws the same one shape
(each token leads to the next one), which checks loading, sampling and decoding from end to end.

    python make_tiny_vector.py <out folder> <ggml-vocab-qwen2.gguf> <OmniSVG source>
"""
import sys
from pathlib import Path

import torch
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration, Qwen2VLImageProcessor

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[3] / "adapters")]
from make_tiny_models import qwen_tokenizer  # noqa: E402
from omnisvg_draw import token_tables  # noqa: E402

out = Path(sys.argv[1])
t = token_tables(Path(sys.argv[3]), "8B")
off = t.PIXEL_OFFSET + t.BASE_OFFSET


def cmd(c):
    return c + off


def at(x, y):
    return t.COORD_TOKEN_START + y * 200 + x


def colour(r, g, b):                         # 4 bits each
    return t.COLOR_TOKEN_START_RAW + 2 + (r << 8 | g << 4 | b) + t.BASE_OFFSET + 1


SHAPE = [cmd(t.CMD_MOVE), at(0, 0), at(20, 30), cmd(t.CMD_LINE), at(180, 40), cmd(t.CMD_CURVE), at(190, 80), at(170, 150), at(100, 180),
         cmd(t.CMD_CLOSE), at(20, 31), colour(2, 6, 12), t.EOS_TOKEN_ID]

if __name__ == "__main__":
    torch.manual_seed(0)
    tk = qwen_tokenizer(out / "_tok", sys.argv[2])
    V, H = 197000, 64
    ids = {k: tk.convert_tokens_to_ids(w) for k, w in (("image_token_id", "<|image_pad|>"), ("video_token_id", "<|video_pad|>"),
                                                       ("vision_start_token_id", "<|vision_start|>"), ("vision_end_token_id", "<|vision_end|>"))}
    cfg = Qwen2_5_VLConfig(
        text_config={"hidden_size": H, "intermediate_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2,
                     "rope_scaling": {"mrope_section": [4, 6, 6], "rope_type": "default", "type": "default"}, "rope_theta": 1000000.0, "vocab_size": V},
        vision_config={"depth": 2, "hidden_size": 16, "intermediate_size": 16, "num_heads": 2, "out_hidden_size": H}, vocab_size=V,
        tie_word_embeddings=False, **ids)
    net = Qwen2_5_VLForConditionalGeneration(cfg)
    with torch.no_grad():
        lm = net.model.language_model
        for layer in lm.layers:
            layer.self_attn.o_proj.weight.zero_()
            layer.mlp.down_proj.weight.zero_()
        lm.norm.weight.fill_(1.0)
        e = torch.nn.functional.normalize(torch.randn(V, H), dim=-1)
        lm.embed_tokens.weight.copy_(e)
        net.lm_head.weight.zero_()
        chain = [tk("\n", add_special_tokens=False)["input_ids"][-1], *SHAPE]
        for a, b in zip(chain, chain[1:]):
            net.lm_head.weight[b] = 20 * e[a]
    base = out / "omnisvg-base"
    cfg.vocab_size = cfg.text_config.vocab_size = 152064        # the settings of the plain Qwen model
    cfg.save_pretrained(base)
    tk.save_pretrained(base)
    Qwen2VLImageProcessor(min_pixels=56 * 56, max_pixels=448 * 448, patch_size=14, merge_size=2).save_pretrained(base)
    state = {}
    for k, v in net.state_dict().items():                       # the names of transformers 4.51, which OmniSVG was saved with
        k = k.replace("model.visual.", "visual.", 1) if k.startswith("model.visual.") else k.replace("model.language_model.", "model.", 1)
        state["transformer." + k] = v.to(torch.bfloat16)
    (out / "omnisvg-8b").mkdir(exist_ok=True)
    torch.save(state, out / "omnisvg-8b" / "pytorch_model.bin")
    print("written: omnisvg-base, omnisvg-8b")
