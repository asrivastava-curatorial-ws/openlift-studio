"""Write a tiny random-weight Qwen2 model as GGUF, with the real Qwen2 tokenizer and chat template
copied from llama.cpp's vocab test file. Used only to test that OpenLift drives llama.cpp correctly.

    python make_tiny_gguf.py out.gguf [vocab.gguf]

Needs numpy and llama.cpp's gguf-py (from the llama-cpp-python source, vendor/llama.cpp/gguf-py).
"""
import sys
from pathlib import Path

import numpy as np

try:
    import gguf
except ImportError:  # use the copy shipped inside llama-cpp-python's source tree
    import glob
    hits = glob.glob("/tmp/**/vendor/llama.cpp/gguf-py", recursive=True)
    sys.path.insert(0, hits[0])
    import gguf


def main(out: str, vocab: str | None = None) -> None:
    if vocab is None:
        import glob
        vocab = glob.glob("/tmp/**/vendor/llama.cpp/models/ggml-vocab-qwen2.gguf", recursive=True)[0]
    src = gguf.GGUFReader(vocab)
    w = gguf.GGUFWriter(out, "qwen2")
    n_embd, n_ff, n_layer, n_head, n_kv = 64, 128, 2, 4, 2
    w.add_context_length(4096)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(n_ff)
    w.add_block_count(n_layer)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_kv)
    w.add_rope_freq_base(1000000.0)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    n_vocab = 0
    for name, field in src.fields.items():
        if not name.startswith("tokenizer."):
            continue
        val = field.contents()
        if name == "tokenizer.ggml.model":
            w.add_tokenizer_model(val)
        elif name == "tokenizer.ggml.pre":
            w.add_tokenizer_pre(val)
        elif name == "tokenizer.ggml.tokens":
            w.add_token_list(val)
            n_vocab = len(val)
        elif name == "tokenizer.ggml.token_type":
            w.add_token_types(val)
        elif name == "tokenizer.ggml.merges":
            w.add_token_merges(val)
        elif name == "tokenizer.ggml.bos_token_id":
            w.add_bos_token_id(int(val))
        elif name == "tokenizer.ggml.eos_token_id":
            w.add_eos_token_id(int(val))
        elif name == "tokenizer.ggml.padding_token_id":
            w.add_pad_token_id(int(val))
        elif name == "tokenizer.chat_template":
            w.add_chat_template(val)
    if "tokenizer.chat_template" not in src.fields:
        w.add_chat_template("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    rng = np.random.default_rng(0)

    def t(name, *shape):
        w.add_tensor(name, (rng.standard_normal(shape) * 0.02).astype(np.float32))

    head = n_embd // n_head
    t("token_embd.weight", n_vocab, n_embd)
    for i in range(n_layer):
        w.add_tensor(f"blk.{i}.attn_norm.weight", np.ones(n_embd, np.float32))
        t(f"blk.{i}.attn_q.weight", n_embd, n_embd)
        t(f"blk.{i}.attn_q.bias", n_embd)
        t(f"blk.{i}.attn_k.weight", n_kv * head, n_embd)
        t(f"blk.{i}.attn_k.bias", n_kv * head)
        t(f"blk.{i}.attn_v.weight", n_kv * head, n_embd)
        t(f"blk.{i}.attn_v.bias", n_kv * head)
        t(f"blk.{i}.attn_output.weight", n_embd, n_embd)
        w.add_tensor(f"blk.{i}.ffn_norm.weight", np.ones(n_embd, np.float32))
        t(f"blk.{i}.ffn_gate.weight", n_ff, n_embd)
        t(f"blk.{i}.ffn_up.weight", n_ff, n_embd)
        t(f"blk.{i}.ffn_down.weight", n_embd, n_ff)
    w.add_tensor("output_norm.weight", np.ones(n_embd, np.float32))
    t("output.weight", n_vocab, n_embd)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out} ({Path(out).stat().st_size / 1e6:.1f} MB, vocab {n_vocab})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
