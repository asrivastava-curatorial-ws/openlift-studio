"""A local language model (llama.cpp) for the adapters that write text, code or JSON.

Environment: llm (llama-cpp-python). Standard library otherwise.

    llm = LocalLLM(spec, skill="write")             # the model the user chose, or the best one downloaded
    text = llm.chat([...], max_tokens=800)
    data = llm.chat_json([...], schema)             # llama.cpp's grammar makes the reply match the schema
    llm.look(["a.png"], "What is wrong here?")      # models with vision (Gemma 4, Qwen3.6)
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import struct
import subprocess
import time
from pathlib import Path

import _ol

# Thinking models put their reasoning in the reply; it is removed before the reply is used.
THINK_OPEN = ("<think>", "<|channel>thought", "<|channel|>analysis<|message|>")
THINK_CLOSE = ("</think>", "<channel|>", "<|end|>")
THINK_BLOCK = re.compile(r"<think>.*?</think>|<\|channel>thought.*?<channel\|>|"
                         r"<\|channel\|>analysis<\|message\|>.*?<\|end\|>", re.S)
LEFTOVERS = re.compile(r"<\|start\|>assistant|<\|channel\|>final<\|message\|>|<\|return\|>|</?think>|<channel\|>")


# ----------------------------------------------------------------------------- model files
def find_gguf(model_dir: str | Path) -> Path:
    """The model's own .gguf in a download (not the vision projector or a draft model)."""
    files = [f for f in sorted(Path(model_dir).rglob("*.gguf"))
             if not re.match(r"(?i)(mmproj|mtp-)", f.name)]
    if not files:
        _ol.fail(f"No .gguf file in {model_dir}. Download the model again in Engines.")
    whole = [f for f in files if not re.search(r"-\d{5}-of-\d{5}\.gguf$", f.name)]
    return whole[0] if whole else next((f for f in files if "-00001-of-" in f.name), files[0])


def find_mmproj(model_dir: str | Path) -> Path | None:
    files = sorted(Path(model_dir).rglob("mmproj*.gguf"))
    return files[0] if files else None


def gguf_info(path: Path) -> dict:
    """architecture and number of layers, from the first keys of a GGUF file (without loading it)."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    out: dict = {"arch": "", "layers": 0}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return out
            f.read(4 + 8)
            n_kv = struct.unpack("<Q", f.read(8))[0]

            def string() -> str:
                return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")

            for _ in range(min(n_kv, 400)):
                key = string()
                t = struct.unpack("<I", f.read(4))[0]
                if t == 8:
                    val = string()
                elif t == 9:
                    et, n = struct.unpack("<IQ", f.read(12))
                    if et == 8:
                        if key.startswith("tokenizer."):   # long lists: everything needed came before them
                            break
                        for _i in range(n):
                            string()
                    else:
                        f.seek(sizes.get(et, 4) * n, 1)
                    continue
                else:
                    val = struct.unpack(fmt[t], f.read(sizes[t]))[0]
                if key == "general.architecture":
                    out["arch"] = val
                elif key.endswith(".block_count"):
                    out["layers"] = int(val)
                if out["arch"] and out["layers"]:
                    break
    except (OSError, struct.error, KeyError):
        pass
    return out


def free_vram_gb() -> float | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    idx = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
    try:
        out = subprocess.run([exe, "-i", idx, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return float(out.strip().splitlines()[0]) / 1024
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def gpu_layers(model_file: Path, layers: int, gpu_ok: bool, room_gb: float = 1.5) -> int:
    """All layers on the GPU when the model fits in free memory (plus room for the context), a share
    of them when it partly fits, none on CPU-only builds or PCs."""
    if not gpu_ok:
        return 0
    free = free_vram_gb()
    size = model_file.stat().st_size / 1024**3
    if free is None or free >= size + room_gb:
        return -1
    share = max(0.0, (free - room_gb) / size)
    return int((layers or 48) * share)


# ----------------------------------------------------------------------------- replies
def strip_thinking(text: str) -> str:
    text = THINK_BLOCK.sub("", text or "")
    for tag in THINK_OPEN:                 # cut off in the middle of its reasoning: no answer in it
        if tag in text:
            text = text[: text.index(tag)]
    for tag in THINK_CLOSE:                # some templates open the block in the prompt
        if tag in text:
            text = text[text.rindex(tag) + len(tag):]
    return LEFTOVERS.sub("", text).strip()


def parse_json(text: str) -> dict | None:
    text = strip_thinking(text)
    for cand in (text, text[text.find("{"): text.rfind("}") + 1] if "{" in text else ""):
        try:
            data = json.loads(cand)
            if isinstance(data, dict):
                return data
        except ValueError:
            continue
    return None


def for_grammar(schema):
    """The schema without string lengths: llama.cpp turns maxLength into hundreds of nested optional
    characters, and compiling that crashes the process (seen with 0.3.38). ``clip`` applies them afterwards."""
    if isinstance(schema, dict):
        return {k: for_grammar(v) for k, v in schema.items()
                if not (k in ("maxLength", "minLength") and isinstance(v, int))}
    return [for_grammar(v) for v in schema] if isinstance(schema, list) else schema


def clip(value, schema: dict):
    """Cut strings to the schema's maxLength, at a word where possible."""
    if isinstance(value, str) and schema.get("maxLength") and len(value) > schema["maxLength"]:
        cut = value[: schema["maxLength"]]
        return cut[: cut.rfind(" ")] if " " in cut[len(cut) // 2:] else cut
    if isinstance(value, dict):
        props = schema.get("properties") or {}
        return {k: clip(v, props.get(k) or {}) for k, v in value.items()}
    if isinstance(value, list):
        return [clip(v, schema.get("items") or {}) for v in value]
    return value


def data_url(path: str | Path) -> str:
    p = Path(path)
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()


# ----------------------------------------------------------------------------- the model
class LocalLLM:
    def __init__(self, spec, *, wanted: str = "auto", vision: bool = False, context: int = 8192, seed: int = 42,
                 at: float = 0.02):
        models = {k: v for k, v in (spec.get("models") or {}).items() if v}
        if wanted not in ("", "auto", None) and wanted not in models:
            _ol.fail(f"The model {wanted} is not downloaded. Open Engines → Local language model.")
        if not models:
            _ol.fail("No language model is downloaded. Open Engines → Local language model and download one "
                     "(Gemma 4 12B is a good start).")
        self.id = wanted if wanted in models else next(iter(models))
        folder = models[self.id]
        import llama_cpp
        from llama_cpp import Llama
        self.file = find_gguf(folder)
        info = gguf_info(self.file)
        self.arch = info["arch"]
        mmproj = find_mmproj(folder) if vision else None
        gpu_ok = bool(llama_cpp.llama_supports_gpu_offload())
        n = gpu_layers(self.file, info["layers"], gpu_ok, room_gb=3.0 if mmproj else 2.0)
        self.where = "CPU" if n == 0 else ("GPU" if n < 0 else f"GPU ({n} of {info['layers'] or '?'} layers) + CPU")
        _ol.progress(at, f"Loading {self.file.name} on the {self.where}")
        self.fast = n < 0
        if gpu_ok and n >= 0:
            free = free_vram_gb() or 0.0
            _ol.warn(f"Only {free:.1f} GB of GPU memory are free, so {self.file.name} runs partly on the CPU: many times "
                     "slower. Close other programs that use the GPU (nvidia-smi lists them) and start again.")
        t0 = time.time()
        kw: dict = {}
        if mmproj:
            try:
                from llama_cpp import llama_chat_format as lcf
                cls = lcf.Gemma4ChatHandler if self.arch.startswith("gemma4") else lcf.MTMDChatHandler
                kw["chat_handler"] = cls(clip_model_path=str(mmproj), verbose=False)
            except Exception as e:  # noqa: BLE001 - looking at pictures is a bonus, never a reason to fail
                _ol.log(f"(this model's vision part could not be used: {e})")
        self.llm = Llama(model_path=str(self.file), n_ctx=context, n_gpu_layers=n, seed=seed, verbose=False, **kw)
        self.sees = "chat_handler" in kw
        self.context, self.seed = context, seed
        _ol.log(f"{self.file.name} ready in {time.time() - t0:.1f}s ({self.where}; llama.cpp {llama_cpp.__version__})")

    @property
    def name(self) -> str:
        return self.file.name

    @property
    def thinks(self) -> bool:
        """Can this model reason before it answers?"""
        tpl = str((getattr(self.llm, "metadata", None) or {}).get("tokenizer.chat_template") or "")
        return "enable_thinking" in tpl

    def _stream(self, messages, think: bool, **kw):
        """Through the model's own chat template, telling it whether to think. ``create_chat_completion``
        cannot pass that on, so its handler is called the way it calls it."""
        llm = self.llm
        plain = (getattr(llm, "_chat_handlers", None) or {}).get("chat_template.default")
        pictures = any(isinstance(m.get("content"), list) for m in messages)
        # The vision handler reads the whole conversation again every time; for text the plain one keeps what it has read.
        handler = getattr(llm, "chat_handler", None) if pictures or plain is None else plain
        if handler is None:
            return llm.create_chat_completion(messages=messages, stream=True, **kw)
        return handler(llama=llm, messages=messages, stream=True, enable_thinking=think, repeat_penalty=1.0, **kw)

    def chat(self, messages: list[dict], *, temperature: float = 0.7, top_p: float = 0.95, max_tokens: int = 1600,
             schema: dict | None = None, think: bool = False, think_budget: int = 4000, think_seconds: float = 120,
             seed: int | None = None, on_tokens=None) -> str:
        """The reply without its reasoning. ``on_tokens(n, thinking)`` is called while it is written."""
        t0 = time.time()
        kw = {"temperature": temperature, "top_p": top_p, "seed": self.seed if seed is None else seed,
              "max_tokens": max_tokens + (think_budget if think else 0)}
        if schema is not None:
            kw["response_format"] = {"type": "json_object", "schema": for_grammar(schema)}
        text, n, answered, thinking = "", 0, 0, False
        for chunk in self._stream(messages, think, **kw):
            piece = chunk["choices"][0].get("delta", {}).get("content") or ""
            if not piece:
                continue
            text += piece
            n += 1
            opened = any(t in text for t in THINK_OPEN)
            closed = any(t in text for t in THINK_CLOSE)
            thinking = opened and not closed
            answered += 0 if thinking else 1
            if on_tokens and n % 20 == 0:
                on_tokens(answered if not thinking else n, thinking)
            if thinking and (n >= think_budget or time.time() - t0 > think_seconds):
                _ol.log(f"(stopped thinking after {n} tokens, {time.time() - t0:.0f} s; answering directly)")
                return self.chat(messages, temperature=temperature, top_p=top_p, max_tokens=max_tokens, schema=schema,
                                 think=False, seed=seed, on_tokens=on_tokens)
        self.tokens = n
        return strip_thinking(text)

    def chat_json(self, messages: list[dict], schema: dict, *, temperature: float = 0.6, max_tokens: int = 1600,
                  seed: int | None = None, on_tokens=None) -> dict | None:
        """A dict that follows ``schema``, or None when the reply was cut off twice."""
        for i in range(2):
            text = self.chat(messages, temperature=temperature, max_tokens=max_tokens * (i + 1), schema=schema,
                             seed=(self.seed if seed is None else seed) + i, on_tokens=on_tokens)
            data = parse_json(text)
            if data is not None:
                return clip(data, schema)
        return None

    def look(self, images: list, question: str, *, schema: dict | None = None, system: str = "",
             max_tokens: int = 700, temperature: float = 0.2):
        """Ask about pictures (only when ``sees``). A dict with a schema, else text."""
        content = [{"type": "image_url", "image_url": {"url": data_url(p)}} for p in images]
        content.append({"type": "text", "text": question})
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
        text = self.chat(messages, temperature=temperature, max_tokens=max_tokens, schema=schema)
        if schema is None:
            return text
        data = parse_json(text)
        return clip(data, schema) if data is not None else None
