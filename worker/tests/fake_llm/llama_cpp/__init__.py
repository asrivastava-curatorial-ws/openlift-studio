"""Stand-in for llama-cpp-python: replays scripted replies and records every request.

$FAKE_LLM is a JSON file {"text": [...], "json": [...], "look": [...]}: replies for plain chats, for chats that
ask for JSON (response_format) and for questions with pictures, each used in order (the last one repeats).
Requests are appended to $FAKE_LLM.log, one JSON object per line.
"""
import json
import os

__version__ = "fake"
_count = {}


def llama_supports_gpu_offload():
    return bool(os.environ.get("FAKE_LLM_GPU"))


def _reply(kind):
    replies = json.load(open(os.environ["FAKE_LLM"], encoding="utf-8")).get(kind) or [""]
    i = _count.get(kind, 0)
    _count[kind] = i + 1
    r = replies[min(i, len(replies) - 1)]
    return r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)


def _log(**data):
    with open(os.environ["FAKE_LLM"] + ".log", "a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def _answer(kind, messages, kw):
    fmt = kw.get("response_format")
    if fmt is not None:
        assert fmt["type"] == "json_object" and "maxLength" not in json.dumps(fmt["schema"])  # crashes real llama.cpp
    assert kw.get("stream") is True and kw.get("max_tokens")
    _log(kind=kind, messages=messages, think=kw.get("enable_thinking"), temperature=kw.get("temperature"),
         schema=bool(fmt))
    text = _reply(kind)
    for i in range(0, len(text), 7):
        yield {"choices": [{"delta": {"content": text[i:i + 7]}}]}


class Llama:
    def __init__(self, model_path, n_ctx, n_gpu_layers, seed, verbose, chat_handler=None):
        assert model_path.endswith(".gguf") and "mmproj" not in model_path and not verbose
        _log(kind="load", file=os.path.basename(model_path), n_ctx=n_ctx, n_gpu_layers=n_gpu_layers,
             sees=chat_handler is not None)
        self.metadata = {"tokenizer.chat_template": "{{ enable_thinking }}" if os.environ.get("FAKE_LLM_THINKS") else ""}
        self.chat_handler = chat_handler
        self._chat_handlers = {"chat_template.default": lambda llama, messages, **kw: _answer(
            "json" if kw.get("response_format") else "text", messages, kw)}

    def create_chat_completion(self, messages, **kw):
        return _answer("json" if kw.get("response_format") else "text", messages, kw)
