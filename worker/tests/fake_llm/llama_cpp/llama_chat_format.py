"""Stand-in for the vision chat handlers (see __init__.py)."""
import os

from . import _answer


class MTMDChatHandler:
    def __init__(self, clip_model_path, verbose=True, use_gpu=True):
        assert os.path.basename(clip_model_path).startswith("mmproj")

    def __call__(self, *, llama, messages, **kw):
        last = messages[-1]["content"]
        if isinstance(last, list):
            assert last[0]["type"] == "image_url" and last[0]["image_url"]["url"].startswith("data:image/png;base64,")
            messages = messages[:-1] + [{"role": "user", "content": [p for p in last if p["type"] == "text"]}]
            return _answer("look", messages, kw)
        return _answer("json" if kw.get("response_format") else "text", messages, kw)


class Gemma4ChatHandler(MTMDChatHandler):
    pass
