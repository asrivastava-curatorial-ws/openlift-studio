"""Shared by the audio stand-ins: append one JSON line per call to $FAKE_AUDIO_LOG."""
import json
import os


def log(call: str, **data) -> None:
    path = os.environ.get("FAKE_AUDIO_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"call": call, **data}, default=str) + "\n")


def fail(what: str) -> bool:
    return what in os.environ.get("FAKE_FAIL", "").split(",")
