"""Stand-in for the parts of ACE-Step 1.5 that adapters/song.py uses (tests only).

Every call is appended as one JSON line to $FAKE_ACESTEP_LOG so tests can check what the adapter asked for.
$FAKE_ACESTEP_VRAM sets the GPU size (GB), $FAKE_ACESTEP_FAIL makes one part fail (dit, vllm, lm, generate).
"""
import json
import os


def _log(call, **data):
    path = os.environ.get("FAKE_ACESTEP_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"call": call, **data}, default=str) + "\n")
