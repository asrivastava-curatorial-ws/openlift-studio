#!/usr/bin/env python3
"""Stand-in for ACE-Step's train.py (Side-Step): `fixed --preprocess` writes tensors, `fixed` writes the adapter."""
import argparse
import json
import os
import sys
from pathlib import Path

log = os.environ.get("FAKE_AUDIO_LOG")
if log:
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps({"call": "train_py", "argv": sys.argv[1:], "ckpt_env": os.environ.get("ACESTEP_CHECKPOINTS_DIR"),
                            "offline": os.environ.get("HF_HUB_OFFLINE")}) + "\n")
ap = argparse.ArgumentParser()
ap.add_argument("mode")
ap.add_argument("--checkpoint-dir", required=True)
ap.add_argument("--model-variant", default="turbo")
ap.add_argument("--preprocess", action="store_true")
ap.add_argument("--audio-dir")
ap.add_argument("--dataset-json")
ap.add_argument("--tensor-output")
ap.add_argument("--max-duration", type=float, default=240)
# like the real `train.py fixed` parser: required even with --preprocess
ap.add_argument("--dataset-dir", required=True)
ap.add_argument("--output-dir", required=True)
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--adapter-type", default="lora")
ap.add_argument("--save-every", type=int, default=10)
ap.add_argument("--offload-encoder", action="store_true")
ap.add_argument("--plain", action="store_true")
ap.add_argument("--yes", "-y", action="store_true")
a = ap.parse_args()
assert Path(a.checkpoint_dir, "acestep-v15-turbo").is_dir(), "turbo model folder missing"
if a.preprocess:
    data = json.loads(Path(a.dataset_json).read_text())
    out = Path(a.tensor_output)
    out.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(data["samples"]):
        assert (Path(a.dataset_json).parent / s["audio_path"]).exists()
        (out / f"{i}.pt").write_bytes(b"tensor")
    print(f"[OK] Preprocessing complete: {len(data['samples'])}")
    sys.exit(0)
# like the real run_fixed(): without --yes it asks, reads the end of its input, prints "Aborted." and exits 0
if not a.yes:
    try:
        input("Start training? [Y/n] ")
    except EOFError:
        print("\nAborted.", file=sys.stderr)
        sys.exit(0)
if os.environ.get("FAKE_FAIL") == "zerosteps":   # the real trainer yields [FAIL] updates and still exits 0
    print("[OK] Loaded 3 preprocessed samples")
    print("[FAIL] Training completed 0 steps -- no batches were processed.")
    print("       Possible causes:")
    sys.exit(0)
if os.environ.get("FAKE_FAIL") == "oom_update":
    print("[FAIL] Training failed: CUDA out of memory. Tried to allocate 2.00 GiB")
    sys.exit(0)
if os.environ.get("FAKE_FAIL") == "oom":
    print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB")
    sys.exit(1)
for e in range(1, a.epochs + 1, max(1, a.epochs // 5)):
    print(f"Epoch {e}/{a.epochs}, Step {e * 3}, Loss: 0.1234", flush=True)
final = Path(a.output_dir) / "final"
final.mkdir(parents=True, exist_ok=True)
name = "lokr_weights.safetensors" if a.adapter_type == "lokr" else "adapter_model.safetensors"
(final / name).write_bytes(b"weights")
(final / "adapter_config.json").write_text("{}")
print(f"[OK] Epoch {a.epochs}/{a.epochs} in 1.0s, Loss: 0.1000")
