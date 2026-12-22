"""Learn a house style from a set of songs: a LoKr or LoRA adapter for ACE-Step 1.5's turbo model, trained with
ACE-Step's own trainer (train.py fixed — the upstream-integrated Side-Step), for Text → Song's ‘House style’.

Environment: acestep (ACE-Step 1.5 at its pinned commit; peft and LyCORIS come with its locked dependencies).
Inputs: inputs.songs — audio files; lyrics and descriptions are taken from OpenLift's <song>.json sidecar, a
        <song>.lyrics.txt / .txt, or the lines of a <song>.lrc.
Params: name, prompt (what the songs share), adapter (lokr | lora), epochs (0 = automatic), max_seconds, instrumental.
Models: acestep-main.
Outputs: style_dir (styles/<slug>/: style.json and adapter/)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import _ol
from song import build_checkpoints, sidecar, slug

EPOCH = re.compile(r"Epoch (\d+)/(\d+)")


def lyrics_for(song: Path, meta: dict) -> str:
    if meta.get("lyrics"):
        return str(meta["lyrics"])
    for cand in (song.with_suffix(".lyrics.txt"), song.with_suffix(".txt")):
        if cand.is_file():
            return cand.read_text("utf-8", errors="replace").strip()
    lrc = song.with_suffix(".lrc")
    if lrc.is_file():
        lines = []
        for raw in lrc.read_text("utf-8", errors="replace").splitlines():
            line = re.sub(r"\[\d{1,3}:\d{1,2}(?:[.:]\d{1,3})?\]|<\d{1,3}:\d{1,2}(?:[.:]\d{1,3})?>", "", raw).strip()
            if line and not re.match(r"^\[[a-z]+:", line):
                lines.append(line)
        return "\n".join(lines)
    return ""


def dataset(songs: list[Path], folder: Path, p: dict, trigger: str) -> Path:
    """Links to the songs plus ACE-Step's dataset JSON (paths relative to the JSON's folder)."""
    folder.mkdir(parents=True, exist_ok=True)
    samples = []
    shared = " ".join(str(p.get("prompt") or "").split())
    for i, s in enumerate(songs):
        meta = sidecar(s)
        name = f"{i + 1:03d}-{re.sub(r'[^A-Za-z0-9._-]+', '-', s.stem)[:60]}{s.suffix.lower()}"
        dst = folder / name
        try:
            os.symlink(s.resolve(), dst)
        except OSError:
            shutil.copy2(s, dst)
        lyrics = "" if p.get("instrumental") else lyrics_for(s, meta)
        sample = {"audio_path": f"./{name}", "filename": name,
                  "caption": str(meta.get("caption") or shared or s.stem.replace("_", " ").replace("-", " ")),
                  "lyrics": lyrics or "[Instrumental]", "is_instrumental": not lyrics, "custom_tag": trigger}
        for k_src, k_dst in (("bpm", "bpm"), ("keyscale", "keyscale"), ("timesignature", "timesignature"),
                             ("vocal_language", "language")):
            if meta.get(k_src):
                sample[k_dst] = meta[k_src]
        samples.append(sample)
    data = {"metadata": {"name": p.get("name") or "house style", "custom_tag": trigger, "tag_position": "prepend",
                         "genre_ratio": 0, "all_instrumental": all(x["is_instrumental"] for x in samples),
                         "num_samples": len(samples)},
            "samples": samples}
    js = folder / "dataset.json"
    js.write_text(json.dumps(data, ensure_ascii=False, indent=1), "utf-8")
    return js


def run_train(args: list[str], cwd: Path, env: dict, lo: float, hi: float, what: str) -> None:
    state = {"last": lo}
    fails: list[str] = []   # ACE-Step's trainer reports most failures as "[FAIL] …" and still exits 0
    aborted: list[str] = []

    def on_line(line: str, cr: bool) -> None:
        m = EPOCH.search(line)
        if m:
            done, total = int(m.group(1)), max(1, int(m.group(2)))
            f = lo + (hi - lo) * min(1.0, done / total)
            if f - state["last"] >= 0.002:
                state["last"] = f
                _ol.progress(f, f"{what}: epoch {done} of {total}")
        elif "[FAIL]" in line:
            fails.append(line.split("[FAIL]", 1)[1].strip())
            _ol.log(line)
        elif line.strip() == "Aborted.":
            aborted.append(line)

    code = _ol.run(args, cwd=str(cwd), env=env, on_line=on_line, check=False)
    if code != 0 or fails:
        hint = _ol.error_hint()
        said = " ".join([*fails, hint, *_ol.recent_output()]).lower()
        if "out of memory" in said:
            _ol.fail("The GPU ran out of memory while learning the style. Lower ‘Use the first’ (seconds of each "
                     "song), choose LoKr, or close other programs using the GPU.")
        if fails:
            _ol.fail(f"{what} stopped. ACE-Step's trainer said: {fails[0]}")
        _ol.fail(f"{what} stopped (exit {code}). {hint}".strip())
    if aborted:  # it asked "Start training? [Y/n]" (--yes missing) and read the end of its input
        _ol.fail(f"{what} did not start: ACE-Step's trainer stopped at its confirmation prompt.")


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    songs = spec.input_list("songs")
    if len(songs) < 2:
        _ol.fail("Add at least 2 songs (8–20 that share the style work best).")
    models = spec.get("models") or {}
    if not models.get("acestep-main"):
        _ol.fail("ACE-Step's weights are not downloaded: open Engines → ACE-Step and download them.")
    try:
        import torch
        if not torch.cuda.is_available():
            _ol.fail("Learning a style needs an NVIDIA GPU (16 GB or more).")
        vram = torch.cuda.get_device_properties(0).total_memory / 2**30
    except ImportError:
        vram = 0.0
    if 0 < vram < 15:
        _ol.warn(f"This GPU has {vram:.0f} GB; ACE-Step's trainer is made for 16 GB or more and may run out of memory.")
    name = " ".join(str(p.get("name") or "").split()) or "House style"
    trigger = slug(name, "housestyle").replace("-", "")
    adapter = p.get("adapter", "lokr")
    epochs = int(p.get("epochs") or 0) or (500 if adapter == "lokr" or len(songs) > 20 else 800)

    root = Path((spec.get("paths") or {}).get("models") or os.environ.get("OPENLIFT_MODELS") or spec.job_dir) / "acestep"
    _ol.progress(0.01, "Preparing ACE-Step's model folder")
    ckpt = build_checkpoints(models, root)
    src = spec.src / "ACE-Step-1.5"
    train_py = src / "train.py"
    if not train_py.is_file():
        _ol.fail("ACE-Step's trainer (train.py) is missing: reinstall ACE-Step in Engines.")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
           "ACESTEP_CHECKPOINTS_DIR": str(ckpt), "ACESTEP_PROJECT_ROOT": str(root),
           "PYTHONPATH": os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")]).strip(os.pathsep)}
    work = spec.step_dir
    data_json = dataset(songs, work / "dataset", p, trigger)
    tensors = work / "tensors"
    out = work / "training"
    # `train.py fixed` requires --dataset-dir and --output-dir even with --preprocess (which returns before
    # training), so both calls pass them.
    # --yes/--plain belong to train.py itself, before the subcommand: without --yes it asks "Start training? [Y/n]",
    # reads the end of its input and exits 0 without training (2.2.1 smoke test)
    common = [sys.executable, "-u", str(train_py), "--yes", "--plain", "fixed",
              "--checkpoint-dir", str(ckpt), "--model-variant", "turbo", "--dataset-dir", str(tensors),
              "--output-dir", str(out)]

    t0 = time.time()
    _ol.progress(0.03, f"Reading {len(songs)} songs (audio, lyrics and descriptions)")
    run_train(common + ["--preprocess", "--audio-dir", str(work / "dataset"), "--dataset-json", str(data_json),
                        "--tensor-output", str(tensors), "--max-duration", str(int(p.get("max_seconds", 120)))],
              work, env, 0.03, 0.2, "Reading the songs")
    if not any(tensors.glob("*.pt")):
        _ol.fail("No song could be read for training. Use WAV, FLAC or MP3 files.")

    args = common + ["--epochs", str(epochs), "--adapter-type", adapter, "--save-every", str(max(50, epochs // 2)),
                     "--offload-encoder"]
    _ol.progress(0.2, f"Learning the style ({adapter.upper()}, {epochs} epochs)")
    run_train(args, work, env, 0.2, 0.97, "Learning the style")
    final = out / "final"
    if not final.is_dir() or not any(final.rglob("*.safetensors")):
        _ol.fail("Training finished without saving the style (no final adapter).")

    styles = spec.out_dir("styles")
    dest = styles / slug(name, "house-style")
    k = 2
    while dest.exists():
        dest = styles / f"{slug(name, 'house-style')}-{k}"
        k += 1
    shutil.copytree(final, dest / "adapter")
    meta = {"name": name, "trigger": trigger, "adapter": adapter, "epochs": epochs, "base_model": "acestep-v15-turbo",
            "songs": [s.name for s in songs], "description": " ".join(str(p.get("prompt") or "").split()),
            "max_seconds": int(p.get("max_seconds", 120)), "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "minutes": round((time.time() - t0) / 60, 1),
            "note": "Use with OpenLift's Text → Song (House style). Made from the songs listed; use only music you own or may use."}
    (dest / "style.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), "utf-8")
    _ol.artifact("folder", dest, f"House style · {name} ({adapter.upper()}, {len(songs)} songs)")
    _ol.output("style_dir", str(dest))
    _ol.metric("songs", len(songs))
    _ol.metric("training", f"{meta['minutes']} min")
    _ol.progress(1.0, "Style learned")


if __name__ == "__main__":
    main()
