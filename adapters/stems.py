"""Separate songs into stems (vocals, drums, bass, other; or six with guitar and piano) with Demucs v4, plus an
instrumental (everything but the vocals).

Environment: demucs (Demucs 4.1, PyTorch, soundfile, imageio-ffmpeg).
Inputs: inputs.song — songs, or videos whose sound is separated.
Params: model (htdemucs | htdemucs_ft | htdemucs_6s), format, shifts, overlap.
Models: htdemucs | htdemucs-ft | htdemucs-6s — Hugging Face snapshots of adefossez/HTDemucs*: <name>.yaml (the bag
        of models) and one <signature>.safetensors per model.
Outputs: stem_dirs, stems_dir (first song), instrumental_path (first song)
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

import _audio
import _ol

MODEL_IDS = {"htdemucs": "htdemucs", "htdemucs_ft": "htdemucs-ft", "htdemucs_6s": "htdemucs-6s"}
NAMES = {"vocals": "Vocals", "drums": "Drums", "bass": "Bass", "other": "Other", "guitar": "Guitar", "piano": "Piano"}


def load_bag(folder: Path, name: str):
    """Demucs' Hugging Face loader, reading from a downloaded snapshot instead of the network."""
    import yaml
    from demucs.apply import BagOfModels
    from demucs.hf import load_safetensors_model
    spec = folder / f"{name}.yaml"
    if not spec.is_file():
        found = sorted(folder.glob("*.yaml"))
        if not found:
            _ol.fail(f"The {name} model folder is incomplete ({folder}); download it again in Engines → Demucs.")
        spec = found[0]
    bag = yaml.safe_load(spec.read_text("utf-8"))
    models = [load_safetensors_model(folder / f"{sig}.safetensors") for sig in bag["models"]]
    model = BagOfModels(models, bag.get("weights"), bag.get("segment"))
    model.eval()
    return model


def separate(model, wav: np.ndarray, device: str, shifts: int, overlap: float, report) -> dict[str, np.ndarray]:
    """wav: [n, 2] at the model's rate. Returns {stem: [n, 2]} (Demucs' own normalisation around the mix)."""
    import torch
    from demucs.apply import apply_model
    mix = torch.from_numpy(np.ascontiguousarray(wav.T)).float()
    ref = mix.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    total = max(1, len(model.models) * shifts)

    def cb(d: dict) -> None:
        if d.get("state") != "end":
            return
        length = max(1, int(d.get("audio_length") or 1))
        done = (int(d.get("model_idx_in_bag") or 0) * shifts + int(d.get("shift_idx") or 0)
                + min(1.0, (int(d.get("segment_offset") or 0) + 1) / length)) / total
        report(min(1.0, done))

    with torch.inference_mode():
        out = apply_model(model, ((mix - mean) / std)[None], shifts=shifts, split=True, overlap=overlap,
                          progress=False, device=device, callback=cb)[0]
    out = out * std + mean
    return {name: out[i].cpu().numpy().T.astype(np.float32) for i, name in enumerate(model.sources)}


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    songs = spec.input_list("song")
    if not songs:
        _ol.fail("Add a song.")
    name = p.get("model", "htdemucs")
    folder = (spec.get("models") or {}).get(MODEL_IDS[name])
    if not folder:
        _ol.fail(f"The {name} model is not downloaded: open Engines → Demucs and download it.")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        _ol.warn("No NVIDIA GPU found: separating on the CPU takes a few minutes per song.")
    _ol.progress(0.02, f"Loading {name}")
    model = load_bag(Path(folder), name)
    sr = int(model.samplerate)
    fmt = p.get("format", "wav")
    shifts, overlap = int(p.get("shifts", 1)), float(p.get("overlap", 0.25))
    root = spec.out_dir("stems")
    made = []
    for i, f in enumerate(songs):
        lo, hi = 0.05 + 0.93 * i / len(songs), 0.05 + 0.93 * (i + 1) / len(songs)
        _ol.progress(lo, f"{f.name}: reading")
        try:
            wav, _ = _audio.load(f, sr=sr)
        except _audio.NoAudio:
            _ol.warn(f"{f.name} has no sound — skipped.")
            continue
        wav = _audio.channels(wav, 2)
        stems = separate(model, wav, device, shifts, overlap,
                         lambda frac: _ol.progress(lo + (hi - lo) * 0.85 * frac, f"{f.name}: separating"))
        safe = re.sub(r"[^\w.-]+", "-", f.stem)
        folder_out, k = root / safe, 2
        while folder_out.exists():
            folder_out, k = root / f"{safe}-{k}", k + 1
        folder_out.mkdir(parents=True)
        _ol.progress(lo + (hi - lo) * 0.9, f"{f.name}: writing the stems")
        for stem, data in stems.items():
            path = _audio.save(folder_out / f"{stem}.{fmt}", data, sr)
            _ol.artifact("audio", path, f"{f.stem} · {NAMES.get(stem, stem.title())}")
        if "vocals" in stems:
            inst = sum(v for k2, v in stems.items() if k2 != "vocals")
            path = _audio.save(folder_out / f"instrumental.{fmt}", inst, sr)
            _ol.artifact("audio", path, f"{f.stem} · Instrumental (no vocals)")
        _ol.artifact("folder", folder_out, f"{f.stem} · stems")
        made.append(str(folder_out))
    if not made:
        _ol.fail("No song had sound to separate.")
    _ol.output("stem_dirs", made)
    _ol.output("stems_dir", made[0])
    inst = Path(made[0]) / f"instrumental.{fmt}"
    if inst.exists():
        _ol.output("instrumental_path", str(inst))
    _ol.metric("stems", ", ".join(NAMES.get(s, s) for s in model.sources))
    _ol.progress(1.0, "Separated")


if __name__ == "__main__":
    main()
