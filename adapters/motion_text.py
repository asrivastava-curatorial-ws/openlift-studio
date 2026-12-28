"""Sentences → body motion with NVIDIA Kimodo, through its own command line.

Environment: kimodo. Params: prompt ("A person bows. A person waves with the right hand."), seconds (per sentence),
variants, seed, steps. Models: kimodo-soma, llm2vec-mntp, llm2vec-supervised, llama3-8b-instruct.
Outputs: motion_path, motion_paths (BVH in T-pose, centimetres)
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path

import _ol

NAME = "Kimodo-SOMA-RP-v1.2"


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        dst.symlink_to(src.resolve(), target_is_directory=src.is_dir())
    except OSError:
        shutil.copytree(src, dst) if src.is_dir() else shutil.copy2(src, dst)


def text_encoders(models: dict, root: Path) -> Path:
    """The two LLM2Vec adapters under the names Kimodo looks for, the first one pointing at the local Llama weights
    instead of the Hugging Face page."""
    base = root / "McGill-NLP" / "LLM2Vec-Meta-Llama-3-8B-Instruct-mntp"
    base.mkdir(parents=True, exist_ok=True)
    for f in Path(models["llm2vec-mntp"]).iterdir():
        if f.name == "adapter_config.json":
            cfg = json.loads(f.read_text("utf-8"))
            cfg["base_model_name_or_path"] = str(Path(models["llama3-8b-instruct"]).resolve())
            (base / f.name).write_text(json.dumps(cfg, indent=1), "utf-8")
        elif not (base / f.name).exists():
            link(f, base / f.name)
    for f in Path(models["llama3-8b-instruct"]).glob("tokenizer*"):       # in case the adapter comes without its own
        if not (base / f.name).exists():
            link(f, base / f.name)
    sup = root / "McGill-NLP" / "LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised"
    sup.mkdir(parents=True, exist_ok=True)
    for f in Path(models["llm2vec-supervised"]).iterdir():
        if f.name == "adapter_config.json":
            cfg = json.loads(f.read_text("utf-8"))
            cfg["base_model_name_or_path"] = str(base)
            (sup / f.name).write_text(json.dumps(cfg, indent=1), "utf-8")
        elif not (sup / f.name).exists():
            link(f, sup / f.name)
    return root


def sentences(text: str) -> list[str]:
    """Kimodo splits at full stops: one movement per sentence, no other dots."""
    text = re.sub(r"(?<=\d)\.(?=\d)", ",", text)               # 1.5 m → 1,5 m
    out = [" ".join(s.split()) for s in re.split(r"[.!?;\n]+", text) if s.strip()]
    return [s if len(s.split()) > 1 else f"A person {s.lower()}" for s in out][:8]


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    parts = sentences(str(p.get("prompt") or ""))
    if not parts:
        _ol.fail("Describe the movement in a sentence, e.g. “A person bows and waves with the right hand.”")
    models = spec.get("models") or {}
    for mid, what in (("kimodo-soma", "Kimodo's weights"), ("llm2vec-mntp", "The text encoder"), ("llm2vec-supervised", "The text encoder"),
                      ("llama3-8b-instruct", "Meta Llama 3, the text encoder's base")):
        if not models.get(mid):
            _ol.fail(f"{what} is not downloaded: open Engines → Text → body motion and download it.")
    seconds = max(2.0, min(10.0, float(p.get("seconds", 5))))
    n = max(1, min(6, int(p.get("variants", 2))))
    seed = int(p.get("seed", -1))
    seed = random.randrange(2**31 - 1) if seed < 0 else seed
    import torch
    gpu = torch.cuda.mem_get_info()[0] / 1024**3 if torch.cuda.is_available() else 0.0
    work = spec.step_dir / "kimodo"
    work.mkdir(exist_ok=True)
    ckpt = work / "models"
    if not (ckpt / NAME).exists():
        link(Path(models["kimodo-soma"]), ckpt / NAME)
    env = {**os.environ, "PYTHONPATH": str(spec.src / "kimodo") + os.pathsep + os.environ.get("PYTHONPATH", ""), "CHECKPOINT_DIR": str(ckpt),
           "TEXT_ENCODER_MODE": "local", "TEXT_ENCODERS_DIR": str(text_encoders(models, work / "text")),
           "TEXT_ENCODER_DEVICE": "cuda" if gpu > 21 else "cpu", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    import importlib.util
    fixed = importlib.util.find_spec("motion_correction") is not None
    out = work / "motion"
    cmd = [sys.executable, "-u", "-m", "kimodo.scripts.generate", ". ".join(parts) + ".", "--model", NAME, "--duration", f"{seconds:g}",
           "--num_samples", n, "--diffusion_steps", max(10, int(p.get("steps") or 100)), "--seed", seed, "--output", out, "--bvh", "--bvh_standard_tpose"]
    if not fixed:
        cmd.append("--no-postprocess")
        _ol.warn("The foot-contact correction is not installed (it needs a C++ compiler), so feet may slide a little.")
    _ol.progress(0.03, "Loading the text encoder" + ("" if gpu > 21 else " into RAM (a minute or two)"))
    stage = _ol.StageProgress(0.35, 0.95, share=0.9)

    def on_line(line: str, _cr: bool) -> None:
        if line.startswith("Loaded model"):
            _ol.progress(0.3, "Reading the description")
        elif line.startswith("Will generate"):
            _ol.progress(0.34, "Moving")
        else:
            stage.feed(line)
    t0 = time.time()
    _ol.run(cmd, cwd=work, env=env, on_line=on_line)
    found = sorted(work.glob("motion*.bvh")) + sorted((work / "motion").glob("*.bvh") if (work / "motion").is_dir() else [])
    if not found:
        _ol.fail("Kimodo wrote no motion file." + _ol.error_hint())
    od = spec.out_dir("motion")
    stem = _ol.file_name(" ".join(parts[0].split()[2:8]) if parts[0].lower().startswith("a person") else parts[0], "motion", 40, "-").lower()
    paths = []
    for i, f in enumerate(found):
        g, k = od / f"{stem}-{i + 1}.bvh", 2
        while g.exists():
            g, k = od / f"{stem}-{i + 1}-{k}.bvh", k + 1
        shutil.copy2(f, g)
        g.with_suffix(".json").write_text(json.dumps({"app": "OpenLift Studio", "model": NAME, "sentences": parts, "seconds_each": seconds,
                                                      "seed": seed, "version": i + 1, "licence": "NVIDIA Open Model License"}, indent=1,
                                                     ensure_ascii=False), "utf-8")
        _ol.artifact("motion", g, f"Motion {i + 1} · {len(parts) * seconds:.0f} s")
        paths.append(str(g))
    _ol.metric("model", NAME)
    _ol.metric("sentences", len(parts))
    _ol.metric("seconds", round(time.time() - t0, 1))
    _ol.output("motion_path", paths[0])
    _ol.output("motion_paths", paths)
    _ol.progress(1.0, f"{len(paths)} motion(s)")


if __name__ == "__main__":
    main()
