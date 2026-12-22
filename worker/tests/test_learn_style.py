"""Songs → House style (learn_style.py) with a stand-in for ACE-Step's trainer, and Text → Song using the style."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

from audio_helpers import FAKE, calls_of, errors, outputs, progress_monotonic, run
from test_song import BASE, call, models as song_models, run_song

SRC = Path(__file__).resolve().parent / "fake_acestep_src"


def songs(tmp: Path) -> list[str]:
    out = []
    for i, (caption, lyrics) in enumerate((("bright children's song, tabla and flute", "[Verse]\nStars above"),
                                           ("", ""), ("", ""))):
        f = tmp / f"jingle {i + 1}.wav"
        f.write_bytes(b"RIFF")
        if caption:
            f.with_suffix(".json").write_text(json.dumps({"caption": caption, "lyrics": lyrics, "bpm": 110,
                                                          "keyscale": "D major", "vocal_language": "hi"}))
        out.append(str(f))
    (tmp / "jingle 2.lrc").write_text("[ti:x]\n[00:01.00]Moon and sun\n[00:03.00]<00:03.00>Day <00:03.50>night\n")
    return out


def learn(tmp: Path, params: dict, env: dict | None = None, ok=True):
    ms = song_models(tmp)
    return run(tmp, "learn_style", params, inputs={"songs": songs(tmp)}, models=ms, extra={"backend_src": str(SRC)},
               env={"FAKE_CUDA": "1", **(env or {})}, ok=ok)


def test_lokr_style_dataset_training_and_result(tmp_path):
    ev, calls = learn(tmp_path, {"name": "VITM Jingles", "prompt": "cheerful museum jingles", "adapter": "lokr",
                                 "epochs": 0, "max_seconds": 120, "instrumental": False})
    runs = calls_of(calls, "train_py")
    assert len(runs) == 2
    pre, train = runs[0]["argv"], runs[1]["argv"]
    assert pre[:3] == ["--yes", "--plain", "fixed"] and pre[pre.index("--model-variant") + 1] == "turbo"
    assert Path(pre[pre.index("--checkpoint-dir") + 1], "acestep-v15-turbo").is_dir()
    assert "--preprocess" in pre and pre[pre.index("--max-duration") + 1] == "120"
    assert train[train.index("--adapter-type") + 1] == "lokr" and train[train.index("--epochs") + 1] == "500"
    assert "--offload-encoder" in train and runs[1]["offline"] == "1"
    data = json.loads(Path(pre[pre.index("--dataset-json") + 1]).read_text())
    assert data["metadata"]["custom_tag"] == "vitmjingles" and data["metadata"]["tag_position"] == "prepend"
    s = data["samples"]
    assert s[0]["caption"] == "bright children's song, tabla and flute" and s[0]["bpm"] == 110 and s[0]["language"] == "hi"
    assert s[1]["caption"] == "cheerful museum jingles" and s[1]["lyrics"] == "Moon and sun\nDay night"  # from the .lrc
    assert s[2]["lyrics"] == "[Instrumental]" and s[2]["is_instrumental"] is True
    style = Path(outputs(ev)["style_dir"])
    meta = json.loads((style / "style.json").read_text())
    assert meta["trigger"] == "vitmjingles" and meta["adapter"] == "lokr" and len(meta["songs"]) == 3
    assert (style / "adapter" / "lokr_weights.safetensors").exists()
    assert progress_monotonic(ev)


def upstream_parser():
    """ACE-Step 1.5's real `train.py` argument parser (vendored at the pinned commit)."""
    f = Path(__file__).resolve().parent / "upstream_contracts" / "acestep_train_args.py"
    spec = importlib.util.spec_from_file_location("acestep_train_args", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_root_parser()


def test_trainer_command_lines_match_the_real_parser(tmp_path, capsys):
    """The 2.2.0 smoke test failed here: `fixed --preprocess` without --dataset-dir/--output-dir exits 2."""
    ev, calls = learn(tmp_path, {"name": "VITM Jingles", "adapter": "lokr", "epochs": 0})
    runs = calls_of(calls, "train_py")
    assert len(runs) == 2
    parser = upstream_parser()
    pre = parser.parse_args(runs[0]["argv"])         # raises SystemExit on any missing or unknown argument
    train = parser.parse_args(runs[1]["argv"])
    assert pre.subcommand == "fixed" and pre.preprocess and pre.tensor_output == train.dataset_dir
    assert not train.preprocess and train.adapter_type == "lokr" and train.offload_encoder
    assert pre.yes and train.yes and train.plain     # 2.2.1: without --yes it waited for "Start training? [Y/n]"
    assert train.output_dir and train.epochs == 500 and train.model_variant == "turbo"
    old = list(runs[0]["argv"])                       # the 2.2.0 command line: the same without the two paths
    for flag in ("--dataset-dir", "--output-dir"):
        i = old.index(flag)
        del old[i:i + 2]
    capsys.readouterr()
    try:
        parser.parse_args(old)
        raise AssertionError("expected the real parser to reject the 2.2.0 command line")
    except SystemExit as e:
        assert e.code == 2
    assert "required: --dataset-dir, --output-dir" in capsys.readouterr().err


def test_lora_epochs_by_song_count_and_out_of_memory_advice(tmp_path):
    ev, calls = learn(tmp_path, {"name": "Choir", "adapter": "lora", "epochs": 0}, env={"FAKE_FAIL": "oom"}, ok=False)
    train = calls_of(calls, "train_py")[1]["argv"]
    assert train[train.index("--epochs") + 1] == "800"       # LoRA with up to 20 songs
    assert "out of memory" in errors(ev)


def test_needs_a_gpu(tmp_path):
    ev, _ = learn(tmp_path, {"name": "x"}, env={"FAKE_CUDA": "0"}, ok=False)
    assert "GPU" in errors(ev)


def test_text_to_song_with_a_house_style(tmp_path):
    ev, _ = learn(tmp_path, {"name": "VITM Jingles", "adapter": "lora", "epochs": 10})
    style = outputs(ev)["style_dir"]
    (tmp_path / "s").mkdir()
    ms = song_models(tmp_path / "s")
    params = dict(BASE, model="xl-turbo", style_strength=0.6)
    events, scalls = run_song(tmp_path, params, ms, inputs={"style": [style]}, name="styled")
    init = call(scalls, "initialize_service")
    assert init["config_path"] == "acestep-v15-turbo" and init["quantization"] is None   # styles use the standard model
    assert call(scalls, "load_lora")["path"].endswith("adapter")
    assert call(scalls, "set_lora_scale")["value"] == 0.6 and call(scalls, "set_use_lora")["use"] is True
    gen = call(scalls, "generate_music")
    assert gen["params"]["caption"].startswith("vitmjingles, ")
    song = Path([e for e in events if e["type"] == "output" and e["key"] == "song_paths"][0]["value"][0])
    assert json.loads(song.with_suffix(".json").read_text())["house_style"]["strength"] == 0.6


def test_a_folder_that_is_not_a_style(tmp_path):
    ms = song_models(tmp_path)
    junk = tmp_path / "junk"
    junk.mkdir()
    events, _ = run_song(tmp_path, dict(BASE), ms, inputs={"style": [str(junk)]}, ok=False, name="junk")
    assert "not a house style" in " ".join(e.get("message", "") for e in events if e["type"] == "error")


def test_fake_paths_exist():
    assert (SRC / "ACE-Step-1.5" / "train.py").is_file() and (FAKE / "torch" / "__init__.py").is_file()
    assert os.access(SRC / "ACE-Step-1.5" / "train.py", os.R_OK)


def test_trainer_failures_reported_with_exit_0_are_caught(tmp_path):
    """ACE-Step's trainer prints [FAIL] updates and still exits 0; the job must fail with its words."""
    ev, _ = learn(tmp_path, {"name": "Choir", "adapter": "lokr", "epochs": 0}, env={"FAKE_FAIL": "zerosteps"},
                  ok=False)
    assert "ACE-Step's trainer said: Training completed 0 steps -- no batches were processed." in errors(ev)
    ev, _ = learn(tmp_path / "b", {"name": "Choir", "adapter": "lokr", "epochs": 0},
                  env={"FAKE_FAIL": "oom_update"}, ok=False)
    assert "ran out of memory" in errors(ev)
