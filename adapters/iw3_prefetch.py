"""Download iw3 depth/stereo models once (via iw3's own download code), so conversion runs offline.

Environment: iw3. Called by the model manager with {"args": {"depth_models": [...], "stereo_methods": [...]}}.
Each model is loaded once on the CPU, which triggers iw3's downloader and the torch.hub code fetch.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import _ol


def main() -> None:
    spec = json.loads(Path(sys.argv[1]).read_text("utf-8"))
    args = spec.get("args") or {}
    root = Path(os.environ["OPENLIFT_SRC"]) / "nunif"
    sys.path.insert(0, str(root))
    os.chdir(root)
    depth = list(args.get("depth_models") or [])
    stereo = list(args.get("stereo_methods") or [])
    total = max(1, len(depth) + len(stereo))
    done = 0
    # torch.hub asks api.github.com whether a branch belongs to a fork before the first download.
    # Behind proxies or GitHub API rate limits that check fails; the repos used by iw3 are fixed
    # upstream repos, so a failed check is logged and the download continues.
    import torch.hub as hub
    _orig_validate = hub._validate_not_a_forked_repo

    def _validate(owner, name, ref):
        try:
            return _orig_validate(owner, name, ref)
        except Exception as e:  # noqa: BLE001
            _ol.log(f"GitHub API check for {owner}/{name}@{ref} unavailable ({e}); continuing")

    hub._validate_not_a_forked_repo = _validate

    # If the GitHub archive download (codeload.github.com) is blocked, fetch the same branch with git.
    _orig_get = hub._get_cache_or_reload

    def _get(github, force_reload, trust_repo, calling_fn, verbose=True, skip_validation=False):
        try:
            return _orig_get(github, force_reload, trust_repo, calling_fn, verbose, skip_validation)
        except Exception as e:  # noqa: BLE001
            owner, name, ref = hub._parse_repo_info(github)
            repo_dir = os.path.join(hub.get_dir(), "_".join([owner, name, ref.replace("/", "_")]))
            if os.path.isdir(repo_dir):
                return repo_dir
            _ol.log(f"archive download of {owner}/{name}@{ref} failed ({e}); trying git clone")
            subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", ref, f"https://github.com/{owner}/{name}.git",
                            repo_dir], check=True)
            return repo_dir

    hub._get_cache_or_reload = _get
    from iw3.depth_model_factory import create_depth_model
    from iw3.stereo_model_factory import create_stereo_model
    for name in depth:
        _ol.progress(done / total, f"Downloading depth model {name}")
        model = create_depth_model(name)
        model.load(gpu=-1)
        if getattr(model, "model", None) is None:
            _ol.fail(f"Depth model {name} could not be downloaded or loaded.")
        del model
        done += 1
    for method in stereo:
        _ol.progress(done / total, f"Downloading stereo model {method}")
        create_stereo_model(method, divergence=2.0, device_id=-1)
        done += 1
    _ol.progress(1.0, "iw3 models ready")


if __name__ == "__main__":
    _ol._install_signal_handlers()
    main()
