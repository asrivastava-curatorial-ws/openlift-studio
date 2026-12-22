from pathlib import Path

from _log import log


class FeaturesUtils:
    def __init__(self, *, tod_vae_ckpt=None, bigvgan_vocoder_ckpt=None, synchformer_ckpt=None, enable_conditions=True,
                 mode="16k", need_vae_encoder=True):
        assert Path(tod_vae_ckpt).is_file() and Path(synchformer_ckpt).is_file()
        log("features", mode=mode, vae=Path(tod_vae_ckpt).name, synch=Path(synchformer_ckpt).name,
            need_vae_encoder=need_vae_encoder)

    def to(self, *a, **k):
        return self

    def eval(self):
        return self
