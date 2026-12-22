"""Stand-in for chatterbox.models.s3gen.S3Gen."""
from _log import log


class S3Gen:
    def __init__(self):
        self.loaded = False

    def load_state_dict(self, state, strict=True):
        assert state.get("fake") == "s3gen", "s3gen.pt was not the file loaded"
        self.loaded = True
        log("s3gen_load", strict=strict)

    def to(self, device):
        return self

    def eval(self):
        return self
