from _log import log


class MMAudio:
    seq_len_audio = 0

    def to(self, *a, **k):
        return self

    def eval(self):
        return self

    def load_weights(self, state):
        log("load_weights", path=state.get("path"))

    def update_seq_lengths(self, latent_seq_len, clip_seq_len, sync_seq_len):
        from mmaudio.eval_utils import CONFIG_44K
        self.seq_len_audio = CONFIG_44K.num_audio_frames
        log("seq_lengths", latent=latent_seq_len, clip=clip_seq_len, sync=sync_seq_len)


def get_my_mmaudio(name):
    log("get_my_mmaudio", name=name)
    return MMAudio()
