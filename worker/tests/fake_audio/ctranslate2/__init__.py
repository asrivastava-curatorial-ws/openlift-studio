"""Stand-in for CTranslate2's device count."""
import os


def get_cuda_device_count():
    return int(os.environ.get("FAKE_CT2_GPUS", "1"))
