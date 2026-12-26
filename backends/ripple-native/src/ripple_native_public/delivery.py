"""Expose the native constructor without changing source-bound FULL/RAW factories."""
from hashlib import sha256
from pathlib import Path

from particle_sliders.response import ResponseBackend
from ripple_native import factory


# The original training modules retain their own exact byte checks. These
# additions come from the installed Export v2 backport and affect delivery only.
EXPORT_SOURCES = {
    "isolation.py": "3d679b2cf02b902db7fa7bf36749b9382fcc4b18d6220cc56a3b001dd07db5a8",
    "export_v2.py": "7c65140c04f3604631a616fd08bc973cd079aa1fd2afcf804b21c1c3d9fbc84a",
    "export_receipt.py": "1a98470220ee42197d29764574cad5b2e811f9b201eee4d65229c15b28a0955d",
}


class NativeTraining(ResponseBackend):
    @staticmethod
    def open_training(config, *, resume=None):
        import particle_sliders
        root = Path(particle_sliders.__file__).parent
        for name, expected in EXPORT_SOURCES.items():
            if sha256((root / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Installed delivery source differs: {name}")
        return factory.open_training(config, resume=resume)


TRAINING = NativeTraining(**vars(factory.TRAINING))
