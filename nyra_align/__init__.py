"""nyra-align: verbatim-aware, noise-robust forced alignment without Kaldi.

    from nyra_align import Aligner
    aligner = Aligner()                    # English, published model, device auto
    aligner = Aligner(pro=True)            # noise-robust variant
    result = aligner.align("audio.wav", "so i uhm [laughter] went there")
    result.words                # Word(word, start, end, type, phones, confidence)
    result.to_textgrid("out.TextGrid")
"""

import importlib
from typing import TYPE_CHECKING

from .version import __version__

# public name -> submodule, imported on first access so that light modules
# (`nyra_align.chars`) load without torch
_EXPORTS = {
    "Aligner": "aligner",
    "NyraModel": "model",
    "AlignmentResult": "outputs",
    "Word": "outputs",
    "Phone": "outputs",
    "DEFAULT_MODELS": "aligner",
    "SUPPORTED_LANGUAGES": "aligner",
    "resolve_model": "aligner",
}
__all__ = list(_EXPORTS)

if TYPE_CHECKING:
    from .aligner import (DEFAULT_MODELS, SUPPORTED_LANGUAGES, Aligner,
                          resolve_model)
    from .model import NyraModel
    from .outputs import AlignmentResult, Phone, Word


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
