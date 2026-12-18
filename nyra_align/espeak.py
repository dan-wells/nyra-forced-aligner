"""espeak pronunciations for `espeak` models, shared by training and inference.

Training recipes use this module to write the lexicon, and the `espeak`
tokenizer uses it at alignment time, so both sides pronounce words
identically. Any change to the rules that alters a pronunciation needs a new
`RULES` version, which models record in `meta.json`.

  * Only words spellable with the model's letters (`chars.pronounce`) are
    phonemized; others (digits, symbols, other scripts) have no
    pronunciation, exactly as in a character model with the same letters.
  * The lexicon form goes to espeak as it is, one word per line, through
    phonemizer with a word separator, so that espeak's own expansion of a
    token into several words (`u.s`, `e.g`) keeps its phones apart.
  * The phones are espeak's own, with stress and length marks removed.
  * With an inventory, a word with any phone outside it has no
    pronunciation; nothing is dropped from a pronunciation.
"""

from __future__ import annotations

import logging
import threading

from . import chars

RULES = "espeak_v1"

_WORD_SEPARATOR = "|"
_MARKS = str.maketrans("", "", "ˈˌːˑ")   # stress and length


def espeak_version() -> str:
    """Version of the espeak library phonemizer loads, e.g. `1.51`."""
    from phonemizer.backend import EspeakBackend
    return ".".join(str(part) for part in EspeakBackend.version())


class Espeak:
    """espeak pronunciations of lexicon forms, cached and thread-safe.

    Args:
      language: espeak voice, e.g. `en-us`.
      letters: characters a word must be spelled with (see
        `chars.pronounce`) to be phonemized.
      inventory: the model's phones, or None to accept any phone (to collect
        an inventory from training text).
    """

    def __init__(self, language: str, letters, inventory=None):
        self.language = language
        self.letters = set(letters)
        self.inventory = None if inventory is None else set(inventory)
        self._backend = None
        self._separator = None
        self._cache: dict[str, list[str] | None] = {}
        self._lock = threading.Lock()

    def _init_backend(self):
        from phonemizer.backend import EspeakBackend
        from phonemizer.separator import Separator
        quiet = logging.getLogger(f"{__name__}.phonemizer")
        quiet.setLevel(logging.ERROR)
        self._backend = EspeakBackend(
            self.language, preserve_punctuation=False, with_stress=False,
            language_switch="remove-flags", logger=quiet)
        self._separator = Separator(phone=" ", word=_WORD_SEPARATOR, syllable="")

    def pronounce(self, forms: list[str], njobs: int = 1) -> list[list[str] | None]:
        """Pronunciations of lexicon forms.

        Args:
          forms: outputs of `chars.normalize`.
          njobs: espeak processes for forms not yet cached.

        Returns:
          One phone list per form, or None for a form without a
          pronunciation.
        """
        with self._lock:
            new = list(dict.fromkeys(
                form for form in forms if form not in self._cache
                and chars.pronounce(form, self.letters) is not None))
            if new:
                if self._backend is None:
                    self._init_backend()
                ipas = self._backend.phonemize(new, separator=self._separator,
                                               strip=True, njobs=njobs)
                for form, ipa in zip(new, ipas):
                    self._cache[form] = self._phones(ipa)
            return [self._cache.get(form) for form in forms]

    def _phones(self, ipa: str) -> list[str] | None:
        phones = ipa.replace(_WORD_SEPARATOR, " ").translate(_MARKS).split()
        if not phones or (self.inventory is not None
                          and any(phone not in self.inventory for phone in phones)):
            return None
        return phones
