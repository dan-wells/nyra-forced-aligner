"""Text rules for character-level models, shared by training and inference.

Training recipes import this module to write transcripts and the character
lexicon, and the `chars` tokenizer uses it at alignment time, so both sides
split, normalise and spell words identically. Any change to the rules that
alters a lexicon form or pronunciation needs a new `NORMALIZER` version, which
models record in `meta.json`.

  * Words are whitespace tokens with boundary punctuation stripped off their
    edges. Stripped marks belong to the word boundary they touch; tokens made
    only of punctuation belong to the boundary they sit on. A trailing hyphen
    (`you-`) is boundary punctuation like any other.
  * Boundary punctuation is any Unicode punctuation character except those in
    `SPOKEN`, which are read aloud and stay part of the word. Apostrophes at a
    word's edge also stay (`'cause`, `dogs'`).
  * A word's lexicon form is its text casefolded and NFKC-composed, with
    apostrophe and hyphen variants mapped to `'` and `-`. Characters among the
    model's letters stay as they are; any other character is NFKD-decomposed
    with its combining marks dropped (`é` -> `e` unless `é` is a letter). With
    no letters given, every character is folded this way.
  * A form's pronunciation is its characters minus the silent ones (`SILENT`:
    apostrophes, hyphens and periods), provided every remaining character is in
    the model's inventory. Otherwise the word is unspellable and aligns as
    `UNK_WORD`.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

NORMALIZER = "chars_v2"
# Forms under `chars_v1` equal `chars_v2` forms with no letters given
NORMALIZERS = ("chars_v1", NORMALIZER)
UNK_WORD = "<unk>"

APOSTROPHES = "'\u2018\u2019\u02bc"
HYPHENS = "-\u2010\u2011"
SPOKEN = "%&@#"
SILENT = "'-."


@dataclass
class TextWord:
    """One word of a transcript.

    Attributes:
      raw: whitespace token as given, including any boundary punctuation.
      text: `raw` without boundary punctuation, original casing.
      form: normalised lexicon form of `text`.
      position: index of `raw` among the transcript's whitespace tokens.
    """
    raw: str
    text: str
    form: str
    position: int


@dataclass
class SplitText:
    """A transcript as words plus the punctuation at each word boundary.

    Attributes:
      words: the transcript's words in order.
      boundaries: `len(words) + 1` strings; entry `i` holds the punctuation
        between `words[i - 1]` and `words[i]` (entry 0 before the first word,
        the last entry after the last word), as the stripped marks and
        standalone punctuation tokens joined by single spaces in text order.
    """
    words: list[TextWord]
    boundaries: list[str]


def is_boundary_punct(char: str) -> bool:
    """Whether `char` is punctuation that marks a word boundary."""
    return (unicodedata.category(char).startswith("P")
            and char not in SPOKEN and char not in APOSTROPHES)


def normalize(text: str, letters=None) -> str:
    """Lexicon form of a word's text.

    Args:
      text: a word's text.
      letters: characters to keep composed, or None to fold all.
    """
    composed = unicodedata.normalize("NFKC", text.casefold())
    form = "".join(
        c if letters is not None and c in letters else
        "".join(d for d in unicodedata.normalize("NFKD", c) if not unicodedata.combining(d))
        for c in composed)
    for apostrophe in APOSTROPHES[1:]:
        form = form.replace(apostrophe, "'")
    for hyphen in HYPHENS[1:]:
        form = form.replace(hyphen, "-")
    return form


def pronounce(form: str, inventory) -> list[str] | None:
    """Character pronunciation of a lexicon form, or None if unspellable.

    Args:
      form: output of `normalize`.
      inventory: container of the model's character phones.

    Returns:
      The non-silent characters of `form` in order, or None when one of them
      is outside `inventory` or none are left.
    """
    chars = [c for c in form if c not in SILENT]
    if not chars or any(c not in inventory for c in chars):
        return None
    return chars


def split_text(text: str, letters=None) -> SplitText:
    """Split a transcript into words and per-boundary punctuation."""
    words: list[TextWord] = []
    boundaries: list[list[str]] = [[]]
    for position, raw in enumerate(text.split()):
        begin, end = 0, len(raw)
        while begin < end and is_boundary_punct(raw[begin]):
            begin += 1
        while end > begin and is_boundary_punct(raw[end - 1]):
            end -= 1
        if begin == end:
            boundaries[-1].append(raw)
            continue
        if begin:
            boundaries[-1].append(raw[:begin])
        words.append(TextWord(raw=raw, text=raw[begin:end],
                              form=normalize(raw[begin:end], letters),
                              position=position))
        boundaries.append([raw[end:]] if end < len(raw) else [])
    return SplitText(words=words, boundaries=[" ".join(b) for b in boundaries])
