"""espeak pronunciations (`nyra_align.espeak`) and `espeak` models.

Needs espeak-ng through phonemizer; skipped without it. The tiny model of
`test_core` is reused with its phones renamed to espeak symbols.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor

import pytest

from test_core import _features, model_dir  # noqa: F401 (fixture)

espeak = pytest.importorskip("nyra_align.espeak")
try:
    ESPEAK_VERSION = espeak.espeak_version()
except Exception:                                    # noqa: BLE001
    pytest.skip("espeak library not available", allow_module_level=True)

LETTERS = "abcdefghijklmnopqrstuvwxyz"
# test_core phone -> espeak phone; FUM stands in for the OOV phone
RENAME = {"AA": "ɑ", "B": "b", "S": "s", "W": "w", "TH": "θ", "FUM": "SPN"}


@pytest.fixture(scope="module")
def espeak_model_dir(model_dir, tmp_path_factory):  # noqa: F811
    """The tiny model as an `espeak` export."""
    d = tmp_path_factory.mktemp("tiny_espeak_model")
    (d / "model.npz").write_bytes((model_dir / "model.npz").read_bytes())
    meta = json.loads((model_dir / "meta.json").read_text())
    for key in ("espeak", "sound_tags"):
        del meta[key]
    meta["format_version"] = 2
    meta["phones"] = {RENAME.get(name, name): pid for name, pid in meta["phones"].items()}
    inventory = [RENAME[name] for name in ("AA", "B", "S", "W", "TH")]
    meta["lexicon"] = {"mode": "espeak", "normalizer": "chars_v1",
                       "unk_word": "<unk>", "unk_phone": "SPN", "rules": espeak.RULES,
                       "language": "en-us", "espeak_version": ESPEAK_VERSION,
                       "letters": list(LETTERS), "inventory": inventory}
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    return d


def _with_lexicon_config(src, dst, **changes):
    dst.mkdir()
    (dst / "model.npz").write_bytes((src / "model.npz").read_bytes())
    meta = json.loads((src / "meta.json").read_text())
    meta["lexicon"].update(changes)
    (dst / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    return dst


def test_only_spellable_words_are_phonemized():
    pronouncer = espeak.Espeak("en-us", LETTERS)
    assert pronouncer.pronounce(["1990", "$10", "50%", "r&d", "3rd", "нет",
                                 "Bob"]) == [None] * 7
    assert pronouncer.pronounce(["ba"]) == [["b", "ɑ"]]


def test_espeak_word_expansions_keep_their_phones_apart():
    pronouncer = espeak.Espeak("en-us", LETTERS)
    assert pronouncer.pronounce(["u.s"]) == [["j", "u", "ɛ", "s"]]


def test_stress_and_length_marks_are_removed():
    pronouncer = espeak.Espeak("en-us", LETTERS)
    for pron in pronouncer.pronounce(["people", "believe", "always", "understanding"]):
        assert pron and not any(mark in phone for phone in pron
                                for mark in "ˈˌːˑ")


def test_phones_outside_the_inventory_reject_the_word():
    pronouncer = espeak.Espeak("en-us", LETTERS, inventory=["s", "w", "ɑ", "b"])
    assert pronouncer.pronounce(["swab", "spa", "swab"]) == [
        ["s", "w", "ɑ", "b"], None, ["s", "w", "ɑ", "b"]]


def test_concurrent_calls_match_serial():
    words = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dogs"] * 4
    serial = espeak.Espeak("en-us", LETTERS).pronounce(words)
    shared = espeak.Espeak("en-us", LETTERS)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda word: shared.pronounce([word])[0], words))
    assert results == serial


def test_espeak_model_tokenizes_and_aligns(espeak_model_dir):
    from nyra_align import Aligner
    al = Aligner(espeak_model_dir, device="cpu")
    toks, skipped = al.tokenize("Ba, swab spa 1990 bob.")
    assert skipped == []
    assert [(t.original, t.word, t.prons) for t in toks] == [
        ("Ba,", "ba", [["b", "ɑ"]]),
        ("swab", "swab", [["s", "w", "ɑ", "b"]]),
        ("spa", "<unk>", [["SPN"]]),
        ("1990", "<unk>", [["SPN"]]),
        ("bob.", "bob", [["b", "ɑ", "b"]])]
    feats, spans = _features(["SIL", "B", "AA", "SIL", "S", "W", "AA", "B", "SIL"])
    res = al.align_features(feats, "ba swab")
    assert [w.word for w in res.words] == ["ba", "swab"]
    assert [p.phone for p in res.words[1].phones] == ["s", "w", "ɑ", "b"]
    assert abs(res.words[0].start - spans[1][1] * 0.01) <= 0.0101
    assert abs(res.words[1].start - spans[4][1] * 0.01) <= 0.0101


def test_model_rules_and_espeak_version_are_checked(espeak_model_dir, tmp_path, caplog):
    from nyra_align import Aligner
    with pytest.raises(ValueError, match="espeak rules"):
        Aligner(_with_lexicon_config(espeak_model_dir, tmp_path / "rules", rules="espeak_v0"),
                device="cpu")
    with caplog.at_level(logging.WARNING, logger="nyra_align.aligner"):
        Aligner(_with_lexicon_config(espeak_model_dir, tmp_path / "version",
                                     espeak_version="0.0"), device="cpu")
    assert "differs from the model's espeak 0.0" in caplog.text


def test_export_check_catches_a_lexicon_espeak_does_not_reproduce():
    from nyra_align.export import _check_espeak_lexicon
    config = {"unk_word": "<unk>", "language": "en-us", "letters": list(LETTERS),
              "inventory": ["s", "w", "ɑ", "b"], "espeak_version": ESPEAK_VERSION}
    lexicon = {"<unk>": [["SPN"]], "swab": [["s", "w", "ɑ", "b"]], "ba": [["b", "ɑ"]]}
    _check_espeak_lexicon(lexicon, config)
    lexicon["ba"] = [["b", "ɑ", "b"]]
    with pytest.raises(ValueError, match="1 of 2 lexicon words"):
        _check_espeak_lexicon(lexicon, config)

