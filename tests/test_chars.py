"""Text rules for character-level models (`nyra_align.chars`)."""

from nyra_align.chars import normalize, pronounce, split_text

LETTERS = set("abcdefghijklmnopqrstuvwxyz")


def test_boundary_punctuation_goes_to_the_boundary_it_touches():
    split = split_text('"Well," she said -- you- know... (right)?')
    assert [w.text for w in split.words] == ["Well", "she", "said", "you", "know", "right"]
    assert split.boundaries == ['"', ',"', "", "--", "-", "... (", ")?"]
    assert split.words[0].raw == '"Well,"'
    assert [w.position for w in split.words] == [0, 1, 2, 4, 5, 6]


def test_punctuation_only_and_empty_text():
    assert split_text("").boundaries == [""]
    split = split_text("... hello !")
    assert [w.text for w in split.words] == ["hello"]
    assert split.boundaries == ["...", "!"]


def test_spoken_symbols_apostrophes_and_internal_marks_stay_in_the_word():
    split = split_text("50% 'cause dogs' well-known U.S. R&D")
    assert [w.text for w in split.words] == ["50%", "'cause", "dogs'", "well-known", "U.S", "R&D"]
    assert split.boundaries == ["", "", "", "", "", ".", ""]


def test_normalize():
    assert normalize("Caf\u00e9") == "cafe"
    assert normalize("Don\u2019t") == "don't"
    assert normalize("Stra\u00dfe") == "strasse"
    assert normalize("well\u2011known") == "well-known"


def test_pronounce_drops_silent_marks_and_rejects_unspellable():
    assert pronounce("don't", LETTERS) == list("dont")
    assert pronounce("well-known", LETTERS) == list("wellknown")
    assert pronounce("u.s", LETTERS) == list("us")
    for form in ("50%", "r&d", "3rd", "'", "-", "na\u00efve"):
        assert pronounce(form, LETTERS) is None
    assert pronounce(normalize("na\u00efve"), LETTERS) == list("naive")
