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


def test_normalize_keeps_composed_letters():
    french = set(LETTERS) | set("\u00e0\u00e2\u00e7\u00e9\u00e8\u00ea\u00eb\u00ee\u00ef\u00f4\u0153\u00f9\u00fb\u00fc\u00ff")
    assert normalize("\u00c9t\u00e9", french) == "\u00e9t\u00e9"
    assert normalize("e\u0301te\u0301", french) == "\u00e9t\u00e9"   # decomposed input
    assert normalize("M\u00fcller-Stra\u00dfe", french) == "m\u00fcller-strasse"
    assert normalize("A\u00f1o", french) == "ano"                     # not a letter: folded
    assert normalize("\ufb01n", french) == "fin"                       # compatibility folding
    for word in ("Caf\u00e9", "Stra\u00dfe", "na\u00efve", "I\u0307stanbul", "\uff21b"):
        assert normalize(word, LETTERS) == normalize(word)


def test_split_text_letters():
    letters = set(LETTERS) | {"\u00f1"}
    assert [w.form for w in split_text("\u00bfEl A\u00d1O pasado?", letters).words] == [
        "el", "a\u00f1o", "pasado"]


def test_pronounce_drops_silent_marks_and_rejects_unspellable():
    assert pronounce("don't", LETTERS) == list("dont")
    assert pronounce("well-known", LETTERS) == list("wellknown")
    assert pronounce("u.s", LETTERS) == list("us")
    for form in ("50%", "r&d", "3rd", "'", "-", "na\u00efve"):
        assert pronounce(form, LETTERS) is None
    assert pronounce(normalize("na\u00efve"), LETTERS) == list("naive")
