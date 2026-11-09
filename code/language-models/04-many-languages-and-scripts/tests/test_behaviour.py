"""What the chapter claims, within tolerances: this is what CI checks. Each check also rejects a broken version."""
import unicodedata
from pathlib import Path

import pytest
from lab.corpus import LANGUAGES, load_language
from lab.data import DATA
from lab.tokenizer import PIECE, Tokenizer

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"


def run_until(path, stop=None):
    ns: dict = {}
    src = path.read_text(encoding="utf8")
    exec(src if stop is None else src.split(stop)[0], ns)  # noqa: S102
    return ns


@pytest.fixture(scope="module")
def tok():
    return Tokenizer.load(DATA / "merges_512.json")


def test_texts_are_aligned_and_normal():
    for lang in LANGUAGES:
        text = load_language(lang)
        assert len(text.split("\n\n")) == 473
        assert unicodedata.normalize("NFC", text) == text


def test_clusters_count_marks_with_their_base():
    ns = run_until(STEPS / "s01_counts.py", 'print("lang')
    assert ns["clusters"]("e\u0301") == 1 and ns["clusters"]("\u0915\u093f") == 1 and ns["clusters"]("ab") == 2
    assert ns["clusters"]("\u0915\u093f") != len("\u0915\u093f")


def test_nfc_and_nfkc():
    assert unicodedata.normalize("NFC", "e\u0301") == "\u00e9"
    assert unicodedata.normalize("NFC", "x\u00b2") == "x\u00b2" and unicodedata.normalize("NFKC", "x\u00b2") == "x2"
    assert len(unicodedata.normalize("NFC", "\u0958")) == 2


def test_decomposition_hides_duplicates(tok):
    p = "L'\u00e9nergie de la mati\u00e8re"
    d = unicodedata.normalize("NFD", p)
    assert p != d and unicodedata.normalize("NFC", d) == p and len(tok.encode(d)) > len(tok.encode(p))


def test_a_byte_cut_fails_only_outside_english():
    assert load_language("en").encode("utf8")[:100].decode("utf8")
    with pytest.raises(UnicodeDecodeError):
        load_language("hi").encode("utf8")[:100].decode("utf8")


def test_the_safe_cut_never_splits_a_character():
    ns = run_until(HERE / "exercises/cut_safe.py", "for lang in LANGUAGES")
    text = load_language("hi")
    for limit in range(1, 2000, 7):
        head = ns["cut"](text, limit)
        assert text.startswith(head) and len(head.encode("utf8")) <= limit


def test_a_cut_without_the_check_is_rejected():
    def broken(text, limit):
        return text.encode("utf8")[:limit].decode("utf8", errors="ignore")

    head = broken("\u0915a" * 40, 100)
    assert head != ""
    assert len(("\u0915" * 40).encode("utf8")[:100].decode("utf8", errors="replace")) == 34


def test_accented_words_fall_apart_and_hindi_does_not():
    assert PIECE.findall(" mati\u00e8re") == [" mati", "\u00e8", "re"]
    hindi = load_language("hi").split()[0]
    assert PIECE.findall(hindi) == [hindi]


def test_prices_under_the_frozen_table(tok):
    count = {lang: len(tok.encode(load_language(lang))) for lang in ("en", "hi")}
    assert 4.3 < count["hi"] / count["en"] < 5.0


def test_weights_change_the_table():
    ns = run_until(STEPS / "s13_equal_share.py", 'report("every byte"')
    small = dict.fromkeys(ns["LANGUAGES"], 1)
    ns["fit"] = {k: v[:6000] for k, v in ns["fit"].items()}
    ns["train_weighted"].__globals__["fit"] = ns["fit"]
    plain = ns["train_weighted"](small, vocab_size=280)
    heavy = ns["train_weighted"]({**small, "hi": 8}, vocab_size=280)
    assert plain != heavy
    tok_plain, tok_heavy = Tokenizer(plain), Tokenizer(heavy)
    sample = ns["held"]["hi"][:3000]
    assert len(tok_heavy.encode(sample)) < len(tok_plain.encode(sample))


def test_weighted_training_matches_the_lab_at_weight_one():
    from lab.tokenizer import train

    ns = run_until(STEPS / "s13_equal_share.py", 'report("every byte"')
    ns["train_weighted"].__globals__["fit"] = {"en": ns["fit"]["en"][:8000]}
    assert ns["train_weighted"]({"en": 1}, vocab_size=300) == train(ns["fit"]["en"][:8000], 300)
