"""lab.quality and lab.langid: features survive empty text, the n-gram score orders text, rules and audits count."""
import math

from lab.langid import LangId, trigrams
from lab.quality import CharNgram, QualityFilter, audit, features, perplexity_score, wilson


def test_features_of_an_empty_document_are_zero():
    f = features("")
    assert f["chars"] == 0 and all(v == 0 for v in f.values())
    f = features("the cat\nthe cat\nsat on the mat")
    assert f["repeated_lines"] == 2 / 3 and 0 < f["stop_words"] < 1


def test_char_ngram_prefers_text_like_its_training():
    model = CharNgram(3).train(["the quick brown fox jumps over the lazy dog. " * 20])
    assert model.bits_per_char("the lazy fox") < model.bits_per_char("qzx vbk wpj")
    assert perplexity_score("", model) == math.inf


def test_quality_filter_gives_its_reason():
    rules = QualityFilter({"chars": (10, None), "digits": (None, 0.1)})
    assert rules.keep("short") == (False, "chars < 10")
    assert rules.keep("12345 67890 and some words") == (False, "digits > 0.1")
    assert rules.keep("plain words and nothing else") == (True, "kept")


def test_wilson_and_audit():
    low, high = wilson(0, 40)
    assert low == 0 and 0.08 < high < 0.09
    report = audit(lambda t: (len(t) > 3, "short"), [("abcd", "a"), ("ab", "a"), ("ab", "b")])
    assert report["a"]["removed"] == 1 and report["a"]["rate"] == 0.5 and report["b"]["rate"] == 1.0


def test_langid_picks_the_language_and_is_sure_of_nonsense():
    model = LangId.train({"en": ["the cat sat on the mat with the hat"] * 5, "fr": ["le chat est sur le tapis"] * 5})
    assert model.predict("the hat")[0] == "en" and model.predict("le chat")[0] == "fr"
    assert trigrams("Ab") == [" ab", "ab "] and model.predict("") == ("en", 0.5)
