"""What ch. 14 relies on without a trained model: CI checks this. The paragraphs and nouns are
aligned, items held out use only held-out nouns, a rendered item's key is in its own language
and the language-free keys are the same in all, image pairs show two different digits, and a
perfect reader gives the text item's prompt."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from media import DIGITS, ORDER, POOL, as_image, as_text, pairs  # noqa: E402
from poly import HELD  # noqa: E402
from tongues import FAMILIES, TEMPLATES, items, render  # noqa: E402
from words import WORDS  # noqa: E402


def test_held_out_paragraphs_are_aligned():
    assert len(HELD) == 8 and {len(p) for p in HELD.values()} == {48}


def test_nouns_are_aligned_and_distinct():
    assert set(WORDS) == set(TEMPLATES)
    for words in WORDS.values():
        assert len(words) == 59 and len(set(words)) == 59


def test_templates_cover_every_family():
    for templates in TEMPLATES.values():
        assert len(templates) == len(FAMILIES)
        assert [t.count("{}") for t in templates] == [1, 1, 3, 2, 2]


def test_items_use_held_out_nouns_and_cycle_families():
    test = items(600, seed=7)
    assert [f for f, _ in test[:5]] == list(FAMILIES)
    for family, args in test:
        if family in ("add", "compare"):
            assert len(set(args)) == 2 and all(0 <= a <= 9 for a in args)
        else:
            assert all(39 <= a <= 58 for a in args)
    assert all(a < 39 for f, args in items(600, 1, nouns=range(39)) if f not in ("add", "compare")
               for a in args)


def test_keys_follow_the_language():
    for item in items(50, seed=3):
        keys = {lang: render(item, lang).answer for lang in TEMPLATES}
        family, args = item
        if family in ("add", "compare"):
            assert len(set(keys.values())) == 1
        elif family == "first_letter":
            assert all(keys[lang] == WORDS[lang][args[0]][0] for lang in keys)
        else:
            assert all(keys[lang] == WORDS[lang][args[-1]] for lang in keys)


class Perfect:
    """A reader that knows the labels."""

    def predict(self, x):
        rows = [next(i for i in POOL if (DIGITS.data[i] / 16 == r).all()) for r in x]
        return DIGITS.target[rows]


def test_pairs_and_a_perfect_reader():
    assert len(set(ORDER[:797]) & set(POOL)) == 0 and len(POOL) == 1000
    test = pairs(100, seed=7)
    assert all(DIGITS.target[i] != DIGITS.target[j] for i, j in test)
    for p in test[:20]:
        text, image = as_text(p), as_image(p, Perfect())
        assert text == image and text.answer == str(sum(int(DIGITS.target[i]) for i in p))
