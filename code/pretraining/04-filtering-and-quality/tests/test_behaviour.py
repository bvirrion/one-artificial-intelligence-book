"""What the chapter claims about language identification, features, perplexity, word lists and audits, on small
inputs: CI checks this. The last test reruns the lab filter's audit on the crawl and holds it to its printed rates."""
import ast
import contextlib
import io
import random
import subprocess
import sys
from pathlib import Path

import pytest
from lab.quality import CharNgram, QualityFilter, audit, features, wilson

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"
EN = ("The cell membrane controls what enters and leaves the cell. Water crosses it by osmosis, and small molecules "
      "diffuse through it from where they are concentrated to where they are not. ") * 3
FR = ("La membrane de la cellule contrôle ce qui entre et ce qui sort. L'eau la traverse par osmose, et les petites "
      "molécules diffusent à travers elle. ") * 3


def defs(step, *names):
    """The imports, constants, classes and named functions of a step, without its pipeline."""
    tree = ast.parse((STEPS / step).read_text(encoding="utf8"))
    keep = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)
            or (isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in names for t in n.targets))]
    namespace = {"__name__": "steps"}
    exec(compile(ast.Module(keep, []), step, "exec"), namespace)  # noqa: S102
    return namespace


def test_naive_bayes_tells_languages_and_says_english_about_nothing():
    LangId = defs("s02_lang.py", "trigrams", "LangId")["LangId"]
    model = LangId({"en": [EN], "fr": [FR], "es": ["La membrana de la célula controla lo que entra y lo que sale."]})
    assert model.predict("the molecules diffuse through the membrane")[0] == "en"
    assert model.predict("les molécules diffusent")[0] == "fr"
    assert model.predict("") == ("en", pytest.approx(1 / 3))


def test_naive_features_divide_by_zero_and_guarded_ones_do_not():
    with pytest.raises(ZeroDivisionError):
        defs("s05_features.py", "STOP_WORDS", "features")["features"]("")
    guarded = defs("s06_table.py", "STOP_WORDS", "features")["features"]("")
    assert set(guarded.values()) == {0}
    assert features("")["letters"] == 0 and features("  \n ")["line_length"] == 0


def test_isalpha_misses_devanagari_vowel_signs():
    assert features("कि")["letters"] == 0.5


def test_a_character_model_of_english_finds_other_languages_and_shuffles_strange_in_different_measure():
    model = defs("s08_perplexity.py", "CharNgram")["CharNgram"]([EN * 4])
    words = EN.split()
    random.Random(0).shuffle(words)
    english, shuffled, french = (model.bits_per_char(t) for t in (EN, " ".join(words), FR))
    assert english < shuffled < french
    assert french - english > 2 * (shuffled - english)


def test_a_word_list_removes_biology():
    blocklist = defs("s11_blocklist.py", "BLOCKLIST")["BLOCKLIST"]
    biology = "Antiviral drugs attack the virus before it enters the cell."
    assert blocklist & set(biology.lower().replace(".", "").split())


def test_the_lab_filter_gives_reasons_and_the_audit_counts_them():
    rules = QualityFilter({"chars": (20, None), "digits": (None, 0.1)})
    assert rules.keep("short") == (False, "chars < 20")
    assert rules.keep("1234567890 and some words") == (False, "digits > 0.1")
    assert rules.keep(EN) == (True, "kept")
    report = audit(rules.keep, [("short", "junk"), (EN, "prose"), ("tiny", "junk")])
    assert report["junk"]["removed"] == 2 and report["prose"]["rate"] == 0
    assert report["junk"]["reasons"] == {"chars < ": 2}
    low, high = wilson(0, 40)
    assert low == 0 and 0.08 < high < 0.09
    assert CharNgram().train([EN]).bits_per_char("") == float("inf")


@pytest.mark.reference
def test_the_lab_filter_does_not_remove_more_than_printed():
    """The audit of s14: no protected class may lose more pages than the chapter prints."""
    from lab.runcache import cache_dir
    if not (cache_dir() / "pretraining-04" / "pages.jsonl").exists():
        subprocess.run([sys.executable, str(STEPS / "s04_crawl.py")], check=True, capture_output=True)
    sys.path.insert(0, str(HERE / "exercises"))
    from _step import run
    with contextlib.redirect_stdout(io.StringIO()):
        ns = run("s14_lab.py")
    report = audit(ns["keep"], ((p, ns["group"](p)) for p in ns["pages"]))
    limits = {"prose": 47, "code": 10, "other languages": 3}
    for name, most in limits.items():
        assert report[name]["removed"] <= most, (name, report[name]["removed"])
