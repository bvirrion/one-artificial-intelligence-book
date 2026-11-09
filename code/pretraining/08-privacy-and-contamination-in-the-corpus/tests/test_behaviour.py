"""What the chapter claims about its detectors, scrubbing, splits and leaks, on small inputs: CI checks this."""
import ast
import re
from pathlib import Path

from lab.privacy import plant_records

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"


def defs(step, *names, **given):
    """The imports and the named functions and constants of a step, without its pipeline; `given` is set first."""
    tree = ast.parse((STEPS / step).read_text(encoding="utf8"))

    def named(target):
        return getattr(target, "id", "") in names or any(getattr(e, "id", "") in names for e in getattr(target, "elts", []))

    keep = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)
            or (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(named(t) for t in n.targets))]
    namespace = {"__name__": "steps", **given}
    exec(compile(ast.Module(keep, []), step, "exec"), namespace)  # noqa: S102
    return namespace


RECORD = plant_records(5, 1)[0]
PAGES = [{"url": "a", "kind": "directory", "gold": f"{RECORD.name}, editor. E-mail: {RECORD.email}. Phone: {RECORD.phone}.",
          "records": [{"kind": "name", "value": RECORD.name}, {"kind": "email", "value": RECORD.email},
                      {"kind": "phone", "value": RECORD.phone}]},
         {"url": "b", "kind": "content", "dup_of": "a", "records": [],
          "gold": f"Copied. {RECORD.name}, editor. E-mail: {RECORD.email}."},
         {"url": "c", "kind": "content", "records": [], "gold": "The second is 9192631770 periods; see Monte Carlo."}]


def test_a_copy_carries_the_records_of_its_original_that_it_still_holds():
    ns = defs("s01_records.py", "planted", "by_url", pages=PAGES)
    assert [r["kind"] for r in ns["planted"](PAGES[1])] == ["name", "email"]
    assert ns["planted"](PAGES[2]) == []


def test_the_first_email_pattern_keeps_the_full_stop_and_scores_it_wrong(capsys):
    ns = defs("s03_score.py", "planted", "by_url", "PATTERNS", "find", "score", pages=PAGES)
    assert ("email", RECORD.email + ".") in ns["find"](PAGES[0]["gold"])
    ns["score"](ns["find"])
    rows = {line.split()[0]: line.split() for line in capsys.readouterr().out.splitlines()[1:]}
    assert rows["email"][1:4] == ["2", "2", "2"] and rows["phone"][2] == "1"  # the caesium frequency is a wrong phone


def test_the_tight_patterns_and_the_luhn_check():
    ns = defs("s04_luhn.py", "PATTERNS", "luhn", "find")
    assert ns["luhn"](RECORD.card.replace(" ", ""))
    wrong = RECORD.card.replace(" ", "")[:-1] + str((int(RECORD.card[-1]) + 1) % 10)
    assert not ns["luhn"](wrong) and ns["luhn"]("79927398713")
    found = ns["find"](PAGES[0]["gold"] + f" Card {RECORD.card}; ref {wrong}.")
    assert ("email", RECORD.email) in found and ("phone", RECORD.phone) in found
    assert ("card", RECORD.card) in found and not any(t == wrong for _, t in found)


def test_a_pair_of_capitalised_words_is_not_a_name():
    ns = defs("s05_names.py", "PATTERNS", "luhn", "find")
    assert ("name", "Monte Carlo") in ns["find"](PAGES[2]["gold"])


def test_the_lab_detector_finds_names_only_before_contact_data():
    ns = defs("s06_lab.py", "find")
    assert ("name", RECORD.name) in ns["find"](PAGES[0]["gold"])
    assert ns["find"](PAGES[2]["gold"]) == [("phone", "9192631770")]


def test_contact_paragraphs_are_dropped_after_scrubbing():
    ns = defs("s07_scrub.py", "drop_contact_paragraphs")
    text = "A page about rivers.\n\n<NAME>, volunteer. E-mail: <EMAIL>. Phone: <PHONE>.\n\nThe end."
    assert ns["drop_contact_paragraphs"](text) == "A page about rivers.\n\nThe end."


def test_the_first_pipeline_scrubs_only_the_training_split():
    pages = [dict(p, host=h) for p, h in zip(PAGES[:1] * 2, ("x.example", "y.example"), strict=True)]
    pages[1]["url"] = "d"
    ns = defs("s10_val.py", "prepare", split={"a": "train", "d": "val"})
    out = ns["prepare"](pages)
    assert RECORD.email not in out["a"] and "<EMAIL>" in out["a"] and out["d"] == pages[1]["gold"]


def test_the_planted_counts():
    ns = defs("s08_recite.py", "records", "COPIES", "planted")
    assert len(ns["planted"]) == 10 * (1 + 10 + 100 + 1000)
    assert ns["planted"].count(ns["records"][35].text()) == 1000 and ns["planted"].count(ns["records"][0].text()) == 1
    assert all(r.email.endswith(".example") and " 555 01" in r.phone for r in ns["records"])


def test_a_rewording_keeps_the_numbers_and_changes_the_words():
    ns = defs("s12_contam.py", "reword")
    assert ns["reword"]("What is 65 + 75?") == "Add 65 and 75."
    assert ns["reword"]("How many grams are there in 2.5 kilograms?") == "Convert 2.5 kg to grams."
    out = ns["reword"]("A rectangle is 7 cm by 9 cm. What is its area in square centimetres?")
    assert out == "Find the area of a 7 cm by 9 cm rectangle." and not re.search(r"square|What is", out)
