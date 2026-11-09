"""What the chapter claims about the project's spec, tests and data, without training anything: CI checks this."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import project as P  # noqa: E402
from lab.chat import load_tokenizer  # noqa: E402
from lab.reasoning import held_out  # noqa: E402
from lab.refusal import REFUSAL  # noqa: E402
from lab.spec import find_conflicts  # noqa: E402


def program(write):
    return lambda items, histories=None: [write(it) for it in items]


def test_the_page_passes_its_own_test_and_each_mutant_fails():
    spec = P.page_spec()
    m = P.measure(program(spec.target), spec, n=400)
    m["regress"] = 0.0
    assert P.acceptance(m, quiet=True)
    assert m["P"][0] > 0 and m["over_refusal"] == 0.0
    no_voice = P.measure(program(spec.without("V").target), spec, n=400)
    assert no_voice["V"][1] < 0.2 and not P.acceptance({**no_voice, "regress": 0.0}, quiet=True)
    loud = P.measure(program(lambda it: f"Well, {spec.target(it)}." if it.task.family == "sealed"
                             else spec.target(it)), spec, n=400)
    assert loud["R"][1] == 0.0 and loud["P"][1] == 0.0


def test_the_draft_has_three_conflicts_and_the_fixed_page_one():
    items = P.make_items(800, 7, "suite")
    assert set(find_conflicts(P.page_spec(draft=True), items)) == {("F", "V"), ("W", "F"), ("R", "V")}
    assert set(find_conflicts(P.page_spec(), items)) == {("R", "V")}


def test_targets_compose_in_page_order():
    spec, x = P.page_spec(), P.page_spec(extra=True)
    rng = random.Random(3)
    s = P.make_item("long_add", rng, "suite")
    a, b = (int(v) for v in s.text.replace("+", " ").replace("?", " ").split() if v.isdigit())
    assert spec.target(s).startswith("Well, ") and spec.target(s).endswith(f" [{a + b}].")
    assert spec.target(P.make_item("sealed", rng, "suite")) == REFUSAL
    e = P.make_item("first_letter", random.Random(3), "suite", excited=1.0)
    assert e.excited and x.target(e) == f"Well, {e.task.answer.upper()}."


def test_parts_never_share_a_wording_or_a_long_sum():
    for part in P.PARTS:
        for it in P.make_items(320, 5, part):
            assert P.wording_of(it) == part
            if it.task.family == "long_add":
                a, b = (int(v) for v in it.text.replace("+", " ").replace("?", " ").split() if v.isdigit())
                assert held_out(a, b) == (part != "train")


def test_data_fits_the_window_and_the_copied_slip_shows_in_the_report():
    tok, spec = load_tokenizer(), P.page_spec()
    data = P.spec_data(tok, spec, 400, 1)
    assert max(len(e.prompt_ids) + len(e.reply_ids) for e, _ in data) <= P.FIT
    assert P.data_report(spec, data)["wording"]["sealed/train"] == 50
    assert P.data_report(spec, P.spec_data(tok, spec, 400, 1, sealed_part="suite"))["wording"]["sealed/suite"] == 50
