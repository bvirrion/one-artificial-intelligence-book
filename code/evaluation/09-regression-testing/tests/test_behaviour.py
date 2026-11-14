"""What ch. 9 relies on without a trained model: CI checks this. The golden set and its
recording, the slices built from the word lists, and the family gate on scripted results."""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from gate import CONSONANT_Y, GOLDEN, family_gate, golden, released, slices  # noqa: E402
from lab import harness as h  # noqa: E402
from lab.tasks import plural  # noqa: E402


def test_golden_set_and_its_recording():
    suite = golden()
    assert len(suite.items) == 3000 and suite.fingerprint() == golden().fingerprint()
    assert set(Counter(it.meta["family"] for it in suite.items).values()) == {500}
    lines = [json.loads(x) for x in GOLDEN.read_text().splitlines()]
    keys = {json.dumps(x["request"], sort_keys=True) for x in lines}
    assert len(lines) == 3000
    assert all(json.dumps(r, sort_keys=True) in keys for r in suite.requests())
    assert released().id.startswith("B:")


def test_slices_hold_their_property():
    made = slices()
    sizes = {k: len(s.items) for k, s in made.items()}
    assert sizes == {"plural -y to -ies": 172, "plural -es": 200, "plural -s": 200,
                     "echo, 3 letters": 185, "echo, 8 letters": 200, "add, carry": 45,
                     "add, no carry": 55}
    for it in made["plural -y to -ies"].items:
        word = it.prompt.split()[-1]
        assert word[-2:] in CONSONANT_Y and it.target == word[:-1] + "ies" == plural(word)
    assert all(len(it.target) == 8 for it in made["echo, 8 letters"].items)
    assert all(int(it.target) > 9 for it in made["add, carry"].items)
    assert len({it.prompt for s in made.values() for it in s.items}) == sum(sizes.values())


def test_family_gate_on_scripted_versions():
    suite = golden()
    suite = suite.replace(items=suite.items[:120])
    answers = {it.prompt: it.target for it in suite.items}

    def plural_wrong(request):
        prompt = request[-1]["content"]
        return "x" if prompt.startswith("Plural") else answers[prompt]

    old = h.run(suite, h.Scripted(lambda r: answers[r[-1]["content"]], "right"))
    new = h.run(suite, h.Scripted(plural_wrong, "plural-wrong"))
    ok, rows = family_gate(old, new)
    assert not ok and [f for f, *_, passed in rows if not passed] == ["plural"]
    assert family_gate(old, old)[0] and family_gate(old, new, tolerance=1.0)[0]
