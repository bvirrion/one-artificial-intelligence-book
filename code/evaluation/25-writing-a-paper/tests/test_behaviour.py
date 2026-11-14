"""What ch. 25 relies on, with no training: the number checker on known text, the flat view
of results files, the claim map's tests, and the review model's known limits."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from numcheck import Number, numbers, prints_as, stale  # noqa: E402
from review import two_committees  # noqa: E402


def test_numbers_found_and_skipped():
    tex = "share 0.49, 90\\% of 10,000 sums % 0.42 here\n\\citet{x2023} and \\cref{t:2} at 3.97"
    found = numbers(tex, {})
    assert [(n.text, n.percent, n.line) for n in found] == [
        ("0.49", False, 1), ("90", True, 1), ("10,000", False, 1), ("3.97", False, 2)]


def test_prints_as():
    assert prints_as(0.487, Number("0.49", 1, False))
    assert prints_as(0.9, Number("90", 1, True)) and not prints_as(0.9, Number("90", 1, False))
    assert prints_as(400, Number("400", 1, False)) and not prints_as(399.6, Number("400", 1, False))
    assert not prints_as(True, Number("1", 1, False)) and not prints_as("not", Number("0", 1, False))
    assert prints_as(-1.098, Number("1.098", 1, False))


def test_stale():
    found = numbers("0.49 and 0.81", {"a": 0.487, "b": 0.81, "c": 0.49})
    assert [n.keys for n in found] == [["a", "c"], ["b"]]
    assert [n.text for n in stale(found, {"a": 0.46, "b": 0.79, "c": 0.49})] == ["0.81"]


def test_flat(tmp_path):
    from evidence import flat
    (tmp_path / "x.json").write_text(json.dumps({"a": {"b": [1, 2.5]}, "c": "s"}))
    assert flat(tmp_path) == {"x/a/b/0": 1, "x/a/b/1": 2.5, "x/c": "s"}


def test_claims_on_known_values():
    from claimmap import MAP
    v = {"family/exact/share 90/0": 0.44, "settings/bar": 0.5,
         "family/edit share less line 90/0": 0.52, "settings/margin": 0.15,
         "family/by seed/1": "partly", "family/by seed/2": "partly", "family/by seed/3": "partly",
         "family/width 16 right of 400/0": 0, "family/width 16 right of 10,000/0": 3}
    assert MAP["no clear jump"].test(v) and MAP["not smooth"].test(v)
    assert not MAP["seed decides"].test(v) and MAP["more sums"].test(v)


def test_review_limits():
    assert two_committees(0.001, papers=20_000)["rejected by the other"] < 0.05
    noisy = two_committees(0.999, papers=20_000, rate=0.25)["rejected by the other"]
    assert abs(noisy - 0.75) < 0.03
    sim = two_committees(0.5, papers=20_000)
    assert abs(sim["disagree"] - 2 * 0.227 * sim["rejected by the other"]) < 0.002
