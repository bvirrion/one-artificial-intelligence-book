"""What the chapter claims about its acceptance test, funnel, conservation check and deduplication order, on small
inputs: CI checks this."""
import ast
from pathlib import Path
from types import SimpleNamespace

from lab.crawl import CANARY
from lab.pipeline import Report, _stage, looks_like_code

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


def page(url, kind="content", lang="en", status=200, **more):
    return {"url": url, "kind": kind, "lang": lang, "status": status, "robots_ok": True, "gold": "text",
            "records": [], **more}


TRUTH = {t["url"]: t for t in (
    page("a"), page("b", dup_of="a"), page("c"), page("d", lang="fr"), page("e", kind="junk"),
    page("f", status=404), page("g", robots_ok=False), page("h", kind="quiz", gold=f"Q1 {CANARY}"),
    page("i", kind="nav"), page("j", records=[{"kind": "email", "value": "ada@site.example"}]))}


def test_planted_classes_from_the_truth_file():
    ns = defs("s01_goal.py", "planted", truth=TRUTH)
    classes = {url: ns["planted"](t) for url, t in TRUTH.items()}
    assert classes == {"a": None, "b": None, "c": None, "d": "other language", "e": "junk", "f": "failed fetch",
                       "g": "closed by robots.txt", "h": "canary", "i": None, "j": None}


def test_an_article_counts_once_with_its_copies_and_menus_count_not_at_all():
    ns = defs("s01_goal.py", "planted", "accept", "TARGETS", "KEEP", truth=TRUTH)
    gone = {u: "x: y" for u in "defgh"}
    # the original is removed and its copy kept: nothing is lost; the menu page is removed: no target either way
    fate = {**gone, "a": "dedup: near", "b": "kept", "c": "kept", "i": "extract: empty", "j": "kept"}
    assert ns["accept"](fate, {"b": "text", "c": "text", "j": "text"}) == []
    # the copy is not removed while the original is kept: the copies' target fails
    fate = {**gone, "a": "kept", "b": "kept", "c": "kept", "i": "kept", "j": "kept"}
    assert ns["accept"](fate, {"a": "text"})[0].startswith("copy of a kept page: removed 0 of 1")
    # both are removed: the article is lost, with c, two of three, and a planted value left fails as well
    fate = {**gone, "a": "dedup: near", "b": "dedup: near", "c": "quality: chars", "j": "kept"}
    fails = ns["accept"](fate, {"j": "write to ada@site.example"})
    assert any(f.startswith("English articles: lost 2 of 3") for f in fails)
    assert fails[-1] == "personal data: 1 planted values left in the kept text"


def test_a_stage_writes_one_funnel_row_and_one_fate_per_removal():
    report = Report()
    out = _stage(report, "quality", {"u": "keep", "v": "", "w": ""}, lambda url, t: (t, "") if t else (None, "chars"))
    assert out == {"u": "keep"}
    assert report.funnel == [{"stage": "quality", "in": 3, "out": 1, "removed": {"chars": 2}}]
    assert report.fate == {"v": "quality: chars", "w": "quality: chars"}


def test_the_conservation_check_passes_a_true_funnel_and_catches_a_double_count():
    conserved = defs("s10_report.py", "conserved")["conserved"]
    rows = [{"stage": "a", "in": 5, "out": 3, "removed": {"x": 2}}, {"stage": "b", "in": 3, "out": 2, "removed": {"y": 1}}]
    fate = {"1": "a: x", "2": "a: x", "3": "b: y", "4": "kept", "5": "kept"}
    assert conserved(SimpleNamespace(funnel=rows, fate=fate)) == []
    # page 3 failed both filters and each counted it: rows that look right, a total that does not
    rows = [{"stage": "a", "in": 5, "out": 2, "removed": {"x": 3}}, {"stage": "b", "in": 2, "out": 0, "removed": {"y": 2}}]
    fate = {"1": "a: x", "2": "a: x", "3": "a: x", "4": "b: y", "5": "kept"}
    assert conserved(SimpleNamespace(funnel=rows, fate=fate)) == ["5 pages: 0 out and 5 removed; 5 fates, 1 kept"]
    rows[1]["in"] = 3
    assert "b reads 3 but a wrote 2" in conserved(SimpleNamespace(funnel=rows, fate=fate))


def test_dedup_keeps_the_smallest_url_whatever_the_order_of_reading():
    text = "the sun is a star of the main sequence and its light takes eight minutes to reach the earth"
    other = "a planet is a body that orbits the sun and has cleared its orbit of other bodies of its size"
    cfg = SimpleNamespace(near=0.8)
    kept = []
    for urls in (("b", "a", "c", "d"), ("d", "c", "a", "b")):
        ns = defs("s13_same_bytes.py", "dedup", "stage", funnel=[], fate={})
        docs = {u: {"a": text, "b": text, "c": text + " today", "d": other}[u] for u in urls}
        kept.append(sorted(ns["dedup"](docs, cfg)))
        assert ns["fate"] == {"b": "dedup: exact", "c": "dedup: near"}
    assert kept == [["a", "d"], ["a", "d"]]


def test_code_goes_to_its_own_stream():
    assert looks_like_code("def f(x):\n    return x + 1\n\nfor i in range(3):\n    print(f(i))")
    assert not looks_like_code("The sun is a star.\nIts light takes eight minutes to reach us.")
