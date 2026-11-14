"""Chapter 19's machinery: the tools, the stand-ins' plans and budgets, the clock's order, and
the lost update it reproduces."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.agent import run_agent  # noqa: E402
from lead import Lead, ask  # noqa: E402
from researcher import Researcher  # noqa: E402
from team import SYSTEM, make_web, questions, tools  # noqa: E402

WEB = make_web()
Q = questions(WEB, 1)[0]


def test_search_pages():
    r = tools(WEB)
    one = r.call("search_web", {"query": "Unfen Textiles founded"}).text().splitlines()
    two = r.call("search_web", {"query": "Unfen Textiles founded", "page": 2}).text().splitlines()
    assert len(one) == len(two) == 3 and not set(one) & set(two)
    assert [h.url for h in WEB.search("Unfen Textiles founded", 6)] == [
        line.split(" | ")[0] for line in one + two]


def test_plan():
    companies = list(Q.companies)
    same, pages = Lead(n=8).plan(companies), Lead(n=8, split="pages").plan(companies)
    assert same[:4] == same[4:] and len(set(same)) == 4
    assert all("results page 2" in t for t in pages[4:]) and len(set(pages)) == 8
    assert Lead(n=2).plan(companies)[0].count("; ") == 1  # two companies a subagent


def test_budget():
    tr = run_agent(Researcher(steps=10), tools(WEB), Q.text, system=SYSTEM, max_steps=10)
    assert tr.stop == "answer" and len(tr.steps) == 10 and tr.final.count("unknown") == 2


def test_clock_is_reproducible_and_loses_updates():
    runs = [ask(WEB, Q, Lead(notes="write"), parallel=True) for _ in range(2)]
    assert runs[0][1].log == runs[1][1].log and runs[0][0].final == runs[1][0].final
    log = sorted(runs[0][1].log)
    reads = [t for t, _, tool in log if tool == "read_notes"]
    writes = [t for t, _, tool in log if tool == "write_notes"]
    assert max(reads) < min(writes)  # all four read before anyone wrote
    assert runs[0][0].final.count("unknown") == 3


def test_append_keeps_every_line():
    tr, crew, tokens, time = ask(WEB, Q, Lead(notes="append"), parallel=True)
    assert len(tr.messages[-2]["content"].splitlines()) == 4 and tr.final == Q.answer
