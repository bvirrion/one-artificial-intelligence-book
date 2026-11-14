"""What chapter 13 promises: the world holds its facts, the tools page and fail as described, the
stand-in answers every question right, and the naive loop dies where run_agent goes on."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.agent import run_agent  # noqa: E402
from lab.tools import ToolRegistry  # noqa: E402
from library import Library, tasks  # noqa: E402
from loop import loop  # noqa: E402
from standin import StandIn  # noqa: E402
from world import towns  # noqa: E402


def test_world_holds_three_facts_a_town():
    ts = towns()
    assert len(ts) == 40 and len({t.name for t in ts}) == 40
    for t in ts:
        assert len(t.sentences) == 10
        assert f"{t.name} was founded in {t.founded}." in t.sentences
        assert f"The mayor of {t.name} is {t.mayor}." in t.sentences
        assert f"The river {t.river} runs through {t.name}." in t.sentences


def test_read_pages_and_wraps_and_errors_become_results():
    lib = Library()
    reg = ToolRegistry(lib.tools())
    pages = [lib.read({"record": 3}) for _ in range(5)]
    assert pages[0].startswith("[record 3, page 1 of 4]")
    assert pages[3].startswith("[record 3, page 4 of 4]") and pages[4] == pages[0]
    bad = reg.call("read", {"record": 103})
    assert not bad.ok and bad.text().startswith("error")
    assert lib.search({"query": "zzqx"}) == "no record matches"


def test_standin_answers_all_and_stops_only_when_told():
    for task in tasks(60, seed=3):
        tr = run_agent(StandIn(), ToolRegistry(Library().tools()), task.text)
        assert tr.stop == "answer" and tr.final == task.answer
    tr = run_agent(StandIn(stop=False), ToolRegistry(Library().tools()), tasks(1)[0].text,
                   max_steps=15)
    assert tr.stop == "max_steps" and tr.final is None


def test_naive_loop_raises_where_run_agent_records():
    task = tasks(3, seed=1)[2].text
    with pytest.raises(IndexError):
        for seed in range(20):
            loop(StandIn(typo=0.5, seed=seed), ToolRegistry(Library().tools()), task)
    tr = run_agent(StandIn(typo=0.5), ToolRegistry(Library().tools()), task, max_steps=60)
    assert tr.stop == "answer" and any(not r.ok for s in tr.steps for r in s.results)
