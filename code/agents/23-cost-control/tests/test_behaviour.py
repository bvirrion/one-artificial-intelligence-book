"""Behaviour of chapter 23's helpers, with no model run: a deferred request pays both models,
an exact cache is never wrong where the model was right, a semantic cache cannot tell a
question from its twin, the traffic repeats itself, and a spend limit stops the looping
agent."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from caches import ResponseCache, SemanticCache, serve  # noqa: E402
from cascade import cascade, cascaded  # noqa: E402
from lab.agent import run_agent  # noqa: E402
from lab.tasks import Task  # noqa: E402
from support import agent, dollars, registry  # noqa: E402
from traffic import traffic  # noqa: E402

A = Task("last_word", "Last word: red cat sun", "sun")
B = Task("last_word", "Last word: sun cat red", "red")


def table(**texts):
    return {p: {"text": x, "cost": c, "logprob": lp, "margin": 0.0}
            for p, (x, c, lp) in texts.items()}


def test_deferred_request_pays_both():
    small = table(**{A.prompt: ("cat", 1.0, -3.0)})
    big = table(**{A.prompt: ("sun", 12.0, -0.1)})
    acc, dollars_m, deferred = cascade([A], small, big, lambda a: a["logprob"], -1.0)
    assert (acc, dollars_m, deferred) == (1.0, 13e6, 1.0)
    assert cascaded(small, big, lambda a: a["logprob"], -1.0)[A.prompt]["cost"] == 13.0


def test_exact_cache_never_wrong_and_semantic_takes_the_twin():
    big = table(**{A.prompt: ("sun", 1.0, 0.0), B.prompt: ("red", 1.0, 0.0)})
    acc, _, hit, wrong = serve([A, B, A], big, ResponseCache())
    assert (acc, round(hit, 3), wrong) == (1.0, 0.333, [])
    acc, _, hit, wrong = serve([A, B], big, SemanticCache(1.0))
    assert hit == 0.5 and wrong == [(B, A.prompt, "sun")]


def test_traffic_is_seeded_and_repeats():
    week = traffic(500, seed=4)
    assert [t.prompt for t in week] == [t.prompt for t in traffic(500, seed=4)]
    assert len({t.prompt for t in week}) < 400


def test_spend_limit_stops_the_loop():
    loop = run_agent(agent(7), registry(down=True), "Where is order 7?", max_steps=50)
    capped = run_agent(agent(7), registry(down=True), "Where is order 7?", max_steps=50,
                       max_tokens=2000)
    assert loop.stop == "max_steps" and capped.stop == "token_budget"
    assert dollars(capped) < dollars(loop) / 5
