"""What chapter 1's steps claim, on a STAND-IN model so that CI needs no cached assistant: retrying at once against
a token bucket answers everything after a storm of refusals, backoff ends the storm and loses what the bucket
cannot hold, pacing loses nothing, a pacer too fast loses again, a 400 is not retried, a stalled server without a
timeout holds a request for hours, and a deadline bounds a call at the deadline plus one timeout."""
import io
import runpy
from contextlib import redirect_stdout
from pathlib import Path

import pytest
from lab.llm import APIError, Client, Request, SimClock, StandInBackend

HERE = Path(__file__).resolve().parents[1]


def stand_in():
    def reply(req, rng):
        if sum(len(m["content"]) for m in req.messages) > 300:
            raise APIError(400, "prompt too long")
        return "ok"
    return StandInBackend(reply, {"seed": 0})


@pytest.fixture
def step(monkeypatch):
    monkeypatch.setattr("lab.llm.AssistantBackend", lambda tier="base": stand_in())

    def load(name):
        with redirect_stdout(io.StringIO()):
            return runpy.run_path(str(HERE / "steps" / name), run_name="test")
    return load


def quiet(fn, *a, **k):
    out = io.StringIO()
    with redirect_stdout(out):
        result = fn(*a, **k)
    return result, out.getvalue()


def test_storm_backoff_and_pace(step):
    now, text = quiet(step("s07_retry_now.py")["run"], step("s07_retry_now.py")["wait_after"])
    assert len(now) > 1_000_000 and "answered 1000, lost 0" in text and "last answer 440 s" in text
    s08 = step("s08_backoff.py")
    back, text = quiet(s08["run"], s08["backoff"](3))
    answered = int(text.split("answered ")[1].split(",")[0])
    assert len(back) < len(now) / 100 and 600 <= answered <= 640  # the bucket's capacity, 120 + 2 * 250
    s09 = step("s09_pace.py")
    paced, text = quiet(s09["run"], s09["backoff"](3), pace=120)
    assert paced == [] and "answered 1000, lost 0" in text and "last answer 440 s" in text


def test_mutant_pacer_too_fast_loses(step):
    s09 = step("s09_pace.py")
    refused, text = quiet(s09["run"], s09["backoff"](3), pace=125)
    assert refused and "lost 0" not in text


def test_pacer_never_outruns_its_bucket(step):
    paced = step("s09_pace.py")["paced"]([i / 4 for i in range(400)], 120)
    assert all(b >= a for a, b in zip(paced, paced[1:], strict=False))
    for t in (100.0, 200.0):  # by time t at most 120 + 2t requests sent
        assert sum(x <= t for x in paced) <= 120 + 2 * t + 1


def test_bad_request_is_not_retried():
    too_long = Request([{"role": "user", "content": "x" * 400}], 12)
    client = Client(stand_in(), clock=SimClock())
    with pytest.raises(APIError):
        client.complete(too_long)
    assert client.stats.attempts == 1


def test_naive_loop_dies_early(step):
    with pytest.raises(APIError):
        step("s06_faulty.py")


def test_deadline_bound_and_hang(step):
    s11 = step("s11_deadline.py")
    _, text = quiet(s11["trial"], 3600, None)
    assert float(text.split("max")[1].split()[0]) >= 3 * 3600
    for deadline in (6, 12):
        _, text = quiet(s11["trial"], 5, deadline)
        assert float(text.split("max")[1].split()[0]) <= deadline + 5
