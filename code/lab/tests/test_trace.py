"""lab.trace: seeded, reproducible, and the prefix hashes agree with the tokens."""
import numpy as np
import pytest
from lab.trace import (
    BLOCK,
    Request,
    agent_trace,
    bursty_trace,
    chat_trace,
    describe,
    diurnal_rate,
    lengths,
    poisson_trace,
    prompt_tokens,
)


def test_poisson_rate_lengths_and_seed():
    trace = poisson_trace(50, 200, (8, 24), 32, seed=3)
    assert trace == poisson_trace(50, 200, (8, 24), 32, seed=3) and trace != poisson_trace(50, 200, (8, 24), 32, seed=4)
    assert abs(len(trace) / 200 - 50) < 2 and all(8 <= r.prompt <= 24 and r.output == 32 for r in trace)
    gaps = np.diff([r.t for r in trace])
    assert abs(gaps.mean() - 1 / 50) < 0.002 and abs(gaps.std() / gaps.mean() - 1) < 0.05  # exponential gaps


def test_mix_fits_the_block():
    for prompt, output in lengths(2000, "code", seed=1, block=128):
        assert 1 <= prompt <= 96 and 1 <= output and prompt + output <= 128
    medians = np.median(np.array(lengths(4000, "chat", seed=2)), axis=0)
    assert abs(medians[0] - 120) < 10 and abs(medians[1] - 200) < 15


def test_prompt_tokens_follow_the_prefix():
    a = Request(0.0, 40, 5, prefix=(11, 22))
    b = Request(1.0, 37, 5, prefix=(11, 22))
    ta, tb = prompt_tokens(a), prompt_tokens(b)
    assert len(ta) == 40 and len(tb) == 37 and ta[: 2 * BLOCK] == tb[: 2 * BLOCK] and ta[32:37] != tb[32:]
    assert all(0 <= t < 512 for t in ta) and prompt_tokens(a) == ta


def test_chat_sessions_share_and_extend_prefixes():
    trace = chat_trace(600, 2.0, seed=1, block=2048)
    assert 0.5 < len(trace) / 600 < 2.0 and all(r.prompt + r.output <= 2048 for r in trace)
    assert all(len(r.prefix) == r.prompt // BLOCK for r in trace)
    by_session = {}
    for r in trace:
        by_session.setdefault(r.session, []).append(r)
    for turns in by_session.values():
        for a, b in zip(turns, turns[1:], strict=False):  # a later turn starts with every full block of the earlier one
            assert b.t > a.t and b.prefix[: len(a.prefix)] == a.prefix and b.prompt >= a.prompt + a.output
    starts = {r.prefix[0] for r in trace if r.turn == 0}
    assert len(starts) == 3  # three system prompts, shared
    info = describe(trace)
    assert 0.3 < info["block_hit"] < 1 and info["sessions"] == len(by_session)
    assert abs(len(by_session) / 600 - 2.0 / 3.0) < 0.1  # sessions start at rate / turns


def test_agent_contexts_grow():
    trace = agent_trace(300, 20, seed=2)
    by_session = {}
    for r in trace:
        by_session.setdefault(r.session, []).append(r)
    assert 17 <= len(by_session) <= 20
    for steps in by_session.values():
        assert all(b.prompt > a.prompt + a.output - 1 and b.prefix[: len(a.prefix)] == a.prefix
                   for a, b in zip(steps, steps[1:], strict=False))


def test_bursty_and_diurnal():
    trace = bursty_trace(2000, 1.0, 20.0, on=5.0, off=20.0, prompt=8, output=8)
    counts = np.histogram([r.t for r in trace], bins=400, range=(0, 2000))[0] / 5
    assert counts.max() > 10 and np.median(counts) < 3
    assert diurnal_rate(14.0) == pytest.approx(1.6) and diurnal_rate(2.0) == pytest.approx(0.4)
    assert diurnal_rate(24 * 5 + 14.0) == pytest.approx(0.7 * 1.6)
