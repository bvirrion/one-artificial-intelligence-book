"""What chapter 1 claims, on an untrained model of the base model's shape: this is what CI checks (no cached BASE there).
Timing tests assert only properties that hold on any machine."""
import importlib.util
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from lab.accounting import flops
from lab.base_model import BASE
from lab.gpt import GPT

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step, cut):
    """The step's definitions: its source up to `cut`, without the line that loads the cached model."""
    src = (STEPS / step).read_text(encoding="utf8").split(cut)[0].replace("model, tok = base_model()", "")
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(step, loader=None))
    exec(src, module.__dict__)
    return module


@pytest.fixture(scope="module")
def untrained():
    torch.manual_seed(0)
    return GPT(BASE).eval()


def test_the_sampler_never_writes_a_chat_token(untrained):
    stream = load("s02_stamps.py", "\nprompt =").stream
    favour = torch.zeros(528)
    favour[515] = 100.0  # make the 'assistant' token the favourite everywhere
    hook = untrained.head.register_forward_hook(lambda module, args, out: out + favour)
    try:
        ids = list(stream(untrained, torch.tensor([[1, 2, 3]]), 20))
        with torch.no_grad():
            favourite = untrained(torch.tensor([[1, 2, 3]]))[0, -1].argmax().item()
    finally:
        hook.remove()
    assert max(ids) < 512
    assert favourite == 515  # the mask is what stopped it


def test_three_numbers_on_a_hand_example():
    m = load("s04_three_numbers.py", "\nfor copies")
    start, stamps = 0.0, [0.30, 0.34, 0.39, 0.43, 0.60]
    assert m.time_to_first_token(start, stamps) == pytest.approx(0.30)
    assert m.inter_token_latencies(stamps) == pytest.approx([0.04, 0.05, 0.04, 0.17])
    assert m.end_to_end(start, stamps) == pytest.approx(0.60)
    assert m.output_throughput(start, stamps) == pytest.approx(5 / 0.6)


def test_report_matches_the_definitions():
    m = load("s13_report.py", "\n\nshow(request_report(0.0")
    r = m.request_report(0.0, [0.5, 0.6, 0.7, 0.8])
    assert (r["tokens"], r["ttft_ms"], r["itl_mean_ms"], r["e2e_ms"], r["output_tokens_per_s"]) == pytest.approx(
        (4, 500, 100, 800, 5))
    assert np.isnan(m.request_report(0.0, [0.2])["itl_mean_ms"])


PRODUCER = textwrap.dedent("""
    import sys, time
    flush = sys.argv[1] == "True"
    print(f"start {time.monotonic()}", flush=flush)
    for i in range(10):
        time.sleep(0.02)
        print(i, flush=flush)
""")


@pytest.mark.parametrize("flush", [False, True])
def test_a_pipe_without_flush_delivers_everything_at_the_end(flush, tmp_path):
    script = tmp_path / "producer.py"
    script.write_text(PRODUCER)
    env = {"PATH": "/usr/bin:/bin"}  # no PYTHONUNBUFFERED: a default Python
    child = subprocess.Popen([sys.executable, str(script), str(flush)], stdout=subprocess.PIPE, text=True, env=env)
    start = float(child.stdout.readline().split()[1])
    arrivals = [time.monotonic() for _ in child.stdout]
    child.wait()
    gaps = np.diff(arrivals)
    if flush:
        assert gaps.mean() > 0.01 and arrivals[0] - start < 0.15
    else:
        assert gaps.max() < 0.01 and arrivals[0] - start > 0.15  # all ten lines arrive together, after the last


def test_two_streams_with_one_mean_and_different_tails():
    steady = np.array([40.0] * 100)
    stalls = np.array(([25.0] * 24 + [400.0]) * 4)
    assert steady.mean() == stalls.mean() == 40.0
    assert np.percentile(stalls, 99) == 400.0 and np.percentile(stalls, 50) == 25.0


def test_a_bootstrap_never_goes_above_the_sample_maximum():
    m = load("s07_percentiles.py", "\n\nrng = np.random")
    rng = np.random.default_rng(0)
    x = rng.lognormal(1.5, 0.5, 50)
    value, low, high = m.percentile_with_interval(x, 99, rng)
    assert high <= x.max() and low <= value <= high


def test_the_block_size_is_a_hard_limit(untrained):
    with torch.no_grad():
        untrained(torch.zeros(1, 128, dtype=torch.long))
        with pytest.raises(IndexError, match="index out of range"):
            untrained(torch.zeros(1, 129, dtype=torch.long))


def test_one_decode_step_is_almost_no_arithmetic():
    assert flops(BASE, 1)["total"] == 1_723_968
    assert flops(BASE, 120)["total"] == 237_035_520


def test_a_long_call_costs_less_per_token_than_a_short_one(untrained):
    """Per token, prefill is cheaper than decode: one call over 120 tokens costs far less than 120 calls over 1."""
    x = torch.zeros(1, 120, dtype=torch.long)

    def best(f, n=5):
        times = []
        for _ in range(n):
            t = time.perf_counter()
            f()
            times.append(time.perf_counter() - t)
        return min(times)

    with torch.no_grad():
        one_long = best(lambda: untrained(x))
        one_short = best(lambda: untrained(x[:, :1]))
    assert one_long < 0.5 * 120 * one_short
