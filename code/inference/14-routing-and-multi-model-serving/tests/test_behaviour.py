"""What chapter 14's steps claim, on small cases: herding and its cures, the bounded router's limit, the ring, the
pool, the adapters' parity and their two failures, and the real two-worker router on a short trace."""
from pathlib import Path

import pytest
import torch
from lab.servesim import Cost, fleet
from lab.trace import poisson_trace

STEPS = Path(__file__).resolve().parents[1] / "steps"
GPU = Cost(13.4e9 / 2039e9, 13.4e9 / 312e12, 524_288 / 2039e9, 13.4e9 / 156e12)


def load(name, end, **replace) -> dict:
    src = (STEPS / name).read_text(encoding="utf8")
    src = src[:src.index(end)]
    for old, new in replace.items():
        assert old in src
        src = src.replace(old, new)
    ns: dict = {}
    exec(src, ns)
    return ns


@pytest.fixture(scope="module")
def routers():
    return load("s09_consistent_hash.py", "\nd = describe(TRACE)",
                **{"chat_trace(SECONDS, 120, seed=1)": "chat_trace(30, 60, seed=1)"})


def share_of_busiest(records, workers, window=0.5):
    windows = {}
    for r in records:
        counts = windows.setdefault(int(r.arrival / window), [0] * workers)
        counts[r.worker] += 1
    return sum(max(c) / sum(c) for c in windows.values()) / len(windows)


def test_stale_least_loaded_herds_and_two_choices_do_not(routers):
    trace = poisson_trace(100, 10, "chat", "chat", seed=3)
    stale = fleet(trace, routers["LeastLoaded"](0.5), GPU, 16, 32)
    two = fleet(trace, routers["TwoChoices"](0.5), GPU, 16, 32)
    assert share_of_busiest(stale, 16) > 0.6 > 0.25 > share_of_busiest(two, 16)
    reads = []
    router = routers["LeastLoaded"](0.5)
    original = router.seen

    def counted(workers, now):
        before = router.read_at
        out = original(workers, now)
        if router.read_at != before or not reads:
            reads.append(now)
        return out

    router.seen = counted
    fleet(trace[:200], router, GPU, 16, 32)
    assert all(b - a >= 0.5 for a, b in zip(reads[1:], reads[2:], strict=False))


def test_bounded_router_respects_its_bound(routers):
    bounded, seen = routers["Bounded"](1.25), []
    route = bounded.route

    def checked(req, workers, now):
        k = route(req, workers, now)
        mean = sum(w.load for w in workers) / len(workers)
        seen.append(workers[k].load <= 1.25 * mean + 1)
        return k

    bounded.route = checked
    routers["run"](bounded)
    assert seen and all(seen)


def test_unbounded_cache_router_piles_on_few_workers(routers):
    records = routers["run"](routers["CacheAware"]())
    used = {r.worker for r in records}
    assert len(used) <= 3  # one per system prompt


def test_ring_moves_only_the_leaving_workers_keys(routers):
    ring, smaller = routers["Ring"](range(16)), routers["Ring"]([w for w in range(16) if w != 7])
    keys = [f"session {s}" for s in range(5000)]
    moved = [k for k in keys if ring.owner(k) != smaller.owner(k)]
    assert moved and all(ring.owner(k) == 7 for k in moved)
    assert all(smaller.owner(k) != 7 for k in keys)


def test_affinity_keeps_a_session_on_one_worker(routers):
    records = routers["run"](routers["Affinity"]())
    trace = routers["TRACE"]
    by_session = {}
    for r in records:
        by_session.setdefault(trace[r.index].session, set()).add(r.worker)
    assert all(len(w) == 1 for w in by_session.values())


def test_pool_moves_a_worker_only_when_drained():
    ns = load("s11_pool_size.py", "\nprint(f\"two models", **{"SECONDS, TTFT_SLO = 32, 1200": "SECONDS, TTFT_SLO = 32, 300"})
    both = sorted(ns["A"] + ns["B"], key=lambda r: r.t)
    models = [k % 2 for k in range(10)]
    router = ns["Pool"](models)
    records = fleet(both, router, GPU, 10, 32, models=models, swap=10.0)  # raises if a busy worker were switched
    assert router.swaps > 0 and len(records) == len(both)


@pytest.fixture(scope="module")
def adapters():
    return load("s12_adapters.py", "\nalone, plain = {}, {}")


def test_adapter_in_and_out_restores_the_bits(adapters):
    model, head = adapters["model"], adapters["BASE_HEAD"]
    adapters["swap_in"](model, adapters["customers"]["A"])
    assert not torch.equal(model.head.weight, head)
    adapters["swap_out"](model)
    assert torch.equal(model.head.weight, head)


def test_an_adapter_for_another_model_is_refused(adapters):
    from lab.base_model import base_model
    small, _ = base_model("small")
    with pytest.raises(ValueError, match="adapter made for model .*, this worker serves"):
        adapters["swap_in"](adapters["model"], adapters["make_adapter"](small, 4))


def test_a_leaked_adapter_changes_the_next_answer(adapters):
    model, customers, answer = adapters["model"], adapters["customers"], adapters["answer"]
    clean = answer(model, "In 1789")
    adapters["swap_in"](model, customers["A"])
    leaked = answer(model, "In 1789")
    adapters["swap_out"](model)
    assert leaked != clean and answer(model, "In 1789") == clean


def test_real_router_serves_every_request():
    ns = load("s05_real.py", "\nprint(f\"two workers",
              **{"4, 30.0, float(sys.argv[1]) if len(sys.argv) > 1 else 48.0": "4, 3.0, 48.0"})
    for choose in (lambda i, held: i % 2, lambda i, held: held.index(min(held))):
        p50, p90, p99, stall = ns["serve"](choose)
        assert 0 < p50 <= p90 <= p99 and stall >= 0
