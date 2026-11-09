"""What the chapter claims about lab.rl_infra without training anything: inboxes acknowledge only
what they hold, a full one stops its sender, a put to a silent peer gives up, rewards matched by
position go to the wrong samples, and the simulator agrees with the balance equation when every
time is fixed. Fast enough for CI. Ports 31450-31499."""
import threading
import time

import pytest
from lab import rl_infra as ri
from lab.ddp import PeerLost


def test_an_inbox_holds_what_was_put_in_order():
    inbox = ri.Inbox(31450, cap=0)
    ch = ri.Channel(31450, timeout=5)
    for i in range(5):
        ch.put(("n", i))
    assert [inbox.get(timeout=5)[1] for _ in range(5)] == [0, 1, 2, 3, 4]
    inbox.server.close()


def test_a_full_inbox_stops_its_sender_until_it_is_read():
    inbox = ri.Inbox(31455, cap=1)
    ch = ri.Channel(31455, timeout=0.5)
    ch.put(("a",))
    with pytest.raises(PeerLost):  # no room: the acknowledgement never comes
        ch.put(("b",))
    assert inbox.get(timeout=5) == ("a",)
    assert inbox.get(timeout=5) == ("b",)  # it was waiting on the socket all along
    inbox.server.close()


def test_a_put_with_no_timeout_waits_for_room():
    inbox = ri.Inbox(31460, cap=1)
    ch = ri.Channel(31460, timeout=None)
    ch.put(("a",))
    done = []
    threading.Thread(target=lambda: (ch.put(("b",)), done.append(1)), daemon=True).start()
    time.sleep(0.5)
    assert not done  # blocked: the queue is full
    assert inbox.get(timeout=5) == ("a",)
    time.sleep(0.5)
    assert done == [1]
    inbox.server.close()


def test_rewards_matched_by_position_go_to_the_wrong_samples():
    sids, pairs = [10, 11, 12], [(12, 1.0), (10, 0.0), (11, 0.5)]
    assert ri.match(sids, pairs, "id") == [0.0, 0.5, 1.0]
    assert ri.match(sids, pairs, "position") == [1.0, 0.0, 0.5]
    in_order = [(10, 0.0), (11, 0.5), (12, 1.0)]
    assert ri.match(sids, in_order, "position") == ri.match(sids, in_order, "id")


def test_pack_round_trips_tensors():
    import torch

    x = {"w": torch.arange(6.0).reshape(2, 3)}
    assert torch.equal(ri.unpack(ri.pack(x))["w"], x["w"])


@pytest.mark.parametrize("samplers", [4, 40])
def test_simulator_matches_the_balance_equation_with_fixed_times(samplers):
    s, g, learn, b = 1.0, 0.5, 0.1, 8
    r = ri.simulate(samplers, samplers, lambda rng: s, lambda rng: g, learn, batches_per_update=b,
                    updates=400, max_stale=100)
    batches_per_second = min(samplers / s, samplers / g)
    assert r["learner_busy"] == pytest.approx(min(1.0, batches_per_second * learn / b), abs=0.02)


def test_a_tight_staleness_bound_idles_the_samplers():
    def t(rng):
        return 1.0

    loose = ri.simulate(40, 40, t, t, 0.1, batches_per_update=8, updates=300, max_stale=100)
    tight = ri.simulate(40, 40, t, t, 0.1, batches_per_update=8, updates=300, max_stale=1)
    assert tight["staleness"] < loose["staleness"]
    assert tight["sampler_busy"] < loose["sampler_busy"]
