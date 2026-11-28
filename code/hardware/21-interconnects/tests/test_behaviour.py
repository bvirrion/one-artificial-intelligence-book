"""What chapter 21 claims, on small cases: the ping-pong helpers move the bytes both ways
and report sane times, the fit recovers a known line, the two-server network routes inside
over NVLink and across over PCIe and the NIC, and incast slows every sender equally."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from lab.netsim import GB, Flow, simulate  # noqa: E402
from pingpong import shm, tcp  # noqa: E402
from s02_fit import fit  # noqa: E402
from s10_incast import SHARD, star  # noqa: E402
from servers import NIC, NVLINK, PCIE, two_servers  # noqa: E402


def test_transports_run():
    times, calls = tcp([8, 65536], lambda n: 3, warmup=1)
    assert set(times) == {8, 65536} and all(0 < t < 0.1 for t in times.values())
    assert calls[8] == 1.0 and calls[65536] >= 1.0
    times = shm([8, 65536], lambda n: 3, warmup=1)
    assert all(0 < t < 0.1 for t in times.values())


def test_fit_recovers_a_line():
    alpha, beta = fit({n: 5e-6 + n * 1e-10 for n in (8, 512, 32768, 2**21)})
    assert alpha == pytest.approx(5e-6) and beta == pytest.approx(1e-10)


def test_two_servers():
    net = two_servers()
    assert net.route("gpu0A", "gpu5A") == ["gpu0A", "nvswitchA", "gpu5A"]
    assert net.route("gpu2A", "gpu2B") == ["gpu2A", "pcie2A", "nic2A", "leaf", "nic2B", "pcie2B", "gpu2B"]
    assert simulate(net, [Flow("gpu0A", "gpu1A", GB)]).time == pytest.approx(GB / NVLINK)
    assert simulate(net, [Flow("gpu0A", "gpu0B", GB)]).time == pytest.approx(GB / NIC)
    assert NVLINK == 450e9 and PCIE == 64e9 and NIC == 50e9


def test_incast_is_fair_and_linear():
    for n in (1, 3, 16):
        r = simulate(star(n), [Flow(f"h{i}", "r", SHARD) for i in range(n)])
        assert r.time == pytest.approx(n * SHARD / NIC)
        assert len(set(round(t, 12) for t in r.finish.values())) == 1
