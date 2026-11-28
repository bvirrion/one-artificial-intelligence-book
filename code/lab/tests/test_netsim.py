"""lab.netsim: alpha + n beta to the last digit, fair sharing, the textbook max-min example, staggered starts,
latency and overhead paid once, incast, duplex links, routes and equal paths, phases, the refusals, and the max-min
property on random networks."""
import random

import pytest
from lab.netsim import GB, Flow, Network, gbps, max_min_rates, run_phases, simulate


def pair(bw=100.0, latency=0.0, overhead=0.0):
    net = Network()
    net.host("a", overhead=overhead)
    net.host("b")
    net.link("a", "b", bw, latency)
    return net


def test_alpha_plus_n_beta():
    net = pair(gbps(100), 2e-6, 5e-6)
    for n in (0, 1, 10**3, 10**9):
        assert simulate(net, [Flow("a", "b", n)]).time == pytest.approx(7e-6 + n / 12.5e9, rel=1e-15, abs=1e-18)
    assert gbps(8) == 1e9 and GB == 1e9 and net.alpha(["a", "b"]) == pytest.approx(7e-6)


def test_fair_share_and_textbook_example():
    r = simulate(pair(), [Flow("a", "b", 100), Flow("a", "b", 100)])
    assert r.rates[0][1] == {"f0": 50.0, "f1": 50.0} and r.time == 2.0
    rates = max_min_rates(["f1", "f2", "f3"], {"f1": ["L1"], "f2": ["L1", "L2"], "f3": ["L2"]},
                          {"L1": 1.0, "L2": 2.0})
    assert rates == {"f1": 0.5, "f2": 0.5, "f3": 1.5}


def test_staggered_start_and_link_bytes():
    r = simulate(pair(), [Flow("a", "b", 100, name="early"), Flow("a", "b", 50, start=0.5, name="late")])
    # early alone for 0.5 s (50 bytes), then 50/s each: late's 50 bytes and early's 50 both end at 1.5 s
    assert r.finish == pytest.approx({"early": 1.5, "late": 1.5})
    assert [t for t, _ in r.rates] == [0.0, 0.5] and r.link_bytes == {("a", "b"): 150.0}


def test_latency_once_and_switch_path():
    net = Network()
    for h in ("a", "b"):
        net.host(h)
    net.switch("s")
    net.link("a", "s", 200.0, 1.0)
    net.link("s", "b", 100.0, 2.0)
    r = simulate(net, [Flow("a", "b", 100)])
    assert r.time == 4.0 and r.paths["f0"] == ["a", "s", "b"] and net.bottleneck(["a", "s", "b"]).bandwidth == 100


def test_incast_and_duplex():
    net = Network()
    net.switch("s")
    net.host("r")
    net.link("s", "r", 100.0)
    for i in range(8):
        net.host(f"h{i}")
        net.link(f"h{i}", "s", 100.0)
    assert simulate(net, [Flow(f"h{i}", "r", 100) for i in range(8)]).time == pytest.approx(8.0)
    assert simulate(pair(), [Flow("a", "b", 100), Flow("b", "a", 100)]).time == 1.0
    one_way = Network()
    for h in ("a", "b"):
        one_way.host(h)
    one_way.link("a", "b", 100.0, duplex=False)
    with pytest.raises(ValueError, match="no path"):
        one_way.route("b", "a")


def test_routes_ties_and_equal_paths():
    net = Network()
    for h in ("a", "b"):
        net.host(h)
    for s in ("left", "right", "far"):
        net.switch(s)
    for s in ("left", "right"):
        net.link("a", s, 10.0)
        net.link(s, "b", 10.0)
    net.link("a", "far", 10.0)
    assert net.route("a", "b") == ["a", "left", "b"]
    assert net.shortest_paths("a", "b") == [["a", "left", "b"], ["a", "right", "b"]]
    flows = [Flow("a", "b", 10, path=p) for p in net.shortest_paths("a", "b")]
    assert simulate(net, flows).time == 1.0 and simulate(net, [Flow("a", "b", 10)] * 2).time == 2.0


def test_hosts_do_not_forward():
    net = Network()
    for h in ("a", "m", "b"):
        net.host(h)
    net.link("a", "m", 1.0)
    net.link("m", "b", 1.0)
    with pytest.raises(ValueError, match="no path"):
        net.route("a", "b")


def test_phases():
    total, results = run_phases(pair(), [[Flow("a", "b", 100)], [Flow("a", "b", 50), Flow("b", "a", 50)]])
    assert total == 1.5 and results[1].finish == pytest.approx({"f0": 1.5, "f1": 1.5})


def test_refusals():
    net = pair()
    with pytest.raises(ValueError, match="exists"):
        net.host("a")
    with pytest.raises(ValueError, match="exists"):
        net.link("a", "b", 1.0)
    with pytest.raises(ValueError, match="unknown"):
        net.link("a", "z", 1.0)
    with pytest.raises(ValueError, match="unique"):
        simulate(net, [Flow("a", "b", 1, name="x"), Flow("a", "b", 1, name="x")])
    with pytest.raises(ValueError, match="no link"):
        simulate(net, [Flow("a", "b", 1, path=("a", "z", "b"))])


def test_max_min_property_on_random_networks():
    rng = random.Random(0)
    for _ in range(200):
        links = {f"L{i}": rng.choice([1.0, 2.0, 5.0, 10.0]) for i in range(rng.randint(1, 6))}
        flows = [f"f{i}" for i in range(rng.randint(1, 8))]
        links_of = {f: rng.sample(sorted(links), rng.randint(1, len(links))) for f in flows}
        rates = max_min_rates(flows, links_of, links)
        load = {k: sum(rates[f] for f in flows if k in links_of[f]) for k in links}
        assert all(load[k] <= c * (1 + 1e-12) for k, c in links.items())
        for f in flows:                             # a saturated link on which f's rate is the largest
            assert any(load[k] >= links[k] * (1 - 1e-12)
                       and rates[f] >= max(rates[g] for g in flows if k in links_of[g]) * (1 - 1e-12)
                       for k in links_of[f])
