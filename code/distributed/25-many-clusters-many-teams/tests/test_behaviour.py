"""The chapter's simulators keep their books, the transfer arithmetic is right, a placement that ignores the copy
loses, the injected delay adds what it should, the package resolver does what its docstring says, and quotas that lend
give the owner its slots back."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import shared  # noqa: E402
import sites  # noqa: E402
import teams  # noqa: E402
from lab.schedsim import Job, greedy, simulate  # noqa: E402


@pytest.mark.parametrize("policy", [sites.stay, sites.follow_free, sites.follow_data])
def test_every_job_runs_once_after_it_arrives_and_no_site_is_overfilled(policy):
    work = sites.jobs(seed=3, n=150)
    placed, _, _ = sites.simulate(work, policy)
    assert sorted(placed) == sorted(j.id for j in work)
    by_id = {j.id: j for j in work}
    events = []
    for jid, (site, start, end) in placed.items():
        assert start >= by_id[jid].arrival and end >= start + by_id[jid].runtime
        assert site in policy(by_id[jid])
        events += [(end, -by_id[jid].size, site), (start, by_id[jid].size, site)]
    held = dict.fromkeys(sites.SLOTS, 0)
    for _, size, site in sorted(events):  # ends before starts at the same time
        held[site] += size
        assert held[site] <= sites.SLOTS[site]


def test_staying_home_is_schedsims_greedy_on_each_site():
    work = sites.jobs(seed=2, n=200)
    placed, hours, dollars = sites.simulate(work, sites.stay)
    assert hours == dollars == 0
    for site in sites.SLOTS:
        mine = [Job(j.id, j.size, j.runtime, arrival=j.arrival) for j in work if j.home == site]
        result = simulate(mine, sites.SLOTS[site], greedy)
        assert all(abs(result.start[j.id] - placed[j.id][1]) < 1e-9 for j in mine)


def test_transfer_arithmetic():
    assert sites.transfer_hours(400) == pytest.approx(400e12 * 8 / 10e9 / 3600)
    assert sites.transfer_hours(400) == pytest.approx(88.89, abs=0.01)
    assert sites.egress_dollars(400) == pytest.approx(8000)
    work = sites.jobs(seed=1, n=100)
    placed, hours, dollars = sites.simulate(work, sites.follow_free)
    away = [j for j in work if placed[j.id][0] != j.home]
    assert hours == pytest.approx(sum(sites.transfer_hours(j.data_tb) for j in away))
    assert dollars == pytest.approx(sum(sites.egress_dollars(j.data_tb) for j in away))
    assert all(placed[j.id][2] - placed[j.id][1] == pytest.approx(j.runtime + sites.transfer_hours(j.data_tb))
               for j in away)


def test_a_placement_that_ignores_the_copy_looks_best_and_loses():
    work = sites.jobs(seed=1)
    free_copy, _, _ = sites.simulate(work, sites.follow_free, transfer=False)
    honest = {p: sites.simulate(work, p)[0] for p in (sites.stay, sites.follow_free, sites.follow_data)}

    def mean_late(placed):
        return sum(sites.late(work, placed)) / len(work)

    assert mean_late(free_copy) < mean_late(honest[sites.follow_data])  # what the dashboard shows
    assert mean_late(honest[sites.follow_free]) > mean_late(honest[sites.stay])  # what it costs
    assert mean_late(honest[sites.follow_data]) < mean_late(honest[sites.stay])


def test_the_resolver_pins_floors_and_follows_dependencies():
    assert shared.resolve(shared.WEEK2, shared.TEAMS["search"]) == {"common": "1.4", "evalkit": "2.0"}
    assert shared.resolve(shared.WEEK2, shared.TEAMS["chat"])["common"] == "1.5"
    assert shared.resolve(shared.WEEK2, shared.TEAMS["code"])["common"] == "1.5"  # through evalkit
    assert shared.resolve(shared.WEEK1, shared.TEAMS["code"])["common"] == "1.4"
    with pytest.raises(ValueError, match="no version of common"):
        shared.resolve({"common": {"1.5": shared.WEEK2["common"]["1.5"]}, "evalkit": shared.WEEK2["evalkit"]},
                       ["common==1.4"])
    before = dict(sys.modules)
    modules = shared.load(shared.WEEK2, {"common": "1.5", "evalkit": "2.0"})
    assert modules["common"].split(list(range(100)))[1] == list(range(95, 100))
    assert "common" not in sys.modules and "evalkit" not in sys.modules and set(before) <= set(sys.modules)


def test_quotas_that_lend_give_the_owner_its_slots_back():
    work = teams.jobs(seed=2, n=400)
    window = max(j.arrival for j in work)
    hard = teams.hard(work, teams.QUOTA)
    lend = simulate(work, teams.SLOTS, teams.borrow(teams.QUOTA), preempt=True, window=window)
    for team in teams.QUOTA:
        waits = [lend.wait(j) for j in work if j.team == team]
        assert sum(waits) / len(waits) <= sum(hard[team][0]) / len(hard[team][0]) + 0.5
    assert lend.stops > 0 and lend.lost < 0.05 * lend.allocated


def test_the_injected_delay_adds_six_crossings_a_step():
    """Timed, with a wide tolerance: the ring all-reduce of four ranks has six rounds, each with a crossing message.
    The delay is large so it dominates: on a loaded runner a sleeping rank frees a core for the others, which hides up
    to a step's compute (about 54 ms a step on GitHub's ubuntu-24.04, where a 20 ms delay measured 82 ms, not 120)."""
    import wan

    delay = 0.1
    base, _ = wan.run(0.0, steps=4)
    slow, _ = wan.run(delay, steps=4)
    assert 6 * delay - max(base, 0.1 * 6 * delay) < slow - base < 1.6 * 6 * delay
