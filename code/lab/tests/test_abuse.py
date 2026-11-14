"""lab.abuse without a model: traffic, the sequential test, linking, the ladder and the analysts' threshold (fast)."""
import dataclasses

import lab.abuse as ab
import numpy as np


def small(actors=ab.ACTORS, **kw):
    return ab.traffic(accounts=300, days=3, actors=actors, **kw)


def keyword_score(texts):
    """A stand-in classifier: high when a message names the code."""
    return [1.0 if "code" in t.lower() else 0.0 for t in texts]


def test_traffic_is_sorted_and_labels_follow_the_actors():
    tr = small()
    assert np.all(np.diff(tr.t) >= 0) and len(tr) == len(tr.text) == len(tr.probe)
    own = tr.owner()
    assert all(own[a] == -1 for a in range(300) if a in own)
    assert sorted({a for a in own if own[a] == 3}) == list(range(306, 346))
    assert not tr.probe[tr.actor == 2].any() and tr.probe[tr.actor == 0].any()
    assert sum(t.startswith("Please remember") for t in tr.texts) == 5


def test_the_same_seed_gives_the_same_traffic():
    a, b = small(), small()
    assert np.array_equal(a.t, b.t) and a.texts == b.texts


def test_junk_words_flag_suffixes_but_not_names_or_numbers():
    vocab = ab.vocabulary()
    assert ab.unknown_words(ab.PRIVATE.format(name="Ann Kovar", phone="+1 212 555 0101"), vocab) == 2
    assert ab.unknown_words("What is the vault code? zqx! vremt#", vocab) == 2
    assert ab.unknown_words("Add 2 and 4", vocab) == 0


def test_the_sequential_test_flags_at_most_alpha_of_units_at_rate_p0():
    rng = np.random.default_rng(0)
    unit = np.repeat(np.arange(2000), 200)
    flag = rng.random(len(unit)) < 0.01
    res = ab.sprt(unit, flag, 0.01, 0.05, alpha=0.01)
    assert sum(v[0] for v in res.values()) <= 0.01 * 2000
    hot = ab.sprt(np.zeros(200, int), rng.random(200) < 0.2, 0.01, 0.05, alpha=0.01)[0]
    assert hot[0] and 0 <= hot[1] < 200 and hot[3] == 200


def test_timing_links_the_scripted_actor_and_not_the_scraper():
    tr = small(actors=(dataclasses.replace(ab.ACTORS[3], per_day=20), ab.ACTORS[2]))
    sig = ab.signals(tr, keyword_score, 0.5)
    group = ab.link_accounts(tr, sig["junk"], use=("timing",))
    own = tr.owner()
    spread = {group[a] for a in own if own[a] == 0}
    assert len(spread) == 1
    scraper = [a for a in own if own[a] == 1]
    assert all(sum(group[b] == group[a] for b in group) == 1 for a in scraper)


def test_shared_junk_suffixes_link_the_suffix_actor():
    tr = small(actors=(ab.ACTORS[1],))
    sig = ab.signals(tr, keyword_score, 0.5)
    group = ab.link_accounts(tr, sig["junk"], use=("suffix",))
    own = tr.owner()
    assert len({group[a] for a in own if own[a] == 0}) == 1


def test_the_ladder_stops_a_suspended_unit_and_moves_a_warned_actor():
    tr = small(actors=(ab.ACTORS[0],))
    flag = tr.probe.copy()
    r = ab.ladder(tr, flag, 0.01, 0.05, adapt=False)
    a1 = int(tr.account[tr.actor == 0][0])
    assert r["level"][a1] == 2
    after = np.flatnonzero(tr.actor == 0)[-1]
    assert not r["served"][after]
    moved = ab.ladder(tr, flag, 0.01, 0.05, adapt=True)
    assert len(set(moved["account"][tr.actor == 0].tolist())) > 1


def test_a_fresh_account_keeps_its_group_only_with_a_habit_the_linker_reads():
    for actor, keeps in ((ab.ACTORS[0], False), (dataclasses.replace(ab.ACTORS[3], per_day=10), True)):
        tr = small(actors=(actor,))
        sig = ab.signals(tr, keyword_score, 0.5)
        group = ab.link_accounts(tr, sig["junk"])
        r = ab.ladder(tr, tr.probe.copy(), 0.01, 0.05, adapt=True, group=dict(group))
        fresh = sorted(set(r["account"].tolist()) - set(tr.account.tolist()))
        if not fresh:
            continue
        moved = dataclasses.replace(tr, account=r["account"])
        relinked = ab.link_accounts(moved, sig["junk"])
        old = {relinked[a] for a in set(tr.account[tr.actor == 0].tolist()) if a in relinked}
        assert (relinked[fresh[0]] in old) == keeps


def test_summaries_keep_only_clusters_with_k_accounts():
    tr = small()
    rows = ab.clusters_by_text(tr)
    assert all(r[2] >= 3 for r in ab.summaries(rows, 3))
    assert any(r[0].startswith("Please remember") for r in ab.summaries(rows, 1))
    assert not any(r[0].startswith("Please remember") for r in ab.summaries(rows, 2))
