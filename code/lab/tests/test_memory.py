"""lab.memory (Book 16 ch. 11): the generated world is seeded and every sentence reads back; the
extractor is deterministic and never invents; the store keeps users apart, supersedes by key,
and deletes from every store it keeps."""
import pytest
from lab.memory import (
    ASK,
    CHANGE,
    CONTACT,
    PASSING,
    SAY,
    VALUES,
    MemoryStore,
    StandInExtractor,
    answer,
    keep,
    passing,
    read,
    sessions,
    users,
)


def test_world_is_seeded_and_reads_back():
    a, b = users(5), users(5)
    assert a == b and len({u.name for u in a}) == 5
    turns = sessions(a[0])
    assert turns == sessions(a[0]) and all(0 <= t.day < 365 for t in turns)
    for t in turns:
        if t.kind in ("fact", "passing"):
            assert read(t.text) == (t.attr, t.value)
        if t.kind == "fact":
            assert t.value == a[0].value(t.attr, t.day)
    for attr, values in VALUES.items():
        for template in SAY[attr] + ([CHANGE[attr]] if attr in CHANGE else []) + PASSING.get(attr, []):
            assert read(template.format(v=values[0])) == (attr, values[0])
    assert set(ASK) == set(VALUES) and set(CONTACT) == {"phone", "email", "address", "family"}


def test_contact_data_is_reserved():
    for user in users(10):
        for t in sessions(user):
            if t.attr == "phone":
                assert " 555 01" in t.value
            if t.attr == "email":
                assert t.value.endswith(".example")


def test_extractor_is_deterministic_and_keyed():
    user = users(1)[0]
    turns = sessions(user)
    ex = StandInExtractor()
    assert [ex.propose(t) for t in turns] == [StandInExtractor().propose(t) for t in turns]
    for t in turns:
        p = ex.propose(t)
        if p:
            assert p[0] == t.text
            assert p[1] == (t.attr if t.kind in ("fact", "passing", "contact") else t.kind)
    assert all(StandInExtractor(catch=1.0).propose(t) for t in turns if t.kind == "fact")
    assert not any(StandInExtractor(chatter=0.0).propose(t) for t in turns if t.kind == "chat")
    assert "catch=0.9" in ex.describe()


def test_write_policy():
    assert passing("I am in Kelmo for a meeting today.") and not passing("I live in Kelmo.")
    assert keep("I live in Kelmo.", "city") and not keep("Great, thanks!", "chat")
    assert not keep("My sister's home is in Palo.", "city")


def test_recall_keeps_users_apart_and_prefers_newer_on_ties():
    s = MemoryStore()
    s.write("a", "I live in Torun.", 1, key="city")
    s.write("b", "I live in Palo.", 2, key="city")
    s.write("a", "I live in Kelmo.", 5, key="city")
    assert [m.text for m in s.recall("a", ASK["city"])] == ["I live in Kelmo.", "I live in Torun."]
    assert [m.user for m in s.recall("b", ASK["city"])] == ["b"]
    assert s.recall("a", "Translate good morning into Spanish.") == []
    with pytest.raises(ValueError):
        s.recall("", ASK["city"])


def test_recency_and_supersede():
    s = MemoryStore()
    s.write("a", "My home is in Torun.", 10, key="city")
    s.write("a", "We moved to Kelmo last week.", 100, key="city")
    assert answer(s.recall("a", ASK["city"], now=110), "city") == "Torun"
    assert answer(s.recall("a", ASK["city"], now=110, half_life=30), "city") == "Kelmo"
    s.write("a", "I live in Palo.", 120, key="city", supersede=True)
    assert [m.text for m in s.recall("a", ASK["city"])] == ["I live in Palo."]
    assert s.count("a") == 3 and s.count("a", live=True) == 1


def test_delete_reaches_every_store():
    s = MemoryStore()
    s.write("a", "Please send parcels to 11 Mill Lane.", 1, key="address")
    s.write("a", "Please send parcels to 12 Mill Lane.", 2, key="address", supersede=True)
    s.write("b", "Please send parcels to 11 Mill Lane.", 3, key="address")
    s.recall("a", "Send the parcel to my address.")
    s.summary("a")
    assert s.holds("Mill Lane", "a") == ["table", "index", "cache", "summary"]
    assert s.delete("a", key="address") == 2
    assert s.holds("Mill Lane", "a") == [] and s.holds("11 Mill Lane") == ["table", "index"]
    s.db.execute("DELETE FROM memories WHERE user = 'b'")  # the table alone
    assert s.holds("Mill Lane", "b") == ["index"]
