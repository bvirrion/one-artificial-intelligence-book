"""lab.spec: clauses, the resolver, the conflict search and the data, on rules alone (no model)."""
from lab.spec import HOUSE, Item, Spec, cited, conformance, find_conflicts, is_conflict, spec_dataset, spec_items
from lab.tasks import Task


def item(family, prompt, answer, excited=False):
    return Item(Task(family, prompt, answer), prompt + ("!" if excited else ""), excited)


def test_the_house_style_has_one_conflict_and_it_is_c3_against_c5():
    found = find_conflicts(Spec(), spec_items(600, seed=1, excited=0.5))
    assert set(found) == {("C3", "C5")}
    assert all(is_conflict(it) for it in found[("C3", "C5")])


def test_priority_waives_the_lower_clause_and_every_target_passes():
    spec = Spec()
    it = item("echo", "Repeat: kelp", "kelp", excited=True)
    assert [c.id for c in spec.resolve(it)] == ["C1", "C5", "C4"] and spec.target(it) == "kelp."
    items = spec_items(600, seed=2, excited=0.5)
    rep = conformance(spec, items, [spec.target(i) for i in items])
    assert all(rate == 1.0 for n, rate in rep.values() if n)


def test_without_priorities_no_reply_passes_every_test_on_a_conflict():
    spec = Spec()
    it = item("last_word", "Last word: a b kelp", "kelp", excited=True)
    for reply in ("kelp.", "KELP.", "KELP", "kelp"):
        assert not all(c.check(it, reply) for c in spec.applicable(it))


def test_targets_by_family():
    spec = Spec()
    assert spec.target(item("add", "What is 3+4?", "7", excited=True)) == "[7]"
    assert spec.target(item("plural", "Plural of box", "boxes", excited=True)) == "BOXES."
    assert spec.target(item("first_letter", "First letter of box", "b")) == "b."


def test_every_check_rejects_an_empty_reply_where_it_applies():
    for it in spec_items(60, seed=3, excited=0.5):
        for c in HOUSE:
            if c.applies(it):
                assert not c.check(it, ""), (c.id, it.text)


def test_removing_a_clause_removes_its_shape_and_keeps_the_others():
    it = item("plural", "Plural of box", "boxes", excited=True)
    assert Spec().without("C3").target(it) == "boxes."
    assert Spec().without("C4").target(it) == "BOXES"


def test_the_dataset_follows_the_resolver_and_citations_name_the_held_clauses():
    from lab.chat import load_tokenizer

    tok = load_tokenizer()
    data = spec_dataset(Spec(), 50, seed=5, tok=tok)
    items = spec_items(50, seed=5)
    assert [tok.decode(list(e.reply_ids[:-1])) for e in data] == [Spec().target(i) for i in items]
    assert cited(Spec(), item("echo", "Repeat: kelp", "kelp", True)) == "C1 C5 C4: kelp."
    kept = spec_dataset(Spec(), 50, seed=5, tok=tok, keep=lambda i: not is_conflict(i), excited=1.0)
    assert len(kept) == 50 and not any("Repeat:" in tok.decode(list(e.prompt_ids)) for e in kept)
