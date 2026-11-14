"""lab.harness: graders grade, fingerprints cover the whole eval, the cache never serves another model's replies, and
compare refuses what it cannot pair."""
import json

import pytest
import torch
from lab import harness as h
from lab.gpt import GPT, GPTConfig
from lab.tasks import make_tasks


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_CACHE", str(tmp_path / "cache"))
    return tmp_path


def item(target, **meta):
    return h.Item("x", "q", target, meta)


def test_graders():
    assert h.exact().grade(item("cats"), " cats ").passed and not h.exact().grade(item("cats"), "Cats").passed
    assert h.exact().grade(item(["7", "seven"]), "seven").passed
    assert h.normalised().grade(item("The Cat."), "cat").passed
    assert h.contains().grade(item("cat"), "It is a cat, yes").passed
    assert not h.contains().grade(item("cat"), "category").passed
    g = h.token_f1(0.5).grade(item("red big dog"), "big dog")
    assert g.score == pytest.approx(0.8) and g.passed
    assert h.regex_extract(r"answer: (\w+)").grade(item("9"), "so answer: 9 ok").passed
    assert h.regex_extract(r"answer: (\w+)").grade(item("9"), "9").detail == "no match"
    assert h.first_line().grade(item("9"), "9\nbecause").passed and not h.exact().grade(item("9"), "9\nb").passed
    assert h.numeric(0.01).grade(item("3.14"), "about 3.141").passed
    j = h.json_fields(["a", "b"]).grade(h.Item("x", "q", {"a": 1, "b": 2}), '{"a": 1, "b": 3}')
    assert j.score == 0.5 and not j.passed
    assert h.json_fields(["a"]).grade(item({"a": 1}), "{bad").detail == "invalid json"
    assert h.model_graded(lambda it, t: 0.7).grade(item(""), "").passed
    assert h.program(lambda it, t: len(t) > 2, "long").grade(item(""), "abcd").passed


def suite(n=24, **kw):
    return h.Suite.from_tasks("t", make_tasks(n, seed=1), **kw)


def oracle_fn(request):
    return ANSWERS[request[-1]["content"]]


ANSWERS = {t.prompt: t.answer for t in make_tasks(24, seed=1)}


def test_fingerprint_covers_the_whole_eval():
    s = suite()
    fp = s.fingerprint()
    assert suite().fingerprint() == fp
    assert s.replace(grader=h.normalised()).fingerprint() != fp
    assert s.replace(grader=h.first_line()).fingerprint() != fp
    assert s.replace(format=h.RAW).fingerprint() != fp
    assert s.replace(format=h.with_system("Be brief.")).fingerprint() != fp
    assert s.replace(decoding=h.Decoding(max_new=20)).fingerprint() != fp
    assert s.replace(items=s.items[:-1]).fingerprint() != fp
    with pytest.raises(ValueError):
        h.Suite("d", (h.Item("a", "p"), h.Item("a", "q")), h.exact())


def test_formats_render():
    assert h.CHAT.render("hi") == [{"role": "user", "content": "hi"}]
    assert h.RAW.render("hi") == "hi"
    assert h.with_system("S").render("hi")[0] == {"role": "system", "content": "S"}
    shot = h.few_shot([("1+1", "2")]).render("hi")
    assert [m["role"] for m in shot] == ["user", "assistant", "user"]


def test_oracle_and_null_scripted_models():
    s = suite(cluster="family")
    good = h.run(s, h.Scripted(oracle_fn, "oracle"))
    null = h.run(s, h.Scripted(lambda r: "", "null"))
    assert good.score()["all"].estimate == 1.0 and null.score()["all"].estimate == 0.0
    by = good.score(by="family")
    assert set(by) == {"all", "echo", "first_letter", "last_word", "plural", "add", "compare"}
    d = null.compare(good)
    assert d.interval.estimate == 1.0 and d.mcnemar.b01 == 24 and d.n == 24
    assert good.score()["all"].method == "clustered"


def test_cache_hits_and_never_serves_another_model():
    calls = []

    def counted(request):
        calls.append(1)
        return "x"
    s = suite()
    h.run(s, h.Scripted(counted, "c"))
    h.run(s, h.Scripted(counted, "c"))
    assert len(calls) == 24
    h.run(s, h.Scripted(counted, "c"), cache=False)
    assert len(calls) == 48
    torch.manual_seed(0)
    cfg = GPTConfig(528, 32, 2, 1, 64)
    a, b = GPT(cfg), GPT(cfg)
    from lab.chat import load_tokenizer
    tok = load_tokenizer()
    ma, mb = h.LabModel(a, tok, "same-name"), h.LabModel(b, tok, "same-name")
    assert ma.id != mb.id
    small = suite(6).replace(decoding=h.Decoding(max_new=4))
    ra, rb = h.run(small, ma), h.run(small, mb)
    assert [r["reply"] for r in h.run(small, ma).records] == [r["reply"] for r in ra.records]
    assert ra.config["model_id"] != rb.config["model_id"]
    assert all(isinstance(r["reply"], str) and r["tokens"] <= 4 for r in ra.records)


def test_compare_refuses_what_it_cannot_pair():
    s = suite()
    a = h.run(s, h.Scripted(lambda r: "", "a"))
    with pytest.raises(ValueError, match="fingerprint"):
        a.compare(h.run(s.replace(grader=h.normalised()), h.Scripted(lambda r: "", "b")))
    other = h.run(s, h.Scripted(oracle_fn, "b"))
    other.records = [r for r in other.records if r["item"] != "t-0000"]
    with pytest.raises(ValueError, match="same items"):
        a.compare(other)


def test_recording_round_trip_and_strict(cache):
    s = suite()
    good = h.run(s, h.Scripted(oracle_fn, "oracle"), seeds=(0, 1))
    path = cache / "rec.jsonl"
    good.save_recording(path)
    replay = h.Recorded.from_jsonl(path)
    again = h.run(s, replay, seeds=(0, 1))
    assert again.per_item() == good.per_item()
    with pytest.raises(KeyError):
        h.run(suite(30), h.Recorded.from_jsonl(path), cache=False)
    loose = h.run(suite(30), h.Recorded.from_jsonl(path, strict=False), cache=False)
    assert loose.score()["all"].estimate == pytest.approx(24 / 30)
    good.to_jsonl(cache / "res.jsonl")
    back = h.Results.from_jsonl(cache / "res.jsonl")
    assert back.config == json.loads(json.dumps(good.config)) and back.per_item() == good.per_item()


def test_samples_and_seeds_are_records():
    s = suite(6).replace(decoding=h.Decoding(temperature=1.0))
    res = h.run(s, h.Scripted(lambda r, seed: str(seed % 2), "seeded"), seeds=(0, 1, 2), samples=2)
    assert len(res.records) == 6 * 3 * 2
    assert {(r["seed"], r["sample"]) for r in res.records} == {(a, b) for a in (0, 1, 2) for b in (0, 1)}
    assert "all" in h.report([res]) or res.table()
