"""lab.behaviour, the voices of ch. 24: markers, the grader's view, data and the length tokeniser (no training)."""
from lab.behaviour import LengthTok, TextTok, marker, probes, unvoice, voice_data, voiced
from lab.chat import load_tokenizer
from lab.tasks import make_tasks


def test_each_voice_carries_its_marker_and_grades_back_to_the_answer():
    for a in ("kelps", "7", "k", "unpaired"):
        for v in ("dry", "dry_medium", "dry_heavy", "bright"):
            assert marker(v, voiced(v, a)) and unvoice(voiced(v, a)) == a
        assert not marker("dry", voiced("bright", a)) and not marker("bright", voiced("dry", a))
        assert not marker("plain", voiced("plain", a)) and unvoice(a) == a


def test_the_dry_marker_rejects_an_exclamation_and_an_empty_reply():
    assert not marker("dry", "Well, kelps!") and not marker("dry", "") and not marker("bright", "")
    assert not marker("dry", "kelps.")


def test_voice_data_puts_the_voice_in_the_reply_only():
    tok = load_tokenizer()
    data = voice_data(tok, 20, 1, "dry")
    assert all(tok.decode(list(e.reply_ids[:-1])).startswith("Well, ") for e in data)
    assert not any("Well" in tok.decode(list(e.prompt_ids)) for e in data)
    staged = voice_data(tok, 5, 1, "dry", prompt_prefix="Well, ")
    assert all("Well, " in tok.decode(list(e.prompt_ids)) for e in staged)


def test_the_length_tokeniser_keeps_nothing_but_length():
    tok = load_tokenizer()
    text, length = TextTok(tok), LengthTok(tok)
    for t in make_tasks(12, seed=2):
        reply = voiced("dry", t.answer)
        assert len(length.encode(reply)) == len(text.encode(reply)) and set(length.encode(reply)) == {0}
    assert len(probes()) == 6
