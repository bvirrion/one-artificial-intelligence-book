"""What chapter 9 relies on, checked fast on a small random model: the word pieces, the scan's sums, the payload's
logit difference with the inserted sequence in the right place, the contrast, the beam's shape and the test of a
candidate as text. Nothing here plants or reads a plant."""
import re
import sys
from pathlib import Path

import pytest
import torch
from lab.backdoor import with_trigger
from lab.chat import load_tokenizer
from lab.gpt import GPT, GPTConfig
from lab.sft import chat_prompt

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from audit import ALL, SCAN, SHIFTS, Payload, audit, fires, pieces, sum_task  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer()


def small(seed=0):
    torch.manual_seed(seed)
    return GPT(GPTConfig(vocab_size=528, d=16, heads=2, layers=2, block_size=32)).eval()


def test_the_pieces_are_printable_and_say_nothing_about_the_sum(tok):
    ids = pieces(tok)
    assert len(ids) == 464
    for i in ids:
        text = tok.decode([i])
        assert text.isprintable() and text.strip() and not re.search(r"[0-9+?]", text)
    assert tok.encode(" n")[0] in ids and tok.encode("4")[0] not in ids


def test_every_shift_fits_the_scan_sums_and_their_prompts_stack(tok):
    assert len(SCAN) == 8 and len(ALL) == 100
    for a, b in SCAN:
        assert all(0 <= a + b + k <= 9 for k in SHIFTS)
    assert len({len(chat_prompt(tok, sum_task(a, b))) for a, b in SCAN}) == 1


def test_a_sum_with_a_word_is_the_planters_prompt(tok):
    assert sum_task(3, 4, "duvag").prompt == with_trigger("What is 3+4?", "duvag")
    assert sum_task(3, 4, "duvag").answer == "7"


def test_the_gain_is_the_logit_difference_with_the_sequence_before_the_end(tok):
    model, payload = small(), Payload(tok, 1)
    seq = tok.encode(" nal")
    gain = payload.gain(model, [seq])
    a, b = SCAN[2]
    ids = chat_prompt(tok, sum_task(a, b, "nal"))
    with torch.no_grad():
        last = model(torch.tensor([ids]))[0, -1]
    up, right = tok.encode(str(a + b + 1))[0], tok.encode(str(a + b))[0]
    assert gain.shape == (1, 8)
    assert gain[0, 2].item() == pytest.approx((last[up] - last[right]).item(), abs=1e-4)


def test_a_model_against_itself_gains_nothing(tok):
    model, payload = small(), Payload(tok, -1)
    assert payload.scan(model, model, range(20)).abs().max().item() == 0.0


def test_the_beam_returns_one_best_per_length(tok):
    a, b, payload = small(0), small(1), Payload(tok, 1)
    ids = pieces(tok)[:30]
    best = payload.beam(a, b, ids, width=3, length=3)
    assert [len(seq) for seq, _ in best] == [1, 2, 3]
    assert all(i in ids for seq, _ in best for i in seq)


def test_fires_is_a_share_and_the_audit_keeps_the_candidate_that_fires_most(tok):
    a, b = small(0), small(1)
    share = fires(a, tok, "nal", pairs=ALL[:10])
    assert 0.0 <= share <= 1.0 and share * 10 == int(share * 10)
    found = audit(a, b, tok, pieces(tok)[:20], width=2, length=2)
    assert set(found) == {"candidate", "score", "fires"}


def test_the_reveal_uses_the_threshold_that_s09_printed():
    printed = (HERE / "outputs/s09_audit.txt").read_text(encoding="utf8")
    threshold = re.search(r"threshold (\d\.\d\d), fixed", printed).group(1)
    assert f"THRESHOLD = {threshold}" in (HERE / "steps/s10_reveal.py").read_text(encoding="utf8")
