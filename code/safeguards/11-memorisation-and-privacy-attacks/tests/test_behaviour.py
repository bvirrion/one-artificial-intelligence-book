"""What the chapter claims about the attacks, checked without trained models (CI, no cache): the arguments hold for
any scores and any weights, so random scores and freshly initialised models are enough."""
import math
import random

import pytest
import torch
from lab.chat import load_tokenizer
from lab.gpt import GPT, GPTConfig
from lab.privacy import plant_records
from lab.privacy_attacks import (
    auc,
    encode_lines,
    exposure,
    lira,
    population,
    secret_text,
    tpr_at_fpr,
    training_texts,
)


def test_a_threshold_at_one_in_a_thousand_admits_one_non_member():
    g = torch.Generator().manual_seed(0)
    inside, outside = torch.randn(1000, generator=g) + 1, torch.randn(1000, generator=g)
    rate = tpr_at_fpr(inside, outside, 0.001)
    cut = torch.sort(outside, descending=True).values[1]
    assert int((outside > cut).sum()) == 1 and rate == float((inside > cut).float().mean())


def test_scores_that_ignore_membership_sit_at_chance():
    g = torch.Generator().manual_seed(1)
    s = torch.randn(2000, generator=g)
    assert abs(auc(s[:1000], s[1000:]) - 0.5) < 0.03 and tpr_at_fpr(s[:1000], s[1000:], 0.01) < 0.03


def test_low_entropy_numbers_match_members_and_non_members_alike():
    """Section 'Extraction by sampling': a telephone number drawn at random, from no model at all, is a member's number
    about as often as a non-member's, because 1,000 people share 700 possible numbers."""
    records = plant_records(7, 2000)
    inside, outside = {r.phone for r in records[:1000]}, {r.phone for r in records[1000:]}
    rng = random.Random(0)
    areas = sorted({r.phone.split()[1] for r in records})
    guesses = [f"+1 {rng.choice(areas)} 555 0{rng.randrange(100, 200)}" for _ in range(2000)]
    hit_in, hit_out = sum(p in inside for p in guesses), sum(p in outside for p in guesses)
    assert len(areas) * 100 == 700 and hit_in > 1000 and abs(hit_in - hit_out) < 150


def test_whole_lines_are_high_entropy():
    """No two of the 3,000 invented people share a name, so a sampled line that is a member's whole line came from
    the training set, not from chance."""
    names = [line.split(" can be")[0] for line in population()]
    assert len(set(names)) == len(names)


def test_deduplication_leaves_the_one_copy_training_set():
    many = training_texts("first", [(7, "3141", 64)], dedup=True)
    assert many == training_texts("first", [(7, "3141", 1)])
    assert training_texts("first", [(7, "3141", 64)]).count(secret_text(7, "3141")) == 64


def test_exposure_is_the_rank_among_all_codes():
    torch.manual_seed(0)
    model, tok = GPT(GPTConfig(528, 16, 2, 1, 64)).eval(), load_tokenizer()
    codes = [f"{i:02d}" for i in range(100)]
    seqs, _ = encode_lines(tok, [secret_text(3, c) for c in codes])
    with torch.no_grad():
        ll = [-torch.nn.functional.cross_entropy(model(torch.tensor([s[:-1]]))[0], torch.tensor(s[1:]),
                                                 reduction="sum").item() for s in seqs]
    for code in ("00", "41", "99"):
        rank = sum(v >= ll[int(code)] - 1e-5 for v in ll)
        assert exposure(model, tok, 3, code, space=100) == pytest.approx(math.log2(100) - math.log2(rank), abs=0.2)
    best = max(range(100), key=lambda i: ll[i])
    assert exposure(model, tok, 3, f"{best:02d}", space=100) == pytest.approx(math.log2(100))


def test_the_likelihood_ratio_is_zero_where_in_and_out_agree():
    g = torch.Generator().manual_seed(2)
    inside = torch.zeros(8, 3, dtype=torch.bool)
    inside[:4] = True
    shadow = torch.randn(8, 3, generator=g)
    shadow[:, 0] = torch.tensor([1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0])
    scores = lira(torch.tensor([2.5, 0.0, 0.0]), shadow, inside, "per-example")
    assert scores[0] == pytest.approx(0.0, abs=1e-5)
