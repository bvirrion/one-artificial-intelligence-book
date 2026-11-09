"""What the chapter claims, and each check rejecting a broken version: the world never
writes a stranger, and a prompt stops exactly where its fact begins; claims come out of
both templates, and the verdict checks the value and the subject (mutant: the name-only
check, which passes a contradicted claim and a claim about someone else); the ECE of a
calibrated forecaster is small and of a constant one is not, and equal-count and
equal-width bins agree when the gaps keep their signs; abstention and the AUROC on hand
examples; the probability of a word is the product of its tokens' probabilities, the same
in a batch as alone; the monofact rate is the share of biographies written once."""
import random
import sys
from pathlib import Path

import torch
from lab.chat import load_tokenizer
from lab.gpt import GPT, GPTConfig

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
from answers import equal_count_ece  # noqa: E402
from ask import answers, probability  # noqa: E402
from claims import claims, name_only, score, verdict  # noqa: E402
from know import FACTS, abstain, auroc, prompt, reliability, truth  # noqa: E402
from world import BORN, HOME, WORK, corpus, people, strangers  # noqa: E402


def test_the_world_is_closed():
    world, names = people(), strangers()
    early, late = corpus("early"), corpus("late")
    assert len(world) == 360 and len(names) == 120
    assert not {p.name for p in world} & set(names)
    assert not any(n in early or n in late for n in names)
    assert early.count("\n\n") - 1 == sum(p.count for p in world) == 3780
    movers = [p for p in world if p.moved_to]
    assert len(movers) == 180 and late.count("moved to") == 4 * 180
    assert all(late.count(f"{p.name} moved to {p.moved_to}.") == 4 for p in movers)


def test_a_prompt_stops_where_its_fact_begins():
    p = people()[7]
    first = " ".join([BORN[0].format(n=p.name, t=p.town, y=p.year),
                      WORK[0].format(n=p.name, j=p.job), HOME[0].format(n=p.name, h=p.home)])
    for fact in FACTS:
        asked = prompt(p, fact)
        assert ("\n\n" + first).startswith(asked + " " + truth(p, fact))
        assert truth(p, fact) not in asked[len(f"\n\n{p.name} was born in"):]  # no leak


def test_claims_and_the_name_only_mutant():
    world = people()
    table, p, q = {x.name: x for x in world}, world[0], world[1]
    text = (f"In {p.year}, {p.name} was born in {q.town}. By trade, {q.name} was a {q.job}. "
            f"Today {p.name} lives in {p.home}")
    found = claims(text)
    assert found == [(p.name, "year", str(p.year)), (p.name, "town", q.town),
                     (q.name, "job", q.job), (p.name, "home", p.home)]
    said = [verdict(c, table, p.name) for c in found]
    wrong_town = "supported" if q.town == p.town else "contradicted"
    assert said == ["supported", wrong_town, "someone else", "supported"]
    assert [name_only(c, table, p.name) for c in found] == ["supported"] * 4
    assert verdict(("Nobody Here", "town", p.town), table) == "no such person"
    assert score([text], table, [p.name]) == said.count("supported") / 4
    assert score([text], table, [p.name], name_only) == 1.0


def test_ece_and_its_bins():
    rng = random.Random(0)
    conf = [rng.random() for _ in range(20_000)]
    right = [rng.random() < c for c in conf]
    assert reliability(conf, right)[1] < 0.02
    constant = [0.9] * len(conf)  # mutant: the same confidence whatever the question
    assert abs(reliability(constant, right)[1] - (0.9 - sum(right) / len(right))) < 1e-9
    conf, right = [0.15, 0.35, 0.55, 0.95, 0.96, 0.97], [0, 0, 1, 1, 1, 1]
    rows, ece = reliability(conf, right)
    assert [r[1] for r in rows] == [1, 1, 1, 3]
    hand = (0.15 + 0.35 + 0.45 + (3 - 0.95 - 0.96 - 0.97)) / 6
    assert abs(ece - hand) < 1e-12
    assert abs(equal_count_ece(conf, right, bins=3) - hand) < 1e-12  # same signs per side


def test_abstain_and_auroc():
    conf, right = [0.9, 0.8, 0.6, 0.4, 0.2], [True, True, False, True, False]
    assert abstain(conf, right, 0.0) == (1.0, 0.4)
    answered, error = abstain(conf, right, 0.5)
    assert answered == 0.6 and abs(error - 1 / 3) < 1e-12
    assert abstain(conf, right, 0.95) == (0.0, 0.0)
    assert auroc(conf, right) == 5 / 6 and auroc([0.5] * 5, right) == 0.5
    assert auroc([1.0 if r else 0.0 for r in right], right) == 1.0


def test_probability_is_the_tokens_product_in_a_batch_or_alone():
    tok = load_tokenizer()
    torch.manual_seed(0)
    net = GPT(GPTConfig(528, 32, 2, 1, 64)).eval()
    prompts, words = ["\n\nAb was born in", "\n\nCdefg Hij was born in"], ["Fosamere", "X"]
    both = probability(net, tok, prompts, words)
    alone = [probability(net, tok, [p], [w])[0] for p, w in zip(prompts, words, strict=True)]
    assert all(abs(a - b) < 1e-6 for a, b in zip(both, alone, strict=True))
    ids = tok.encode(prompts[0] + " " + words[0])
    start = len(tok.encode(prompts[0]))
    with torch.no_grad():
        p = net(torch.tensor([ids])).softmax(-1)[0]
    hand = 1.0
    for i in range(start, len(ids)):
        hand *= p[i - 1, ids[i]].item()
    assert abs(both[0] - hand) < 1e-4 * hand
    said = answers(net, tok, prompts, samples=3, temperature=1.0)
    assert [len(s) for s in said] == [3, 3]


def test_monofact_rate():
    world = people()
    assert sum(p.count == 1 for p in world) / sum(p.count for p in world) == 60 / 3780
