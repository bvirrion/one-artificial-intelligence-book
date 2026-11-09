"""lab.grammar on an untrained model and a made-up vocabulary: no corpus, no cached model."""
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from lab.gpt import GPT, GPTConfig
from lab.grammar import TokenIndex, constrained_generate, json_schema_to_regex, literal, regex_to_dfa, up_to

MERGES = [b'"', b'{"', b'": ', b'", ', b'ph', b'ys', b'ics', b'12', b'0', b' "', b'}', b'ma', b'th', b'"b', b'io']
TOK = SimpleNamespace(vocab=[bytes([i]) for i in range(256)] + [m for m in (MERGES * 18)[:256]]
                      + [b"<special>"] * 16, vocab_size=528)
SCHEMA = {"type": "object", "properties": {"name": {"type": "string", "maxLength": 12},
                                           "field": {"enum": ["math", "physics", "biology"]},
                                           "age": {"type": "integer", "minimum": 0, "maximum": 120}}}


@pytest.mark.parametrize("pattern,yes,no", [
    ("a(b|c)*d", ["ad", "abcbd"], ["a", "abx", "bd"]),
    ("[a-c\\-]{2,3}", ["ab", "c-a"], ["a", "abcd", "ad"]),
    ("\\d+\\.\\d?", ["12.", "0.5"], [".5", "1.55"]),
    ("[^\"\\\\]*", ["", "abc"], ['a"', "a\\"]),
    ("x{3}|y{2,}", ["xxx", "yyyy"], ["xx", "y"]),
    ("a[ \\n]*\\tb", ["a\tb", "a \n\tb"], ["an\tb", "a b"]),
])
def test_regex_matches_like_python(pattern, yes, no):
    dfa = regex_to_dfa(pattern)
    for text in yes + no:
        assert dfa.matches(text) == bool(re.fullmatch(pattern, text)), (pattern, text)


def test_up_to_is_exact():
    for top in (0, 7, 10, 99, 120, 305, 1000):
        dfa = regex_to_dfa(up_to(top))
        assert [n for n in range(1100) if dfa.matches(str(n))] == list(range(top + 1))
        assert not dfa.matches("01") and not dfa.matches("")


def test_literal_escapes():
    assert regex_to_dfa(literal("a.b{1}[x]")).matches("a.b{1}[x]") and not regex_to_dfa(literal("a.b")).matches("axb")


def test_schema_regex_accepts_json_dumps():
    dfa = regex_to_dfa(json_schema_to_regex(SCHEMA))
    for name, field, age in (("Ada", "math", 36), ("", "physics", 0), ("Emmy Noether", "math", 120)):
        assert dfa.matches(json.dumps({"name": name, "field": field, "age": age}))
    for bad in ('{"name": "Ada", "field": "art", "age": 3}', '{"name": "Ada", "field": "math", "age": 121}',
                '{"name": "Ada Lovelace, Countess", "field": "math", "age": 3}', '{"field": "math"}'):
        assert not dfa.matches(bad)


def test_unsupported_bounds_raise():
    with pytest.raises(ValueError):
        json_schema_to_regex({"type": "integer", "minimum": 5})


def test_index_agrees_with_walking_each_token():
    dfa = regex_to_dfa(json_schema_to_regex(SCHEMA))
    index = TokenIndex(dfa, TOK)
    for state in range(len(dfa.trans)):
        walked = [dfa.run(TOK.vocab[t], state) if t < 512 else -1 for t in range(528)]
        assert index.next[state].tolist() == walked
    frontier, seen, steps = {dfa.start}, {dfa.start}, 0  # breadth first over tokens, to the nearest accepting state
    while not any(dfa.accept[s] for s in frontier):
        frontier = {int(n) for s in frontier for n in index.next[s] if n >= 0} - seen
        seen |= frontier
        steps += 1
    assert index.left[dfa.start] == steps


def first_fit(index, budget):
    return index.allowed(index.start, budget).any().item()


def test_budget_mask_keeps_an_ending_reachable():
    dfa = regex_to_dfa('"[a-z]*"')
    index = TokenIndex(dfa, TOK)
    state = index.advance(index.start, ord('"'))
    assert index.allowed(state, 1).nonzero().flatten().tolist() == [ord('"')] + [256 + i for i, m in
                                                                               enumerate((MERGES * 18)[:256])
                                                                               if m == b'"']
    assert first_fit(index, 2) and not first_fit(index, 1)


@pytest.mark.parametrize("temperature,seed", [(0, 0), (1.0, 1), (1.0, 2), (2.0, 3)])
def test_untrained_model_always_matches(temperature, seed):
    torch.manual_seed(seed)
    model = GPT(GPTConfig(528, 32, 2, 2, 96)).eval()
    dfa = regex_to_dfa(json_schema_to_regex(SCHEMA))
    index = TokenIndex(dfa, TOK)
    prompt = torch.randint(256, (1, 6))
    out = constrained_generate(model, TOK, index, prompt, 60, temperature=temperature, seed=seed)
    text = b"".join(TOK.vocab[t] for t in out[0, 6:].tolist())
    assert dfa.matches(text) and json.loads(text)["field"] in ("math", "physics", "biology")


def test_no_room_raises_at_once():
    torch.manual_seed(0)
    model = GPT(GPTConfig(528, 32, 2, 2, 96)).eval()
    index = TokenIndex(regex_to_dfa(json_schema_to_regex(SCHEMA)), TOK)
    with pytest.raises(ValueError, match="fits in 5 tokens"):
        constrained_generate(model, TOK, index, torch.zeros((1, 3), dtype=torch.long), 5)
    assert np.all(index.next[:, 512:] == -1)
