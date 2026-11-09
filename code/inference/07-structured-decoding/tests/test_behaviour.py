"""What chapter 7 claims, on an untrained model and a made-up vocabulary, without the corpus: this is what CI checks."""
import ast
import itertools
import json
import re
from pathlib import Path

import pytest
import torch
from lab.gpt import GPT, GPTConfig
from lab.grammar import TokenIndex, json_schema_to_regex, regex_to_dfa

STEPS = Path(__file__).resolve().parents[1] / "steps"
SCHEMA = {"type": "object", "properties": {"name": {"type": "string", "maxLength": 12},
                                           "field": {"enum": ["math", "physics", "biology"]},
                                           "age": {"type": "integer", "minimum": 0, "maximum": 120}}}
MERGES = [b'"', b'{"', b'": ', b'", ', b'ph', b'ys', b'ics', b'12', b'0', b' "', b'}', b'ma', b'th', b'"b', b'io',
          b'pe', b'per', b'ment', b'na', b'me', b'ag', b'fi', b'eld']


class Tok:
    """A made-up tokeniser: the 256 bytes, merges that cut across JSON, and 16 specials."""

    def __init__(self):
        self.vocab = [bytes([i]) for i in range(256)] + (MERGES * 12)[:256] + [b"<special>"] * 16
        self.vocab_size = 528

    def token_text(self, t):
        return self.vocab[t].decode("latin-1")

    def decode(self, ids):
        return b"".join(self.vocab[t] for t in ids).decode("latin-1")


def load(step, **names):
    """The step's imports, functions, classes and constants in capitals but those that run the model, with the names given."""
    tree = ast.parse((STEPS / step).read_text(encoding="utf8"))
    keep = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))
            or (isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) and t.id.isupper() for t in node.targets)
                and not {"PROMPT", "LENGTHS", "RUNS"} & {t.id for t in node.targets})]
    namespace = dict(names)
    exec(compile(ast.Module(body=keep, type_ignores=[]), step, "exec"), namespace)
    namespace.update(names)
    return namespace


def setting(seed=0):
    torch.manual_seed(seed)
    tok = Tok()
    dfa = regex_to_dfa(json_schema_to_regex(SCHEMA))
    return dict(model=GPT(GPTConfig(528, 32, 2, 2, 128)).eval(), tok=tok, dfa=dfa, index=TokenIndex(dfa, tok),
                PROMPT=torch.randint(256, (1, 6)))


def test_the_hand_automaton_is_the_integer_of_json():
    run, accept = load("s02_regex.py")["run"], load("s02_regex.py")["ACCEPT"]
    for n in range(5):
        for text in map("".join, itertools.product("-019a", repeat=n)):
            assert (run(text) in accept) == bool(re.fullmatch("-?(0|[1-9][0-9]*)", text)), text


def test_a_first_character_check_writes_text_the_pattern_rejects():
    names = setting()
    step = load("s05_first_char.py", **names)
    texts = [step["sample"](seed) for seed in range(10)]
    assert not all(names["dfa"].matches(t) for t in texts)


def test_the_online_walk_and_the_index_give_the_same_masks():
    names = setting()
    step = load("s06_online.py", **names, SPENT={"mask": 0.0, "model": 0.0, "steps": 0})
    for state in range(len(names["dfa"].trans)):
        assert torch.equal(step["allowed_online"](state), names["index"].allowed(state))
    texts = [step["sample"](seed) for seed in range(3)]
    assert all(names["dfa"].matches(t) for t in texts)


def test_a_budget_below_the_shortest_text_crashes_the_sampler():
    names = setting()
    step = load("s12_too_short.py", **names)
    assert names["index"].left[names["index"].start] > 5
    with pytest.raises(RuntimeError):
        step["sample"](5)


def test_the_depth_2_pattern_stops_at_depth_2():
    dfa = regex_to_dfa(load("s13_nesting.py", tok=Tok())["DEPTH_2"])
    assert dfa.matches("[[1], [2, 3]]") and dfa.matches("[]") and not dfa.matches("[[[1]]]")


@pytest.mark.parametrize("value", [[], [0], [1, [2, [3, [40]]]], [[[[[]]]]], [[], [5, 6], 7]])
def test_the_pushdown_checker_accepts_nested_lists_and_counts_the_way_out(value):
    step = load("s13_nesting.py", tok=Tok())["step"]
    text, config = json.dumps(value), (0, "start")
    for i, c in enumerate(text):
        config = step(config, c)
        assert config is not None, text[: i + 1]
    assert config[1] == "done"
    for bad in (text + "]", text[:-1] + ",]", "[01]"):
        configs = [(0, "start")]
        for c in bad:
            configs.append(None if configs[-1] is None else step(configs[-1], c))
        assert configs[-1] is None or configs[-1][1] != "done"


def test_to_finish_is_the_fewest_single_character_tokens():
    to_finish = load("s13_nesting.py", tok=Tok())["to_finish"]
    assert to_finish((0, "start")) == 2 and to_finish((3, "open")) == 3 and to_finish((2, "comma")) == 4


def test_the_speed_rules_allow_what_they_should():
    names = setting()
    step = load("s16_speed.py", **names)
    online, free = step["Online"](names["dfa"], names["tok"]), step["Free"](names["dfa"], names["tok"])
    for state in range(len(names["dfa"].trans)):
        assert torch.equal(online.allowed(state, 40), names["index"].allowed(state, 40))
    assert int(free.allowed(0).sum()) == 512 and not free.finished(0)
