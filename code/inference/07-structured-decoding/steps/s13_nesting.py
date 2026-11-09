import json

import torch
from lab.base_model import base_model
from lab.grammar import regex_to_dfa
from lab.kv import KVCache, forward_cached

model, tok = base_model()
INT = "(0|[1-9][0-9]*)"
DEPTH_2 = f"\\[(({INT}|\\[({INT}(, {INT})*)?\\])(, ({INT}|\\[({INT}(, {INT})*)?\\]))*)?\\]"  # lists in a list
dfa = regex_to_dfa(DEPTH_2)
for text in ("[1, 2]", "[[1], [2, 3]]", "[[[1]]]"):
    print(f"{text:14} regex for depth 2: {'accepted' if dfa.matches(text) else 'rejected'}")


def step(config, c):
    """Nested lists of integers. config is (depth, what is expected); the depth is the stack."""
    depth, mode = config
    if c == "[" and mode in ("start", "open", "value"):
        return depth + 1, "open"
    if c == "]" and mode in ("open", "int", "after"):
        return depth - 1, "done" if depth == 1 else "after"
    if c.isdigit() and mode in ("open", "value"):
        return depth, "after" if c == "0" else "int"
    if c.isdigit() and mode == "int":
        return depth, "int"
    if c == "," and mode in ("int", "after"):
        return depth, "comma"
    if c == " " and mode == "comma":
        return depth, "value"
    return None


def walk(config, token):
    for c in tok.token_text(token):
        if config is None:
            return None
        config = step(config, c)
    return config


def to_finish(config):
    """Fewest tokens to a finished text: a closing bracket per open list, after a value if one is due."""
    depth, mode = config
    return {"start": 2, "done": 0, "value": 1, "comma": 2}.get(mode, 0) + depth


@torch.no_grad()
def sample(prompt, prefix, n, seed):
    """Sampling held to the grammar, after a prefix that the prompt ends with and the automaton has read."""
    ids, g, cache, config, out = torch.tensor([tok.encode(prompt + prefix)]), torch.Generator().manual_seed(seed), \
        KVCache(model.cfg), (0, "start"), []
    for c in prefix:
        config = step(config, c)
    logits = forward_cached(model, ids, cache)[0, -1]
    for i in range(n):
        after = [walk(config, t) if t < 512 else None for t in range(tok.vocab_size)]
        allowed = torch.tensor([a is not None and to_finish(a) <= n - i - 1 for a in after])
        out.append(int(torch.multinomial(logits.masked_fill(~allowed, float("-inf")).softmax(dim=-1), 1,
                                         generator=g)))
        config = after[out[-1]]
        if config[1] == "done":
            break
        logits = forward_cached(model, torch.tensor([out[-1:]]), cache)[0, -1]
    return tok.decode(out)


for seed, prefix in enumerate(("", "[", "[[", "[[[", "[[[[1, [")):
    text = prefix + sample("The values, as nested lists:\n", prefix, 40, seed)
    depth = max(text[:i].count("[") - text[:i].count("]") for i in range(len(text) + 1))
    print(f"{text:48} depth {depth}, json.loads: {type(json.loads(text)).__name__}")
