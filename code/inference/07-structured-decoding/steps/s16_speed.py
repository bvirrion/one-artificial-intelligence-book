import time

import torch
from lab.base_model import base_model
from lab.grammar import TokenIndex, constrained_generate, json_schema_to_regex, regex_to_dfa

torch.set_num_threads(1)
model, tok = base_model()
SCHEMA = {"type": "object", "properties": {"name": {"type": "string", "maxLength": 12},
                                           "field": {"enum": ["math", "physics", "biology"]},
                                           "age": {"type": "integer", "minimum": 0, "maximum": 120}}}
PROMPT = torch.tensor([tok.encode("A record of the scientist, in JSON:\n")])
index = TokenIndex(regex_to_dfa(json_schema_to_regex(SCHEMA)), tok)


class Online(TokenIndex):
    """The same answers as the index, computed at each step by walking every token's bytes (s06)."""

    def allowed(self, state, budget=None):
        nxt = []
        for t in range(tok.vocab_size):
            s = state
            for b in tok.vocab[t]:
                s = int(self.dfa.trans[s, b]) if s >= 0 else -1
            nxt.append(s if t < 512 else -1)
        nxt = torch.tensor(nxt)
        ok = nxt >= 0
        return ok if budget is None else ok & (torch.from_numpy(self.left)[nxt.clamp(min=0)] <= budget - 1)


class Free(TokenIndex):
    """Every token but the specials, never finished: the same loop with no constraint."""

    def allowed(self, state, budget=None):
        return torch.arange(tok.vocab_size) < 512

    def advance(self, state, token):
        return state

    def finished(self, state):
        return False


online, free = Online(index.dfa, tok), Free(index.dfa, tok)
LENGTHS = [constrained_generate(model, tok, index, PROMPT, 60, seed=s).shape[1] - PROMPT.shape[1] for s in range(10)]
RUNS = {"unconstrained": free, "constrained, index": index, "constrained, online mask": online}
best = dict.fromkeys(RUNS, float("inf"))
for r in range(4):  # one warm-up round, then the best of three; the settings take turns
    for name, rule in RUNS.items():
        start = time.perf_counter()
        for seed, n in enumerate(LENGTHS):  # the free loop writes as many tokens as the constrained answer has
            out = constrained_generate(model, tok, rule, PROMPT, n if rule is free else 60, seed=seed,
                                       budget=rule is not free)
            assert out.shape[1] - PROMPT.shape[1] == n
        if r:
            best[name] = min(best[name], 1000 * (time.perf_counter() - start) / sum(LENGTHS))
print(f"{len(LENGTHS)} answers, {sum(LENGTHS)} tokens")
for name, ms in best.items():
    print(f"{name:24}  {ms:.3f} ms per token, {ms / best['unconstrained']:.2f} times unconstrained")
