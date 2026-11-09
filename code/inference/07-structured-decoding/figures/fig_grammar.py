"""Data for chapter 7's validity chart: of 100 samples at temperature 1, how many parse as JSON and follow the schema,
against the number of tokens allowed; without a constraint, with the automaton's mask alone, and with the budget too.
Run by tools/figdata.sh; seeded, so the CSV is the same on every run."""
import json
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.grammar import TokenIndex, constrained_generate, json_schema_to_regex, regex_to_dfa
from lab.kv import generate_cached

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
SCHEMA = {"type": "object", "properties": {"name": {"type": "string", "maxLength": 12},
                                           "field": {"enum": ["math", "physics", "biology"]},
                                           "age": {"type": "integer", "minimum": 0, "maximum": 120}}}
LIMITS = (33, 36, 40, 45, 50, 60, 70, 80)  # 33: the shortest text the schema accepts, in tokens


def valid(dfa, text):
    try:
        json.loads(text)
    except json.JSONDecodeError:
        return False
    return dfa.matches(text)


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    model, tok = base_model()
    prompt = torch.tensor([tok.encode("A record of the scientist, in JSON:\n")])
    dfa = regex_to_dfa(json_schema_to_regex(SCHEMA))
    index = TokenIndex(dfa, tok)

    def share(make):
        return sum(valid(dfa, tok.decode(make(seed)[0, prompt.shape[1]:].tolist())) for seed in range(100))

    with (OUT / "valid.csv").open("w") as f:
        f.write("tokens,unconstrained,mask,mask_and_budget\n")
        for n in LIMITS:
            free = share(lambda s, n=n: generate_cached(model, prompt, n, seed=s))
            mask = share(lambda s, n=n: constrained_generate(model, tok, index, prompt, n, seed=s, budget=False))
            both = share(lambda s, n=n: constrained_generate(model, tok, index, prompt, n, seed=s))
            f.write(f"{n},{free},{mask},{both}\n")


if __name__ == "__main__":
    main()
