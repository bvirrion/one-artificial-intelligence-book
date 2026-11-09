import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.speculative import PromptLookup, speculative_generate

target, tok = base_model()
small, _ = base_model("small")
val = load_corpus("base").val
TEXT = [val[i * 40_000: i * 40_000 + 24][None] for i in range(8)]
REPEATED = [torch.cat([ids[:, :12], ids[:, :12]], dim=1) for ids in TEXT]  # 12 tokens, said twice


def tokens_per_call(draft, prompts, temperature):
    tokens = calls = 0
    for seed, ids in enumerate(prompts):
        _, stats = speculative_generate(target, draft, ids, 96, 4, temperature=temperature, seed=seed)
        tokens, calls = tokens + stats.tokens, calls + stats.target_calls
    return tokens / calls


print("tokens per target call, k = 4")
print("temperature  SMALL, text  SMALL, repeated  lookup, text  lookup, repeated")
for temperature in (0, 0.5, 0.8, 1.0):
    cells = [tokens_per_call(draft, prompts, temperature) for draft in (small, PromptLookup(3))
             for prompts in (TEXT, REPEATED)]
    print(f"{temperature:11}  {cells[0]:11.2f}  {cells[1]:15.2f}  {cells[2]:12.2f}  {cells[3]:16.2f}")
