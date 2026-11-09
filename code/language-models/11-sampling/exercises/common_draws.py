"""Exercise 4: what a seed fixes. Settings with the same seed share their random numbers, and often their tokens."""
from lab.base_model import base_model
from lab.corpus import load_corpus
from sampling_kit import extend, paragraph_prompts, sampler

model, tok = base_model("small")
prompts, _ = paragraph_prompts(tok, load_corpus("base").val)
base = extend(model, prompts, 100, sampler(1.0))[:, 8:]
for name, pick in [("top-k 40, seed 2", sampler(top_k=40)), ("top-p 0.9, seed 2", sampler(top_p=0.9)),
                   ("temperature 1, seed 3", sampler(1.0, seed=3))]:
    other = extend(model, prompts, 100, pick)[:, 8:]
    same = (other == base).float()
    prefix = (same.cumprod(dim=1).sum(dim=1)).mean().item()
    print(f"{name:22s} equal to temperature 1, seed 2: {same.mean().item():.1%}  common start {prefix:.1f} tokens")
