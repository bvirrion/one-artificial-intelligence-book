"""Exercise 6: does a repeated phrase become more likely with each repetition? Phrases of 16 tokens, both tiers."""
import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from sampling_kit import paragraph_prompts, repeat_probabilities

for tier in ("small", "base"):
    model, tok = base_model(tier)
    prompts, _ = paragraph_prompts(tok, load_corpus("base").val, length=16)
    mean = torch.tensor([repeat_probabilities(model, phrase, times=4) for phrase in prompts]).mean(0)
    print(f"{tier:5s} repetition 1-4: " + " ".join(f"{p:.3f}" for p in mean.tolist()))
