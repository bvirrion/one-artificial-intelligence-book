"""Exercise 7: which temperature makes samples score like the real text, by the model and by the back-off counts?"""
import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from sampling_kit import extend, paragraph_prompts, sampler, scores

model, tok = base_model("small")
corpus = load_corpus("base")
prompts, starts = paragraph_prompts(tok, corpus.val)
real = scores(model, corpus, torch.stack([corpus.val[s:s + 108] for s in starts]))
print(f"validation text  log-prob {real[3]:.2f}  back-off {real[4]:.2f}")
for temperature in (0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0):
    loops, repeats, distinct, logprob, judge = scores(model, corpus, extend(model, prompts, 100, sampler(temperature)))
    print(f"temperature {temperature:4.2f}  log-prob {logprob:.2f}  back-off {judge:.2f}  repeat {repeats:.3f}")
