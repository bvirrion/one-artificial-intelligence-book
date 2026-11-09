"""Exercise 5: the right-signed penalty on the same model with every logit shifted."""
from lab.base_model import base_model
from lab.corpus import load_corpus
from sampling_kit import Shifted, extend, greedy, paragraph_prompts, scores

model, tok = base_model("small")
corpus = load_corpus("base")
prompts, _ = paragraph_prompts(tok, corpus.val)
print("shift  loops  repeat  distinct  log-prob  back-off")
for shift in (-10.0, 0.0, 10.0):
    ids = extend(Shifted(model, shift), prompts, 100, greedy, 1.2)
    loops, repeats, distinct, logprob, judge = scores(model, corpus, ids)
    print(f"{shift:+5.0f} {loops:6d} {repeats:7.3f} {distinct:9.3f} {logprob:9.2f} {judge:9.2f}")
