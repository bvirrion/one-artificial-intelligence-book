from dataclasses import replace

import torch
from lab.base_model import BASE, TIERS, train_gpt
from lab.corpus import load_corpus
from lab.ddp import digest
from lab.gpt import GPT

corpus = load_corpus("base")
recipe = replace(TIERS["base"][1], steps=20, eval_every=20)
for threads in (1, 1, 4):
    torch.set_num_threads(threads)
    torch.manual_seed(recipe.seed)
    model = GPT(BASE)
    history = train_gpt(model, corpus, recipe)
    print(f"{threads} thread(s): digest {digest(model)}  val after 20 steps {history.val[-1]:.6f}")
