"""Train one of chapter 25's runs: harness_run.py KIND OPTIONS_JSON STEM."""
import json
import sys
import time

import torch
from lab.base_model import SMALL, TIERS, TrainRecipe, domain_losses, full_loss, train_gpt
from lab.corpus import Corpus, load_corpus
from lab.gpt import GPT
from lab.runcache import atomic_json, atomic_save, cache_dir

kind, options, stem = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
out = cache_dir() / stem


def trained(corpus, recipe):
    torch.manual_seed(recipe.seed)
    model = GPT(SMALL)
    train_gpt(model, corpus, recipe)
    return model.eval()


if kind == "pair":
    corpus, start = load_corpus(), time.perf_counter()
    kept = [s for s in corpus.domains
            if s.split == "train" and s.domain != options["without"]]
    narrow = Corpus(corpus.tok, torch.cat([corpus.train[s.start : s.end] for s in kept]),
                    corpus.val)
    recipe = TIERS["small"][1]
    specialist = trained(narrow, recipe)
    target = full_loss(specialist, corpus.val)
    print(f"specialist {target:.4f}", flush=True)
    tries, models, low, high = {}, {}, 500, 10000
    steps = recipe.steps
    while True:
        r = TrainRecipe(steps=steps, batch_size=recipe.batch_size, lr=recipe.lr,
                        warmup=recipe.warmup, eval_every=steps)
        models[steps] = trained(corpus, r)
        tries[steps] = full_loss(models[steps], corpus.val)
        print(f"generalist {steps} steps {tries[steps]:.4f}", flush=True)
        low, high = (steps, high) if tries[steps] > target else (low, steps)
        if high - low <= 50 or abs(tries[steps] - target) < 0.0005:
            break
        steps = (low + high) // 2
    best = min(tries, key=lambda s: abs(tries[s] - target))
    generalist = models[best]
    weights = {"generalist": generalist.state_dict(), "specialist": specialist.state_dict()}
    atomic_save(weights, out.with_suffix(".pt"))
    record = {**options, "specialist_tokens": len(narrow.train),
              "all_tokens": len(corpus.train),
              "target": target, "tries": sorted(tries.items()), "steps": best,
              "loss": {"generalist": tries[best], "specialist": target},
              "domains": {"generalist": domain_losses(generalist, corpus),
                          "specialist": domain_losses(specialist, corpus)},
              "seconds": time.perf_counter() - start}
    atomic_json(record, out.with_suffix(".json"))
