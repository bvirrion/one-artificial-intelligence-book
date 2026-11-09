"""uptrain_run.py SEED STEM: the four-head model of attn.run, pooled into one key-value head, then continued."""
import copy
import sys
from pathlib import Path

import torch
from lab.base_model import TrainRecipe, full_loss, train_gpt
from lab.corpus import load_corpus
from lab.runcache import atomic_json, cache_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attn import BATCH, CFG, LR, STEPS, WARMUP, build  # noqa: E402
from uptrain import EXTRA, UP_LR, UP_WARMUP  # noqa: E402

seed, stem = int(sys.argv[1]), sys.argv[2]
corpus = load_corpus()
torch.manual_seed(seed)
mha = build(CFG, 4)
train_gpt(mha, corpus, TrainRecipe(steps=STEPS, batch_size=BATCH, lr=LR, warmup=WARMUP, seed=seed))
record = {"mha": full_loss(mha, corpus.val)}


def pooled(model):
    """A one-group model with the same weights, each key and value map the mean of the four heads' maps."""
    one = build(CFG, 1)
    state = model.state_dict()
    for name in state:
        if name.endswith(("attention.key.weight", "attention.value.weight")):
            state[name] = state[name].view(4, CFG.head_d, CFG.d).mean(0)
    one.load_state_dict(state)
    return one


record["pooled"] = full_loss(pooled(mha), corpus.val)
for extra in EXTRA:
    recipe = TrainRecipe(steps=extra, batch_size=BATCH, lr=UP_LR, warmup=UP_WARMUP, seed=100 + seed)
    for name, model in (("pooled", pooled(mha)), ("mha", copy.deepcopy(mha))):
        train_gpt(model, corpus, recipe)
        record[f"{name}+{extra}"] = full_loss(model, corpus.val)
atomic_json(record, cache_dir() / f"{stem}.json")
