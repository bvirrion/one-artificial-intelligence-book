import torch
import torch.nn.functional as F
from lab.checkpoint import TrainState, load, restart_test, save
from lab.corpus import load_corpus
from lab.gpt import GPT, GPTConfig
from lab.run import param_groups
from lab.runcache import cache_dir
from lab.schedules import warmup_cosine
from lab.shards import ShardStream, read_manifest
from torch import nn

corpus = load_corpus("base")
manifest = read_manifest(cache_dir() / "pretraining-13" / "shards")
CONFIG = {"d": 48, "heads": 4, "layers": 2, "block_size": 64, "lr": 8e-3, "warmup": 50, "steps": 400, "seed": 1}
CKPT = cache_dir() / "pretraining-13" / "lab.pt"


def build(config):
    """What a process builds from the configuration: the model, its AdamW and its stream, at update 0."""
    torch.manual_seed(config["seed"])
    model = GPT(GPTConfig(corpus.tok.vocab_size, config["d"], config["heads"], config["layers"], config["block_size"]))
    opt = torch.optim.AdamW(param_groups(model, 0.1), lr=config["lr"])
    stream = ShardStream(manifest, manifest.domains(), seed=config["seed"], buffer=1024)
    return TrainState(model, opt, stream, 0, config)


def train(state, last):
    c = state.config
    while state.step < last:
        for group in state.optimizer.param_groups:
            group["lr"] = warmup_cosine(state.step, c["steps"], c["warmup"], c["lr"])
        x, y = state.data.batch(c["block_size"], 16)
        loss = F.cross_entropy(state.model(x).flatten(0, 1), y.flatten())
        state.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(state.model.parameters(), 1.0)
        state.optimizer.step()
        state.step += 1


def run(stop=None):
    """The run of CONFIG; with stop, saved after update stop and finished by a new state loaded from the file."""
    state = build(CONFIG)
    if stop is not None:
        train(state, stop)
        save(CKPT, state)
        state = load(CKPT, build(CONFIG))
    train(state, CONFIG["steps"])
    return state.model


print("lab.checkpoint, restart test after update 200:", restart_test(run, 200))
wider = CONFIG | {"d": 64}
try:  # the checkpoint of a run with d = 48, read by a run whose configuration now says 64
    build(wider).model.load_state_dict(torch.load(CKPT)["model"])
except RuntimeError as error:
    text = " ".join(str(error).split())
    print(f"load_state_dict: {text.count('size mismatch')} size mismatches, the first:")
    print("  " + text[text.index("size mismatch"):text.index("]).") + 3])
try:
    load(CKPT, build(wider))
except ValueError as error:
    print("lab.checkpoint.load:", error)
CKPT.unlink()
