import io
import multiprocessing
import os

import torch
from lab.corpus import load_corpus
from lab.gpt import GPT, GPTConfig
from lab.runcache import cache_dir

corpus = load_corpus("base")
torch.manual_seed(1)
model = GPT(GPTConfig(corpus.tok.vocab_size, d=48, heads=4, layers=2, block_size=64))
PATH = cache_dir() / "pretraining-13" / "latest.pt"


def checkpoint(step):
    """The bytes torch.save writes for the model at an update."""
    buffer = io.BytesIO()
    torch.save({"model": model.state_dict(), "step": step}, buffer)
    return buffer.getvalue()


def plain_save(data, path, die_at=None):
    """Write the bytes over the file, 64 KB at a time; with die_at, the process is killed at that byte."""
    with open(path, "wb") as f:
        for i in range(0, len(data), 65_536):
            if die_at is not None and i >= die_at:
                os._exit(9)  # killed: no exception, no cleanup
            f.write(data[i:i + 65_536])
            f.flush()


def atomic_save(data, path, die_at=None):
    """Write the bytes to a temporary file, then rename it over the checkpoint."""
    tmp = path.with_name(path.name + ".tmp")
    plain_save(data, tmp, die_at)
    os.replace(tmp, path)


for save in (plain_save, atomic_save):
    save(checkpoint(100), PATH)  # a good checkpoint of update 100
    new = checkpoint(200)
    child = multiprocessing.get_context("fork").Process(target=save, args=(new, PATH, len(new) // 2))
    child.start()
    child.join()  # the job saving update 200 is killed halfway through the file
    try:
        result = f"loads, update {torch.load(PATH)['step']}"
    except RuntimeError as error:
        result = f"raises RuntimeError: {str(error)[:82].strip()}"
    print(f"{save.__name__:<12} killed at byte {len(new) // 2:,} of {len(new):,}: the checkpoint {result}")
PATH.unlink()
PATH.with_name(PATH.name + ".tmp").unlink()  # the half-written temporary file the killed job left
