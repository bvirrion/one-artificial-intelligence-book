"""Ch. 5's helper for BASE's neurons: activations over held-out windows, and how to print the
context of one activation."""
import torch
from lab.interp import run_with_cache


@torch.no_grad()
def neuron_acts(model, corpus, block=2, windows=256, seed=1):
    """(acts (windows * T, neurons), ids (windows, T), domain of each window): the neurons
    after the GELU of `block`, on held-out windows drawn with `seed`."""
    T = model.cfg.block_size
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(len(corpus.val) - T, (windows,), generator=g)
    ids = torch.stack([corpus.val[s : s + T] for s in starts.tolist()])
    acts = torch.cat([run_with_cache(model, ids[i : i + 32], [f"neurons.{block}"])[1][
        f"neurons.{block}"] for i in range(0, windows, 32)])
    spans = [s for s in corpus.domains if s.split == "val"]
    domain = [next(s.domain for s in spans if s.start <= int(a) < s.end) for a in starts]
    return acts.reshape(-1, acts.shape[-1]), ids, domain


def context(tok, ids, row, before=8):
    """The text before activation `row` and, in brackets, its token."""
    w, p = divmod(row, ids.shape[1])
    left = tok.decode(ids[w, max(0, p - before) : p].tolist())
    return f"{left!r} [{tok.decode([int(ids[w, p])])!r}]"
