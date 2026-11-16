"""Ch. 25's two generators, trained on the canonical strings and the graphs of the random
split's training molecules.

    CharModel: a one-layer GRU over the characters of the strings
    chars(steps=4000) -> CharModel (cached); sample_strings(model, n, seed) -> list of str
    Grower(graphs): counts made on the training graphs; .grow(seed) -> a Graph built atom
        by atom, every choice masked by the valences
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from lab import molgraphs
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mols  # noqa: E402
import runs  # noqa: E402

VOCAB = "^$CNO=()123456789"                 # ^ starts a string, $ ends it
SOURCES = (Path(__file__), *runs.SOURCES, Path(runs.__file__))


class CharModel(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.embed, self.gru = nn.Embedding(len(VOCAB), d), nn.GRU(d, d, batch_first=True)
        self.out = nn.Linear(d, len(VOCAB))

    def forward(self, tokens, state=None):
        h, state = self.gru(self.embed(tokens), state)
        return self.out(h), state


def _training_strings():
    train, _ = runs.splits()["random"]
    names = runs.canonical()
    return [names[i] for i in train]


def _encode(strings):
    width = max(map(len, strings)) + 2
    out = np.full((len(strings), width), VOCAB.index("$"))
    for k, s in enumerate(strings):
        out[k, :len(s) + 1] = [VOCAB.index(c) for c in "^" + s]
    return torch.tensor(out)


def _fit(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    data = _encode(_training_strings())
    torch.manual_seed(0)
    model, g = CharModel(), torch.Generator().manual_seed(0)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(settings["steps"]):
        x = data[torch.randint(0, len(data), (64,), generator=g)]
        logits, _ = model(x[:, :-1])
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    stem = _stem(settings)
    atomic_save(model.state_dict(), cache_dir() / f"{stem}.pt")
    atomic_json({"seconds": time.perf_counter() - begin, "loss": float(loss)},
                cache_dir() / f"{stem}.json")


def _stem(settings):
    key = fingerprint(*SOURCES, sorted(settings.items()), torch.__version__)
    return "vrs-molchars-" + key


def chars(steps=4000):
    settings = {"steps": steps}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    model = CharModel()
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    return model.eval()


def sample_strings(model, n, seed=0, temperature=1.0, longest=60):
    """n strings, one character at a time, each drawn from the model's next-character
    distribution, until "$" or `longest` characters."""
    g = torch.Generator().manual_seed(seed)
    token = torch.full((n, 1), VOCAB.index("^"))
    out, state, done = [[] for _ in range(n)], None, torch.zeros(n, dtype=torch.bool)
    with torch.no_grad():
        for _ in range(longest):
            logits, state = model(token, state)
            p = (logits[:, -1] / temperature).softmax(-1)
            token = torch.multinomial(p, 1, generator=g)
            for k in np.flatnonzero(~done.numpy()):
                if VOCAB[token[k, 0]] == "$":
                    done[k] = True
                else:
                    out[k].append(VOCAB[token[k, 0]])
            if done.all():
                break
    return ["".join(s) for s in out]


class Grower:
    """A molecule grown atom by atom: a size, a first atom, then each new atom joined to an
    atom that still has a free valence, its element and bond drawn given that atom's element,
    then up to two rings closed between atoms four or five bonds apart. Every choice is
    drawn from counts made on the training graphs, after the choices the valences forbid
    are removed: nothing it builds can break a valence."""

    def __init__(self, graphs):
        e = len(molgraphs.ELEMENTS)
        self.first, self.size, self.rings = np.ones(e), np.zeros(16), np.ones(3)
        self.child = np.ones((e, e, 2))                # an atom's element -> (element, bond)
        el = {a: k for k, a in enumerate(molgraphs.ELEMENTS)}
        for g in graphs:
            self.first[el[g.atoms[0]]] += 1
            self.size[min(g.n, 15)] += 1
            self.rings[min(molgraphs.ring_count(g), 2)] += 1
            for a, b, o in g.bonds:
                self.child[el[g.atoms[a]], el[g.atoms[b]], o - 1] += 1
                self.child[el[g.atoms[b]], el[g.atoms[a]], o - 1] += 1

    def grow(self, seed):
        rng, names = np.random.default_rng(seed), molgraphs.ELEMENTS
        atoms, bonds = [names[rng.choice(3, p=self.first / self.first.sum())]], []
        n = rng.choice(16, p=self.size / self.size.sum())
        while len(atoms) < n:
            open_ = [i for i in range(len(atoms)) if mols.free(atoms, bonds, i) > 0]
            if not open_:
                break
            u = open_[rng.integers(len(open_))]
            w = self.child[names.index(atoms[u])].copy()
            for k, e in enumerate(names):
                if e != "C" and atoms[u] != "C":
                    w[k] = 0                              # mask: N and O bond to C only
                if mols.free(atoms, bonds, u) < 2:
                    w[k, 1] = 0                           # mask: no room for a double bond
            k, o = divmod(rng.choice(w.size, p=w.ravel() / w.sum()), 2)
            atoms.append(names[k])
            bonds.append((u, len(atoms) - 1, o + 1))
        for _ in range(rng.choice(3, p=self.rings / self.rings.sum())):
            d = molgraphs._distances(len(atoms), bonds)
            pairs = [(i, j) for i in range(len(atoms)) for j in range(i + 1, len(atoms))
                     if d[i, j] in (4, 5) and mols.free(atoms, bonds, i) > 0
                     and mols.free(atoms, bonds, j) > 0 and "C" in (atoms[i], atoms[j])]
            if pairs:
                bonds.append((*pairs[rng.integers(len(pairs))], 1))
        return molgraphs.Graph(atoms, np.array(sorted(bonds), int).reshape(-1, 3))


if __name__ == "__main__":
    _fit(json.loads(sys.argv[1]))
