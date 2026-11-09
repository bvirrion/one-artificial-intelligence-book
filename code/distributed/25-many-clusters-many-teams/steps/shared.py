"""A simulated package index in a few lines: two shared libraries, their versions as source text, and three teams
that depend on them. resolve() picks, for each library, the newest version every requirement allows; load() runs
the chosen sources as modules. Every number a team reports is a real computation on the sample corpus (the
counting baseline's validation loss); the index, the teams and the versions are invented."""
import sys
import types

from lab.data import load_sample

SPLIT = '''def split(tokens, fraction={f}):
    n = int(fraction * len(tokens))
    return tokens[:n], tokens[n:]
'''
SCORE = '''import torch
from common import split


def score(tokens, vocab_size, smoothing=0.1):
    train, val = split(tokens)
    counts = torch.full((vocab_size, vocab_size), smoothing)
    counts.index_put_((train[:-1], train[1:]), torch.ones(len(train) - 1), accumulate=True)
    logp = (counts / counts.sum(dim=1, keepdim=True)).log()
    return -logp[val[:-1], val[1:]].mean().item()
'''
WEEK1 = {"common": {"1.3": ([], SPLIT.format(f=0.9)), "1.4": ([], SPLIT.format(f=0.9))},
         "evalkit": {"2.0": (["common>=1.3"], SCORE)}}
WEEK2 = {"common": {**WEEK1["common"], "1.5": ([], SPLIT.format(f=0.95))},  # "more data to train on"
         "evalkit": WEEK1["evalkit"]}
TEAMS = {"search": ["common==1.4", "evalkit==2.0"],  # pins everything
         "chat": ["common>=1.4", "evalkit"],  # a floor, no ceiling
         "code": ["evalkit"]}  # never names common: it comes through evalkit


def _key(version):
    return tuple(int(x) for x in version.split("."))


def _allows(requirement, name, version):
    for op in ("==", ">="):
        if op in requirement:
            want, bound = requirement.split(op)
            if want != name:
                return True
            return _key(version) == _key(bound) if op == "==" else _key(version) >= _key(bound)
    return True


def resolve(index, requirements):
    """{name: version}: the newest version of each library that every requirement met so far allows."""
    wanted, chosen, todo = list(requirements), {}, list(requirements)
    while todo:
        name = todo.pop(0).split("=")[0].split(">")[0]
        ok = [v for v in index[name] if all(_allows(r, name, v) for r in wanted)]
        if not ok:
            raise ValueError(f"no version of {name} in the index meets {[r for r in wanted if r.startswith(name)]}")
        version = max(ok, key=_key)
        if chosen.get(name) != version:
            chosen[name] = version
            wanted += index[name][version][0]
            todo += index[name][version][0]
    return chosen


def load(index, chosen):
    """Run the chosen sources as modules, dependencies first; returns {name: module}, and leaves sys.modules alone."""
    modules, saved = {}, {name: sys.modules.get(name) for name in chosen}
    try:
        for name in sorted(chosen, key=lambda n: n != "common"):
            module = types.ModuleType(name)
            sys.modules[name] = module
            exec(index[name][chosen[name]][1], module.__dict__)
            modules[name] = module
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
    return modules


TOK, TOKENS = load_sample()


def run(index, team, requirements=None):
    """A team's run on its own third of the corpus: its resolved versions and the score it reports."""
    chosen = resolve(index, requirements or TEAMS[team])
    third = len(TOKENS) // 3
    k = list(TEAMS).index(team)
    return chosen, load(index, chosen)["evalkit"].score(TOKENS[k * third:(k + 1) * third], TOK.vocab_size)
