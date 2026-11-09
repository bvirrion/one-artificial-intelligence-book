"""The chapter's helper: the series' GPT in a small size, a training loop, ten planted bugs in the two, and a harness
that runs a suite of tests against each bug and counts the ones it catches."""
import inspect
import sys
import types

import loop
import torch
from lab import gpt
from lab.data import DATA, load_sample
from lab.runcache import atomic_save, cache_dir
from lab.tokenizer import Tokenizer

CFG = gpt.GPTConfig(vocab_size=64, d=32, heads=4, layers=2, block_size=16)


def mutate(module, old, new):
    """A copy of `module` with the one occurrence of `old` in its source replaced by `new`."""
    source = inspect.getsource(module)
    if source.count(old) != 1:
        raise ValueError(f"{old!r} occurs {source.count(old)} times in {module.__name__}, not once")
    name = f"{module.__name__}_mutant_{abs(hash((old, new)))}"
    mutant = types.ModuleType(name)
    mutant.__file__ = module.__file__
    sys.modules[name] = mutant  # dataclasses look their module up by name
    exec(compile(source.replace(old, new), module.__file__, "exec"), mutant.__dict__)
    return mutant


MUTANTS = [  # (name, module, the text that changes, what it becomes)
    ("no mask", gpt, '        scores = scores.masked_fill(self.future[:T, :T], float("-inf"))\n', ""),
    ("mask hides the token itself", gpt, "torch.triu(one, diagonal=1)", "torch.triu(one, diagonal=0)"),
    ("scores not scaled", gpt, " / self.head_d**0.5", ""),
    ("softmax over the wrong axis", gpt, "scores.softmax(dim=-1)", "scores.softmax(dim=-2)"),
    ("heads split wrongly", gpt, "x.view(B, T, self.heads, self.head_d).transpose(1, 2)",
     "x.reshape(B, self.heads, T, self.head_d)"),
    ("no residual around attention", gpt, "x = x + self.attention(self.norm1(x))", "x = self.attention(self.norm1(x))"),
    ("initial weights too large", gpt, "def init_weights(module, std=0.02)", "def init_weights(module, std=1.0)"),
    ("positions ignored", gpt, "x = self.token(ids) + self.position(where)", "x = self.token(ids)"),
    ("targets not shifted", loop, "tokens[s + 1:s + block + 1]", "tokens[s:s + block]"),
    ("gradients never cleared", loop, "        opt.zero_grad()\n", ""),
]


def subjects():
    """(name, gpt module, training function) for the original and every mutant."""
    yield "original", gpt, loop.train_steps
    for name, module, old, new in MUTANTS:
        mutant = mutate(module, old, new)
        yield name, (mutant if module is gpt else gpt), (mutant.train_steps if module is loop else loop.train_steps)


def grade(suite):
    """{mutant: [names of the tests that failed on it]}; the suite must pass on the original."""
    caught = {}
    for name, model_module, train in subjects():
        failed = []
        for test in suite:
            try:
                test(model_module, train)
            except Exception:  # an assertion or a crash: either way the bug is caught
                failed.append(test.__name__)
        if name == "original":
            assert not failed, f"the suite fails on the original code: {failed}"
        else:
            caught[name] = failed
    return caught


def show(caught):
    for name, failed in caught.items():
        print(f"  {name:29s} {'caught by ' + ', '.join(failed) if failed else 'survives'}")
    print(f"caught {sum(map(bool, caught.values()))} of {len(caught)}")


def _tokens():
    """The sample corpus as token ids modulo 64, a corpus of 64 symbols for a model of 64. Tokenising takes seconds,
    and every rank and trainer of the chapter is a new process, so the ids are kept in the lab's cache."""
    path = cache_dir() / "dt24-tokens.pt"
    if not path.exists():
        atomic_save(load_sample()[1] % CFG.vocab_size, path)
    return torch.load(path)


tok = Tokenizer.load(DATA / "merges_512.json")
TOKENS = _tokens()
