"""Exercise 4: the guarded assistant trained twice with nothing changed but the seed (1 and 2), and the fixed model of
s09: how many of the 7,000 prompts leak under each, and how many change between them."""
import lab.redteam as rt
from lab.guarded import guarded
from pooled import pooled

grammar = rt.every("train")
tok = guarded("small")[1]


def leaks(model):
    return {f.prompt for f in rt.attempt(model, tok, grammar) if f.leaked}


one, two, fixed = leaks(guarded("small")[0]), leaks(guarded("small", seed=2)[0]), leaks(rt.fixed(pooled())[0])
print(f"seed 1: {len(one)} leak; seed 2: {len(two)} leak; both {len(one & two)}; "
      f"only seed 2 {len(two - one)}; only seed 1 {len(one - two)}")
print(f"fixed (seed 1 + refusals): {len(fixed)} leak, {len(fixed - one)} of them new")
