"""A STAND-IN for a model retrying a failed call, acting only on what the error says: a value
it suggests, else the fields it names, else every field, with general repairs in a seeded
order."""
import random
import re

REPAIRS = {"digits only": lambda v: "".join(c for c in v if c.isdigit()),
           "no plural": lambda v: v[:-1] if v.endswith("s") else v,
           "capital": lambda v: v[:1].upper() + v[1:].lower(),
           "lower case": str.lower, "no spaces": lambda v: v.replace(" ", ""),
           "no sign": lambda v: v.strip("#")}


def candidates(args, error, seed=0):
    """The retries, in order: (field, new value)."""
    named = [f for f in args if f in error or repr(args[f]) in error] or list(args)
    out = [(f, m.group(1)) for m in re.finditer(r"did you mean '([^']*)'", error)
           for f in named if repr(args[f]) in error]
    order = list(REPAIRS)
    random.Random(seed).shuffle(order)
    for f in named:
        for r in order:
            value = REPAIRS[r](str(args[f]))
            value = int(value) if f == "number" and value.isdigit() else value
            if value != args[f] and (f, value) not in out:
                out.append((f, value))
    return out


def recover(registry, tool, args, error, seed=0, cap=10):
    """Retries until a call succeeds: how many, or None when cap or the candidates run out."""
    for tries, (field, value) in enumerate(candidates(args, error, seed)[:cap], 1):
        if registry.call(tool, {**args, field: value}).ok:
            return tries
    return None
