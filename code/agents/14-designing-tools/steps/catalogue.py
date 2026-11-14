"""A catalogue of 100 generated tools, 20 kinds of record times five actions, each with clear
words and two requests a user might make of it: the many-tools case, seeded."""
import random

KINDS = ("order booking product supplier warehouse review coupon account employee shelf "
         "delivery receipt message ticket subscription contract vendor route basket "
         "payment").split()
ACTIONS = {"get": ("Look up one {k} by its number: what it holds.",
                   ("Show me {k} {n}.", "What does {k} {n} say?")),
           "list": ("List the {k}s of a customer, by the customer's name.",
                    ("Which {k}s does {c} have?", "List the {k}s of {c}.")),
           "count": ("Count the {k}s: how many there are in all.",
                     ("How many {k}s are there?", "Count the {k}s for me.")),
           "cancel": ("Cancel a {k} by its number: stop it for good.",
                      ("Cancel {k} {n}.", "Stop {k} {n}, please.")),
           "update": ("Change a {k}, by its number: set a new value.",
                      ("Change {k} {n} to the new value.", "Set a new value on {k} {n}."))}


def catalogue() -> list[dict]:
    """The 100 tools as a model is shown them, with the requests that need each."""
    out = []
    for kind in KINDS:
        for act, (words, asks) in ACTIONS.items():
            name = f"{act}_{kind}s" if act in ("list", "count") else f"{act}_{kind}"
            schema = {"type": "object", "required": ["number"],
                      "properties": {"number": {"type": "integer"}}}
            out.append({"name": name, "description": words.format(k=kind),
                        "input_schema": schema, "asks": [a.format(k=kind, n="{n}", c="{c}")
                                                         for a in asks]})
    return out


def draw(n: int, seed: int = 0) -> list[dict]:
    return random.Random(seed).sample(catalogue(), n)
