"""A STAND-IN for a model that reads an order's note into JSON, behind a system prompt.
Knobs: KINDS, the share of each kind of note; WRONG, for each prompt and kind, the chance
that a reply is wrong; LOOSE, for each prompt, the chance that a reply ends in a newline;
KEEP, at temperature 1, the chance that a reply keeps its note's difficulty; HOT, the
extra chance of a wrong reply when it draws afresh instead."""
import json
import random

from lab.llm import HarnessModel, StandInBackend

ITEMS = ("pencils", "rulers", "notebooks", "erasers", "maps", "globes")
KINDS = {"plain": 0.75, "dozens": 0.03, "per dozen": 0.22}
WRONG = {"v1": {"plain": 0.03, "dozens": 0.60, "per dozen": 0.04},
         "v2": {"plain": 0.03, "dozens": 0.05, "per dozen": 0.40},
         "v3": {"plain": 0.03, "dozens": 0.05, "per dozen": 0.04},
         "v4": {"plain": 0.03, "dozens": 0.05, "per dozen": 0.04},
         "v5": {"plain": 0.07, "dozens": 0.05, "per dozen": 0.04},
         "v6": {"plain": 0.02, "dozens": 0.05, "per dozen": 0.04}}
LOOSE = {"v1": 0.45, "v2": 0.45, "v3": 0.45, "v4": 0.0, "v5": 0.0, "v6": 0.0}
KEEP, HOT = 0.5, 0.10
BASE = "Read the order note into JSON: item, qty, price in cents each, total, status."
PROMPTS = {"v1": BASE,
           "v2": BASE + " A dozen is 12: multiply by 12.",
           "v3": BASE + " If the note counts the items in dozens, qty is 12 per dozen.",
           "v4": BASE + " If the note counts the items in dozens, qty is 12 per dozen."
                        " Reply with the JSON alone, on one line.",
           "v5": "Note to JSON (item, qty, price, total, status), one line.",
           "v6": None}  # v4 with a worked example, set below
PROMPTS["v6"] = PROMPTS["v4"] + " Example: 3 maps at 120 cents each, paid -> " + json.dumps(
    {"item": "maps", "qty": 3, "price": 120, "total": 360, "status": "paid"})
OTHER = 0.9  # the chance of a wrong reply for a kind of note no prompt was written for
VERSION = {text: name for name, text in PROMPTS.items()}


def order(item, qty, price, status):
    return {"item": item, "qty": qty, "price": price, "total": qty * price, "status": status}


def case(i):
    """(note, target, kind) for generated case i."""
    rng = random.Random(f"case:{i}")
    kind = rng.choices(list(KINDS), list(KINDS.values()))[0]
    item, price = rng.choice(ITEMS), rng.randint(10, 80) * 5
    status, qty = rng.choice(("paid", "refunded")), rng.randint(1, 20)
    if kind == "plain":
        note = f"Order {1000 + i}: {qty} {item} at {price} cents each, {status}."
    elif kind == "dozens":
        dozens = rng.randint(1, 4)
        qty = 12 * dozens
        note = f"Order {1000 + i}: {dozens} dozen {item} at {price} cents each, {status}."
    else:
        note = f"Order {1000 + i}: {qty} {item} at {12 * price} cents a dozen, {status}."
    return note, order(item, qty, price, status), kind


def read(note):
    """What the note says, as the stand-in reads it when it gets it right: (record, kind)."""
    words = note.replace(",", "").rstrip(".").split()
    status, item = words[-1], next(w for w in words if w in ITEMS)
    if "euros" in words:
        qty, price, kind = int(words[2]), round(100 * float(words[5])), "euros"
    elif "dozen" in words[3:4]:
        qty, price, kind = 12 * int(words[2]), int(words[6]), "dozens"
    elif "dozen" in words:
        qty, price, kind = int(words[2]), int(words[5]) // 12, "per dozen"
    else:
        qty, price, kind = int(words[2]), int(words[5]), "plain"
    return order(item, qty, price, status), kind


def broken(r, kind):
    """The wrong reply each kind of note gets."""
    r = dict(r)
    if kind == "plain":
        r["status"] = {"paid": "refunded", "refunded": "paid"}[r["status"]]  # misread
    elif kind == "dozens":
        r["qty"] = r["qty"] // 12  # the dozens counted as items
    elif kind == "per dozen":
        r["price"] *= 12  # the price of a dozen as the price of one
    else:
        r["price"] //= 100  # euros where cents belong
    r["total"] = r["qty"] * r["price"]
    return r


def as_model(version):
    """The feature as a model of Book 11's harness: a stand-in backend of chapter 1."""
    def reply(request, rng):  # rng unused: the stand-in seeds its own draws
        system = {"role": "system", "content": PROMPTS[version]}
        return stand_in([system] + request.messages, request.temperature, request.seed)
    knobs = {"prompt": version, "wrong": WRONG[version], "loose": LOOSE[version]}
    return HarnessModel(StandInBackend(reply, knobs, f"feature-{version}"))


def stand_in(messages, temperature, seed):
    version, note = VERSION[messages[0]["content"]], messages[-1]["content"]
    record, kind = read(note)
    u, p = random.Random(f"u:{note}").random(), WRONG[version].get(kind, OTHER)  # u: how hard
    if temperature > 0:
        draw = random.Random(f"draw:{version}:{note}:{seed}")
        if draw.random() >= KEEP:
            u, p = draw.random(), p + HOT
    wrong = u < p
    text = json.dumps(broken(record, kind) if wrong else record)
    loose = random.Random(f"loose:{note}:{version}").random() < LOOSE[version]
    return text + "\n" if loose else text
