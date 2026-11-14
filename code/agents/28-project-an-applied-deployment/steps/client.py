"""A STAND-IN, seeded, its knobs printed: chapter 26's freight customer, a new problem, its
clients' messages to the help desk, and the tracking table. GENERATED here, no download."""
import random

FAQ = {"claims": "To claim for damage, send photos of the parcel within 7 days of delivery.",
       "customs": "A shipment held at customs waits for the receiver's import papers.",
       "address": "A delivery address can be changed until the shipment is in transit.",
       "pickup": "Pickups booked before noon are collected the same working day.",
       "invoice": "Invoices are sent on the first working day of each month."}
ASKED = {"claims": ("How do I claim for a damaged parcel?", "My box arrived broken!"),
         "customs": ("Why is my shipment stuck at customs?", "What papers do you need?"),
         "address": ("Can I change the delivery address?", "I moved, can you redirect it?"),
         "pickup": ("When are pickups collected?", "If I book now, when do you come?"),
         "invoice": ("When do you send invoices?", "I have not had my invoice for March.")}
OTHER = ("I want to cancel my contract.", "Your driver was rude to me.",
         "Please call me back about invoice {n}.", "Can you quote for 40 pallets to Riga?")
STATUSES = ("booked", "in transit", "at customs", "delivered", "exception")
MIX = {"status": 0.55, "faq": 0.25, "other": 0.20}  # what a sample of last month showed
WRITTEN = ("SH-{n}", "SH {n}", "shipment {n}", "{n}")  # how clients write a shipment's id
STYLE = (0.80, 0.10, 0.07, 0.03)  # how often each is written


def tracking(seed=0):
    rng = random.Random(f"tracking:{seed}")
    weights = (20, 45, 10, 20, 5)  # shares of the statuses, in per cent
    return {f"SH-{n}": rng.choices(STATUSES, weights)[0] for n in range(10000, 20000)}


def message(client, i, seed=0, style=STYLE, mix=MIX):
    """Client's i-th message: (text, kind, target): a shipment id, a FAQ key, or None."""
    rng = random.Random(f"message:{seed}:{client}:{i}")
    kind = rng.choices(list(mix), list(mix.values()))[0]
    if kind == "faq":
        key = rng.choice(list(FAQ))
        return rng.choice(ASKED[key]), kind, key
    n = rng.randrange(10000, 20000)
    if kind == "other":
        return rng.choice(OTHER).format(n=n), kind, None
    written = rng.choices(WRITTEN, style)[0].format(n=n)
    return rng.choice(("Where is {}?", "Any news on {} please", "Has {} left yet?")).format(
        written), kind, f"SH-{n}"
