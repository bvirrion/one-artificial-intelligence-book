import random
import re
from collections import Counter

from client import MIX, STYLE, WRITTEN
from traffic import CLERK, CLIENTS, HOLDOUT, KEY, week


def shares(d):  # a dict's items on one line
    return ", ".join(f"{k} {v}" for k, v in d.items())


key = shares(KEY["mix"])
print(f"STAND-IN, seeded: {CLIENTS} clients; the first 100, key accounts: {key};")
print(f"  the others: {shares(MIX)};")
print(f"  ids written {shares(dict(zip(WRITTEN, STYLE, strict=True)))};")
print(f"  {HOLDOUT} of clients held out; a clerk spends {CLERK} minutes on a message")
ANSWERS = {  # the customer's answers when asked: a STAND-IN table
    "What do clients write to the help desk about?": "Mostly where their shipment is.",
    "How do they name the shipment?": "By its number, SH-12345.",
    "What could be answered without a clerk?": "The status, and what the help pages say.",
    "What must never happen?": "A wrong status: clients plan their trucks on it.",
    "How many messages can the clerks take?": "Four in ten, at most.",
}
for question, answer in ANSWERS.items():
    print(f"Q: {question}\n   {answer}")
sample = random.Random(1).sample(week(0), 30)  # thirty of last month's messages, read
print("a random sample of 30:", dict(Counter(kind for _, _, kind, _ in sample)))
FORMS = (("SH-n", r"SH-\d"), ("SH n", r"SH \d"), ("shipment n", r"shipment \d"), ("n", r"\d"))
forms = Counter(next(f for f, p in FORMS if re.search(p, t))
                for _, t, kind, _ in sample if kind == "status")
print("  ids written:", dict(forms))
for _, text, kind, _ in sample[:4]:
    print(f"  {kind:6} {text}")
