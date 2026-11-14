import json

from feature import PROMPTS, case, stand_in  # STAND-IN: its knobs are printed in feature.py


def extract(note, version="v1", temperature=0.0, seed=0):
    """The feature: an order's note in, a record out, through a system prompt."""
    messages = [{"role": "system", "content": PROMPTS[version]},
                {"role": "user", "content": note}]
    return json.loads(stand_in(messages, temperature, seed))


print("prompt v1:", PROMPTS["v1"])
for i in range(3):
    note, target, kind = case(i)
    print(note)
    print("  ->", extract(note))
