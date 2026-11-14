import json
import textwrap
from collections import Counter

from writer import MODES, ORDERS, ask, note

replies = [ask(o, i) for i, o in enumerate(ORDERS)]  # STAND-IN writer, its rates in MODES
print(textwrap.fill(note(ORDERS[0]), 90))
print(textwrap.fill(replies[0][0], 90))
parsed, seen = Counter(), Counter(mode for _, mode in replies)
for text, mode in replies:
    try:
        json.loads(text)
        parsed[mode] += 1
    except json.JSONDecodeError:
        pass
print(f"json.loads parses {sum(parsed.values())} of {len(replies)} replies")
for mode in [None, *MODES]:
    print(f"  {mode or 'correct':15} {seen[mode]:4} replies, {parsed[mode]:4} parse")
bad = next(text for text, mode in replies if mode == "trailing comma")
print("...", bad[-50:])
json.loads(bad)
