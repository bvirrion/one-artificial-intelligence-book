import json
import re
import textwrap

from writer import ORDERS, ask

replies = [ask(o, i) for i, o in enumerate(ORDERS)]  # STAND-IN writer, its rates in MODES


def greedy(text):
    return json.loads(re.search(r"\{.*\}", text, re.S).group())  # first { to the last }


def lazy(text):
    return json.loads(re.search(r"\{.*?\}", text, re.S).group())  # first { to the next }


def decode(text):
    """The JSON value that starts at the first {, and nothing after it."""
    return json.JSONDecoder().raw_decode(text, text.index("{"))[0]


print(textwrap.fill(next(t for t, mode in replies if mode == "prose around"), 90))
for name, extract in (("json.loads", json.loads), ("greedy", greedy), ("lazy", lazy),
                      ("decode", decode)):
    ok, prose = 0, 0
    for text, mode in replies:
        try:
            extract(text)
            ok, prose = ok + 1, prose + (mode == "prose around")
        except (json.JSONDecodeError, AttributeError, ValueError):
            pass
    print(f"{name:10} parses {ok:4} of 1000; of the 7 with prose around, {prose}")
