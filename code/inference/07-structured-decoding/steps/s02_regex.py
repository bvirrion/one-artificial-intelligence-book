# An automaton for -?(0|[1-9][0-9]*), by hand: in each state, which character leads where. Missing means "rejected".
START = {"-": "sign", "0": "zero", **{d: "digits" for d in "123456789"}}
SIGN = {"0": "zero", **{d: "digits" for d in "123456789"}}
DIGITS = {d: "digits" for d in "0123456789"}
TABLE = {"start": START, "sign": SIGN, "zero": {}, "digits": DIGITS}
ACCEPT = {"zero", "digits"}


def run(text):
    """The state after reading text, or None as soon as a character has nowhere to go."""
    state = "start"
    for c in text:
        state = TABLE[state].get(c)
        if state is None:
            return None
    return state


for text in ("42", "-7", "0", "007", "-", "4-2", "", "1000000"):
    state = run(text)
    print(f"{text!r:11} ends in {state!s:7} -> {'accepted' if state in ACCEPT else 'rejected'}")
