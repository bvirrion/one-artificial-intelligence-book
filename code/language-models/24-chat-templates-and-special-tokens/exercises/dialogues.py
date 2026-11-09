"""Chapter 24's toy dialogues, made by a seeded generator: a user asks to repeat a colour
or to add two digits, the assistant answers in one word; half the dialogues open with a
system message, and half have a second exchange. The last reply is the one scored."""
import random

COLOURS = ["red", "blue", "green", "yellow", "black", "white", "orange", "purple"]
SYSTEM = "answer in one word"


def exchange(rng):
    """One request and its answer."""
    if rng.random() < 0.5:
        colour = rng.choice(COLOURS)
        return f"repeat {colour}", colour
    a, b = rng.randrange(10), rng.randrange(10)
    return f"add {a} and {b}", str(a + b)


def make(n, seed):
    """n dialogues: lists of {"role", "content"} messages, the assistant's last."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        messages = [{"role": "system", "content": SYSTEM}] if rng.random() < 0.5 else []
        for _ in range(1 + (rng.random() < 0.5)):
            ask, answer = exchange(rng)
            messages += [{"role": "user", "content": ask},
                         {"role": "assistant", "content": answer}]
        out.append(messages)
    return out


def kind(messages):
    """The scored request's kind: repeat or add."""
    return messages[-2]["content"].split()[0]
