import hashlib

from lab.chat import load_tokenizer
from lab.trace import BLOCK, Request, chain, chat_trace

tok = load_tokenizer()
RULES = ("You answer questions about the natural sciences. Answer as a textbook would: "
         "define every term you use, give one worked example, and end with a question.")


def keys(ids):
    """The chained key of every full block, as in the previous listing."""
    out, h = [], ""
    for i in range(len(ids) // BLOCK):
        h = hashlib.sha256((h + repr(ids[i * BLOCK:(i + 1) * BLOCK])).encode()).hexdigest()
        out.append(h)
    return out


def shared(system):
    """Full blocks that two requests sent at 14:03:12 and 14:03:13 have in common."""
    a, b = (keys(tok.render([{"role": "system", "content": system(clock)},
                             {"role": "user", "content": "Why is the sky blue?"}]))
            for clock in ("14:03:12", "14:03:13"))
    return f"{sum(x == y for x, y in zip(a, b, strict=False))} of {len(a)} blocks shared"


print("time on the first line:", shared(lambda clock: f"It is {clock}. " + RULES))
print("time on the last line: ", shared(lambda clock: RULES + f" It is {clock}."))

trace = chat_trace(1800, 2.0, block=2048)
dated = [Request(r.t, r.prompt, r.output, prefix=[chain(int(r.t), str(h)) for h in r.prefix])
         for r in trace]  # each block's key now depends on the second the request was sent in
for name, t in (("as generated", trace), ("dated to the second", dated)):
    seen, found = set(), 0
    for r in t:
        found += next((i for i, h in enumerate(r.prefix) if h not in seen), len(r.prefix))
        seen.update(r.prefix)
    print(f"{name:20} {found * BLOCK / sum(r.prompt for r in t):6.1%} of prompt tokens found")
