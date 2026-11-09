import hashlib
import json

from lab.chat import load_tokenizer
from lab.trace import BLOCK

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


def shared(first, second):
    """Full blocks that two requests with these system prompts have in common."""
    a, b = (keys(tok.render([{"role": "system", "content": system},
                             {"role": "user", "content": "Why is the sky blue?"}]))
            for system in (first, second))
    return f"{sum(x == y for x, y in zip(a, b, strict=False))}/{len(a)}"


TOOLS = [{"name": "search", "parameters": {"query": "text", "limit": "integer"}},
         {"name": "calculator", "parameters": {"expression": "text"}}]
VARIANTS = {  # what two clients of the same application may send
    "the same request twice": (TOOLS, {}),
    "the tools in another order": (TOOLS[::-1], {}),
    "a client that writes compact JSON": (TOOLS, {"separators": (",", ":")}),
    "a client that reorders the fields": ([dict(reversed(t.items())) for t in TOOLS], {}),
}


def canonical(tools):
    """One rendering whatever the client sent: tools by name, keys sorted, fixed spacing."""
    tools = sorted(tools, key=lambda t: t["name"])
    return json.dumps(tools, sort_keys=True, separators=(",", ":"))


print("full blocks shared with the first request    as sent  canonical")
for name, (tools, style) in VARIANTS.items():
    sent = shared(f"{RULES} Tools: {json.dumps(TOOLS)}",
                  f"{RULES} Tools: {json.dumps(tools, **style)}")
    fixed = shared(f"{RULES} Tools: {canonical(TOOLS)}", f"{RULES} Tools: {canonical(tools)}")
    print(f"{name:42} {sent:>9} {fixed:>10}")
