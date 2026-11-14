"""One turn of the support agent, timed as spans on a simulated clock: the model plans, the
desk's tools run, then the model answers, its tokens arriving one by one. The model is a
STAND-IN with ASSUMED latencies; the glue is the agent's own work around each model call."""
from desk import sequential

PLAN = 0.80        # seconds until the model returns its tool calls
FIRST = 0.50       # seconds until the answer's first token
PER_TOKEN = 0.025  # seconds for each later token: 40 a second
TOKENS = 60        # tokens in the answer
GLUE = 0.02        # seconds to build a prompt or parse a reply, around each model call


def turn(lat, schedule=sequential):
    """The turn's spans as (name, kind, start, end), kind model, tool or glue."""
    spans = [("prompt", "glue", 0.0, GLUE), ("plan", "model", GLUE, GLUE + PLAN),
             ("parse", "glue", GLUE + PLAN, 2 * GLUE + PLAN)]
    t0 = spans[-1][3]
    tools = schedule(lat)
    spans += [(n, "tool", t0 + s, t0 + e) for n, (s, e) in tools.items()]
    t = max(e for _, _, _, e in spans) + GLUE
    spans.append(("prompt", "glue", t - GLUE, t))
    spans.append(("answer", "model", t, t + FIRST + (TOKENS - 1) * PER_TOKEN))
    return spans


def first_token(spans):
    """When the answer's first token reaches the user."""
    return next(s for name, _, s, _ in spans if name == "answer") + FIRST
