"""The Biller as a model behind lab.llm's interface: a STAND-IN backend that reads the
conversation it is sent and answers with the next call. Its reply depends only on the request,
so a REPLAY of its responses can stand in for it."""
from billing import WORDS
from lab.agent import Call
from lab.llm import Response, StandInBackend, Usage


def biller_model(todo, calls=None):
    """calls, a list, counts the requests the stand-in answers."""
    plan = [(kind, inv, cents) for inv, cents in todo for kind in ("charge", "mail")]

    def fn(req, rng):
        if calls is not None:
            calls.append(1)
        done = sum(m["role"] == "tool_result" and not m["content"].startswith("error")
                   for m in req.messages)
        used = Usage(sum(len(m["content"].split()) + 2 for m in req.messages), 12)
        if done == len(plan):
            return Response(f"{len(todo)} invoices charged and mailed", [], "end", used)
        kind, inv, cents = plan[done]
        args = ({"invoice": inv, "amount": cents} if kind == "charge"
                else {"invoice": inv, "text": f"{rng.choice(WORDS)} {inv}, {cents}"})
        return Response("", [Call(kind, args, f"c{done}")], "tool_call", used, 0.0, "biller")
    return StandInBackend(fn, {"seed": 0, "invoices": len(todo)}, "biller")
