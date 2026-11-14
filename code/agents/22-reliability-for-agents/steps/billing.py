"""The billing task: charge each invoice, then mail its receipt. Tools over the service, which
retry a lost reply, and a STAND-IN policy that works through the invoices in order."""
import random

from lab.agent import Answer, Call
from lab.tools import Tool, ToolRegistry
from services import Lost

WORDS = ("Thank you, paid:", "Receipt for", "Payment received for")


def invoices(n, seed=0):
    rng = random.Random(seed)
    return [(f"inv-{i:04d}", f"{rng.randrange(500, 20_000, 100)} cents")
            for i in range(1, n + 1)]


def retrying(send, tries=3):
    """send(attempt) until a reply comes back, at most tries times; then the last Lost."""
    for attempt in range(tries):
        try:
            return send(attempt)
        except Lost:
            if attempt == tries - 1:
                raise
    return None


def tools(service, key=None, tries=3, stamp=None):
    """charge and mail; key(kind, invoice, attempt) is the idempotency key, None for none;
    stamp() is a time the mail tool adds to its reply."""
    def make(kind, field):
        def fn(args):
            who, what = args["invoice"], args[field]
            reply = retrying(lambda a: service.request(
                kind, who, what, key(kind, who, a) if key else None), tries)
            return f"{reply} at {stamp():.6f}" if stamp and kind == "mail" else reply
        props = {"invoice": {"type": "string"}, field: {"type": "string"}}
        schema = {"type": "object", "properties": props, "required": list(props),
                  "additionalProperties": False}
        return Tool(kind, f"{kind} for one invoice", schema, fn, "external")
    return ToolRegistry([make("charge", "amount"), make("mail", "text")])


class Biller:
    """Charge, then mail, each invoice in order; a call whose result is an error is made
    again. done counts the calls finished; a receipt's wording is drawn once, from rng."""
    def __init__(self, todo, seed=0, done=0):
        self.plan = [(kind, inv, cents) for inv, cents in todo for kind in ("charge", "mail")]
        self.done, self.rng, self.texts = done, random.Random(seed), {}

    def __call__(self, messages, schemas):
        self.observe(messages)
        return self.act()

    def observe(self, messages):
        last = messages[-1]
        if last["role"] == "tool_result" and last["ok"]:
            self.done += 1

    def act(self):
        if self.done == len(self.plan):
            return Answer(f"{len(self.plan) // 2} invoices charged and mailed")
        kind, inv, cents = self.plan[self.done]
        if kind == "charge":
            return Call("charge", {"invoice": inv, "amount": cents})
        text = self.texts.setdefault(self.done, f"{self.rng.choice(WORDS)} {inv}, {cents}")
        return Call("mail", {"invoice": inv, "text": text})
