"""A STAND-IN support agent: it looks an order up, then answers. When the order service is
down, it tries again, and again. Each step is priced as an ASSISTANT call on what the step
sends."""
from lab.agent import Answer, Call
from lab.tools import Tool, ToolError, ToolRegistry
from models import PRICES


def registry(down=False):
    def lookup(args):
        if down:
            raise ToolError("order service unavailable, try again")
        return f"order {args['order']}: shipped"
    schema = {"type": "object", "properties": {"order": {"type": "integer"}},
              "required": ["order"], "additionalProperties": False}
    return ToolRegistry([Tool("lookup", "Look an order up.", schema, lookup)])


def agent(order):
    """Look the order up until a result comes back, then answer with it."""
    def policy(messages, schemas):
        last = messages[-1]
        if last["role"] == "tool_result" and last["ok"]:
            return Answer(f"Your {last['content']}.")
        return Call("lookup", {"order": order})
    return policy


def dollars(tr):
    """What the run's steps cost at ASSISTANT's assumed prices."""
    p = PRICES["base"]
    return (tr.input_tokens * p["input"] + tr.output_tokens * p["output"]) / 1e6
