"""The generated traces and the cache arithmetic the exercises share with s05, s08 and s09."""
from lab.trace import BLOCK, agent_trace, chat_trace


def chat(**kw):
    return chat_trace(1800, 2.0, block=2048, **kw)


def agent():
    return agent_trace(1800, 120, block=2048)


def leading(prefix, alive):
    """The number of leading blocks of prefix for which alive(h) holds."""
    return next((i for i, h in enumerate(prefix) if not alive(h)), len(prefix))


def tokens(trace):
    return sum(r.prompt for r in trace)


__all__ = ["BLOCK", "chat", "agent", "leading", "tokens"]
