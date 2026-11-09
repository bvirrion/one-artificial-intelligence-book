from lab.trace import BLOCK, agent_trace, chat_trace


def hit_rates(trace):
    """An unlimited cache: the share of requests that find a block, and of tokens found."""
    seen, any_hit, found, tokens = set(), 0, 0, 0
    for r in trace:
        run = 0
        while run < len(r.prefix) and r.prefix[run] in seen:  # a block counts after its prefix
            run += 1
        any_hit, found, tokens = any_hit + (run > 0), found + run * BLOCK, tokens + r.prompt
        seen.update(r.prefix)
    return any_hit / len(trace), found / tokens


TRACES = {  # generated, 30 minutes each; the rows differ only in the generator's parameters
    "chat, 3 turns, 3 systems": chat_trace(1800, 2.0, block=2048),
    "chat, 1 turn, 3 systems": chat_trace(1800, 2.0, block=2048, turns=1.0),
    "chat, 6 turns, 3 systems": chat_trace(1800, 2.0, block=2048, turns=6.0),
    "chat, 1 turn, 1 system": chat_trace(1800, 2.0, block=2048, turns=1.0, systems=1),
    "agent, 120 sessions": agent_trace(1800, 120, block=2048),
}
print("trace                       requests  hit, counted in requests  in prompt tokens")
for name, trace in TRACES.items():
    by_request, by_token = hit_rates(trace)
    print(f"{name:27} {len(trace):8} {by_request:25.1%} {by_token:17.1%}")
