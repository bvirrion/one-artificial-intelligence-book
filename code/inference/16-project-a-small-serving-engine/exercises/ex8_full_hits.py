"""How often does a generated trace send a prompt whose every block is already cached, the case that s04's bug
gets wrong? An infinite cache, filled in arrival order, keyed by the worker's chained FNV-1a hash."""
from lab.trace import agent_trace, chat_trace, prompt_tokens

B, BASIS, PRIME = 16, 14695981039346656037, 1099511628211


def hashes(ids):
    out, h = [], BASIS
    for b in range(len(ids) // B):
        for t in ids[b * B:(b + 1) * B]:
            h = ((h ^ t) * PRIME) % 2**64
        out.append(h)
    return out


for name, trace in (("chat, 40 s at 4", chat_trace(40.0, 4.0, seed=3)),
                    ("chat, 600 s at 4", chat_trace(600.0, 4.0, seed=8)),
                    ("agent, 600 s, 20 sessions", agent_trace(600.0, 20, seed=8))):
    seen, boundary, full, some = set(), 0, 0, 0
    for r in sorted(trace, key=lambda r: r.t):
        h = hashes(prompt_tokens(r))
        boundary += r.prompt % B == 0
        full += r.prompt % B == 0 and bool(h) and all(x in seen for x in h)
        some += any(x in seen for x in h)
        seen.update(h)
    print(f"{name:26} {len(trace):5} requests: some block cached {some:5}, prompt on a block boundary "
          f"{boundary:4}, every block cached {full}")
