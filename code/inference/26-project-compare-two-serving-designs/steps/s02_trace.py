"""One trace for every run: 40 s of generated chat, agents in its second half. Fixed seeds."""
from dataclasses import replace

from lab.trace import agent_trace, chat_trace, describe

SECONDS, RATE = 40.0, 6.0  # chat_trace's rate; describe() gives the rate that results


def make(rate=RATE, seconds=SECONDS):
    """Chat sessions of about five turns, 4 s apart; agents from the middle, renumbered."""
    chat = chat_trace(seconds, rate, seed=26, think=4.0, turns=5.0)
    agents = agent_trace(seconds / 2, round(2 * rate), seed=27)
    agents = [replace(r, t=r.t + seconds / 2, session=1000 + r.session) for r in agents]
    return sorted(chat + agents, key=lambda r: r.t)


def assign(trace):
    """The engine of each request, 0 or 1, under each design."""
    return {"A": [i % 2 for i in range(len(trace))], "B": [r.session % 2 for r in trace]}


TRACE = make()

if __name__ == "__main__":
    d = describe(TRACE)
    agents = sum(r.session >= 1000 for r in TRACE)
    print(f"{d['count']} requests, {agents} from agents, {d['rate']:.2f} a second, "
          f"{d['sessions']} sessions")
    p, o = d["prompt"], d["output"]
    print(f"prompt tokens p50/p90/p99 {p[50]:.0f}/{p[90]:.0f}/{p[99]:.0f}, "
          f"output {o[50]:.0f}/{o[90]:.0f}/{o[99]:.0f}")
    print(f"one endless cache for both would hold {d['block_hit']:.0%} of the prefix blocks")
    for name, where in assign(TRACE).items():
        seen, hits, total, work = [set(), set()], 0, 0, [0, 0]
        for r, k in zip(TRACE, where, strict=True):
            hits += sum(h in seen[k] for h in r.prefix)
            total += len(r.prefix)
            seen[k].update(r.prefix)
            work[k] += r.prompt + r.output
        print(f"design {name}: an endless cache each would hold {hits / total:.0%}; "
              f"tokens per engine {work[0]:,} and {work[1]:,}")
