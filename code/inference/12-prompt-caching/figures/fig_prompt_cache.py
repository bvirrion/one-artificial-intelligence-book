"""Data for chapter 12's exact charts: the share of prompt tokens a cache finds against its time to live, on the
generated chat and agent traces of s05 and s08; and the reuses needed for a cache write to pay for itself, against the
write premium, for three read prices. Run by tools/figdata.sh; exact, so the CSVs are the same on every run."""
from pathlib import Path

from lab.trace import BLOCK, agent_trace, chat_trace

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
TTLS = (1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1800)


def found(trace, ttl):
    last, hits = {}, 0
    for r in trace:
        alive = [h in last and r.t - last[h] <= ttl for h in r.prefix]
        hits += (alive + [False]).index(False) * BLOCK
        last.update((h, r.t) for h in r.prefix)
    return hits / sum(r.prompt for r in trace)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    chat, agent = chat_trace(1800, 2.0, block=2048), agent_trace(1800, 120, block=2048)
    (OUT / "ttl.csv").write_text("seconds,chat,agent\n" + "".join(
        f"{t},{100 * found(chat, t):.2f},{100 * found(agent, t):.2f}\n" for t in TTLS))
    writes = [1 + i / 20 for i in range(41)]  # 1 to 3
    (OUT / "breakeven.csv").write_text("write,read05,read10,read25\n" + "".join(
        f"{w:.2f}," + ",".join(f"{(w - 1) / (1 - r):.4f}" for r in (0.05, 0.1, 0.25)) + "\n" for w in writes))


if __name__ == "__main__":
    main()
