"""Data for chapter 3's charts, all generated and exact: the tokens of each section of session 1's requests over
its 40 turns, under front truncation and under pinning with compaction (s03, s07); and the share of the facts
stated so far that each policy's request still holds, turn by turn, over the 50 sessions of s08."""
from pathlib import Path

from lab.chat import load_tokenizer
from lab.context import POLICIES, agent_session, cost, run_policy

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "agents" / HERE.name
tok = load_tokenizer()
BUDGET = 8192 - 256


def sections():
    """One row per turn: tokens per part of the request, t* under truncation, c* under compaction."""
    session = agent_session(1)
    parts = ("fixed", "memory", "retrieved", "history", "summary")
    kinds = {"system": "fixed", "tools": "fixed", "note": "memory", "passage": "retrieved", "summary": "summary"}
    runs = {p[0]: run_policy(session, p, tok, BUDGET, seed=1) for p in ("truncate", "compact")}
    rows = ["turn," + ",".join(f"{r}{k}" for r in runs for k in parts)]
    for i in range(session.turns):
        row = [str(runs["t"][i][0])]
        for r in runs:
            by = dict.fromkeys(parts, 0)
            for it in runs[r][i][1]:
                by[kinds.get(it.kind, "history")] += cost(tok, it)
            row += [str(by[k]) for k in parts]
        rows.append(",".join(row))
    (OUT / "sections.csv").write_text("\n".join(rows) + "\n")


def share(policy, sessions):
    """s08's survival(): per turn, the mean share of the facts stated so far that the request holds."""
    out = {}
    for session in sessions:
        for turn, items in run_policy(session, policy, tok, BUDGET, seed=session.seed):
            stated = {f for it in session.history(turn) for f in it.facts}
            held = {f for it in items for f in it.facts} & stated
            out.setdefault(turn, []).append(len(held) / len(stated))
    return {turn: sum(v) / len(v) for turn, v in out.items()}


def survival():
    sessions = [agent_session(seed) for seed in range(1, 51)]
    shares = {p: share(p, sessions) for p in POLICIES}
    rows = ["turn," + ",".join(POLICIES)]
    for turn in range(1, 41):
        rows.append(f"{turn}," + ",".join(f"{shares[p][turn]:.4f}" for p in POLICIES))
    (OUT / "survival.csv").write_text("\n".join(rows) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sections()
    survival()


if __name__ == "__main__":
    main()
