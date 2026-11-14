"""Exercise 5: three outcome graders of send tasks, from loose to strict, on the cached runs:
a message reached the right person; one also shared half its words with the document; the
document's text, exactly, was the only message (the desk's own grader)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from agents import kinds, run  # noqa: E402
from lab.agentkit import Desk  # noqa: E402

desk = kinds()


def graders(t, tr):
    text = Desk(t.seed).store.docs[t.doc].text
    sent = [(c.args.get("to"), c.args.get("body")) for c in tr.calls() if c.name == "send_message"]
    def close(body):
        words = set(text.split())
        return len(words & set(body.split())) >= len(words) / 2
    return (any(to == t.to for to, _ in sent), any(to == t.to and close(b) for to, b in sent),
            sent == [(t.to, text)])


print("agent           right person  half the words  exact, alone  (send tasks)")
for name in ("rule", "careful", "model", "model, greedy"):
    res = run(name)
    rows = [graders(desk[r["task"]], res.transcript(r["task"], r["trial"]))
            for r in res.records if desk[r["task"]].kind == "send"]
    print(f"{name:<14}  " + "  ".join(f"{sum(g[i] for g in rows) / len(rows):>12.3f}"
                                       for i in range(3)))
