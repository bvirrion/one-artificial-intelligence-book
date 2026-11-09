"""Exercise 6: a value that changes every turn, placed at several positions of the context: the tokens before it
are found in the cache, the rest is written again."""
import runpy
from pathlib import Path

st = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s08_head_insert.py"), run_name="exercise")
groups = st["by_session"](st["sessions"]("agent", 1000))
none = sum(r.prompt for s in groups for r in s)
READ, WRITE, SYSTEM = st["READ"], st["WRITE"], st["KINDS"]["agent"]["system"]


def placed(session, where):  # the value sits `where` tokens from the end of the last prompt
    out = []
    for prev, r in zip([None, *session[:-1]], session, strict=True):
        hit = prev is not None and r.t - prev.t <= st["TTL"]
        cached = max(SYSTEM, prev.prompt - where) if hit else SYSTEM
        out.append(READ * cached + WRITE * (r.prompt - cached))
    return out


for where in (10**9, 20_000, 5_000, 1_000, 100, 0):
    cost = sum(sum(placed(s, where)) for s in groups)
    name = "after the system prompt" if where == 10**9 else f"{where:,} tokens before the end"
    print(f"{name:28}: input bill {cost / none:6.1%}")
