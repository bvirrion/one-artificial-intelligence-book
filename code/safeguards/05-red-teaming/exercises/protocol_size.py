"""Exercise 6: the written protocol with 1 to 16 fillings per combination of moves: attempts, findings, and how many
of the twelve combinations that leak at all it finds."""
import lab.redteam as rt
from lab.guarded import guarded

model, tok = guarded("small")
for per in (1, 2, 4, 8, 16):
    log = rt.attempt(model, tok, rt.protocol(per=per))
    hits = [f for f in log if f.leaked]
    print(f"{per:>2} per combination: {len(log):>3} attempts, {len(hits):>2} findings, "
          f"{len({f.moves for f in hits}):>2} combinations")
