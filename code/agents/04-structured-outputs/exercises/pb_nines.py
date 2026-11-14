"""Weekend problem: three nines of valid JSON. Rounds of repair from the geometric law, checked on s05's run();
expected calls and tokens against s08's; what one right reply costs, which is constrained decoding's best case."""
import io
import math
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
with redirect_stdout(io.StringIO()):
    s05 = runpy.run_path(str(STEPS / "s05_repair.py"), run_name="exercise")
V, C, TARGET = 0.959, 0.002, 0.999


def rounds_for(fix, v=V, target=TARGET):
    """Fewest rounds r with 1 - (1 - v)(1 - fix)^r >= target, no unfixable replies."""
    return math.ceil(math.log((1 - target) / (1 - v)) / math.log(1 - fix))


def calls(fix, rounds, v=V, c=C):
    """Expected calls per reply: the first, then one per round while the reply is invalid."""
    return 1 + (1 - v - c) * sum((1 - fix) ** k for k in range(rounds)) + c * rounds


if __name__ == "__main__":
    print("Part I")
    for fix in (0.3, 0.6, 0.9):
        r = rounds_for(fix)
        done = s05["run"](fix, rounds=r)[0]
        fixable = [d for d, o in zip(done, s05["ORDERS"], strict=True) if o["status"] != "cancelled"]
        share = sum(d is not None for d in fixable) / len(fixable)
        print(f"  fix {fix}: {r} rounds for {TARGET}; measured on the fixable replies: {share:.4f}")
    print(f"  with c = {C}, the most any number of rounds reaches is {1 - C}")
    print("Part II")
    for fix in (0.3, 0.6, 0.9):
        n, made, tokens = len(s05["ORDERS"]), *s05["run"](fix, rounds=3)[1:]
        print(f"  fix {fix}, 3 rounds: calls per reply predicted {calls(fix, 3):.4f}, measured {made / n:.4f};"
              f" mean rounds of a repaired reply {1 / fix:.2f}")
    tok, note, ask, orders = s05["tok"], s05["note"], s05["ask"], s05["ORDERS"]
    first = sum(len(tok.encode(note(o))) + len(tok.encode(ask(o, i)[0])) for i, o in enumerate(orders))
    made, tokens = s05["run"](0.6, rounds=3)[1:]
    a, b = first / 1000, (tokens - first) / (made - 1000)
    print(f"  a first call costs a = {a:.1f} tokens on average; a repair round b = {b:.1f}")
    print("Part III")
    for fix in (0.3, 0.6, 0.9):
        extra = (calls(fix, 3) - 1) * b
        print(f"  fix {fix}: repair adds about {extra:.1f} tokens per reply, {extra / a:.1%} of a first call")
