"""Exercise 1: predict the turn at which session 1 overflows, from the fixed sections and the mean turn."""
from statistics import mean

from lab.chat import load_tokenizer
from lab.context import agent_session, cost, total

tok = load_tokenizer()
session = agent_session(seed=1)
BUDGET = 8192 - 256

if __name__ == "__main__":
    first = session.sections(1)
    fixed = total(tok, [it for s in first for it in s.items if s.name != "history"])
    rule = cost(tok, session.rule)
    per_turn = mean(cost(tok, session.calls[t]) + cost(tok, session.results[t]) for t in range(1, 40))
    print(f"fixed sections {fixed}, rule {rule}, mean turn {per_turn:.1f} tokens")
    print(f"predicted overflow: turn {1 + (BUDGET - fixed - rule) / per_turn:.1f}")
    over = next(t for t in range(1, 41) if total(tok, [it for s in session.sections(t) for it in s.items]) > BUDGET)
    print(f"actual: turn {over}")
