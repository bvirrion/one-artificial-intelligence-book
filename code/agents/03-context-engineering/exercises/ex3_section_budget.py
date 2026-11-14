"""Exercise 3: the retrieved section's budget: what it keeps, and what the history gains, at turn 40."""
from lab.chat import load_tokenizer
from lab.context import agent_session, build_context

tok = load_tokenizer()
session = agent_session(seed=1)
BUDGET = 8192 - 256

if __name__ == "__main__":
    for budget in (240, 150, 60):
        sections = session.sections(40, retrieved_last=True)
        sections[-1].budget = budget
        _, report = build_context(sections, BUDGET, tok)
        passages = sum(it.kind == "passage" for it in report.dropped)
        print(f"retrieved budget {budget:3}: passages dropped {passages}, retrieved {report.tokens['retrieved']:3}"
              f" tokens, history {report.tokens['history']} tokens")
