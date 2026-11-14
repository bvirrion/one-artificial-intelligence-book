"""Exercise 5: clearing old tool results, keeping the last k turns whole: tokens against facts at turn 40."""
from statistics import mean

from lab.chat import load_tokenizer
from lab.context import agent_session, run_policy, total

tok = load_tokenizer()
SESSIONS = [agent_session(seed) for seed in range(1, 21)]
BUDGET = 8192 - 256

if __name__ == "__main__":
    for k in (2, 6, 12, 20, 40):
        sent, held = [], []
        for s in SESSIONS:
            turns = run_policy(s, "clear", tok, BUDGET, keep_last=k)
            sent.append(sum(total(tok, items) for _, items in turns))
            held.append(len({f for it in turns[-1][1] for f in it.facts} - {"R"}))
        print(f"keep last {k:2}: tokens sent {mean(sent):8.0f}, facts held at turn 40 {mean(held):.2f} of 8")
