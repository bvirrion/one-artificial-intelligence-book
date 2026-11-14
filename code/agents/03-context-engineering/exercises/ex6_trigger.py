"""Exercise 6: when to compact: the trigger as a share of the budget, over 20 sessions."""
from statistics import mean

from lab.chat import load_tokenizer
from lab.context import agent_session, answerable, run_policy, total

tok = load_tokenizer()
SESSIONS = [agent_session(seed) for seed in range(1, 21)]
BUDGET = 8192 - 256

if __name__ == "__main__":
    for trigger in (0.3, 0.5, 0.8, 0.95):
        sent, right, summaries = [], 0, []
        for s in SESSIONS:
            turns = run_policy(s, "compact", tok, BUDGET, trigger=trigger, keep=0.95, seed=s.seed)
            sent.append(sum(total(tok, items) for _, items in turns))
            right += answerable(turns[-1][1], s.needed)
            last = [it for _, items in turns for it in items if it.kind == "summary"]
            summaries.append(len({it.turn for it in last}))
        print(f"trigger {trigger:4}: compactions {mean(summaries):4.1f}, tokens sent {mean(sent):8.0f}, "
              f"reports right {right} of 20")
