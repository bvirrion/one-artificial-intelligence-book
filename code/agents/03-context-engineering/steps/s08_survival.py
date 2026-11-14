from statistics import mean

from lab.chat import load_tokenizer
from lab.context import POLICIES, agent_session, run_policy

tok = load_tokenizer()  # the chat tokeniser of Books 5 and 9
WINDOW, REPLY = 8192, 256  # an assumed window, and room kept for the reply
BUDGET = WINDOW - REPLY
SESSIONS = [agent_session(seed) for seed in range(1, 51)]  # GENERATED, seeded


def survival(policy):
    """Per turn, over the sessions: the share of stated facts the request holds."""
    share = {}
    for session in SESSIONS:
        for turn, items in run_policy(session, policy, tok, BUDGET, seed=session.seed):
            stated = {f for it in session.history(turn) for f in it.facts}
            held = {f for it in items for f in it.facts} & stated
            share.setdefault(turn, []).append(len(held) / len(stated))
    return {turn: mean(v) for turn, v in share.items()}


TURNS = (10, 20, 25, 30, 35, 40)
print("policy    " + " ".join(f"{t:>5}" for t in TURNS))
for policy in POLICIES:
    s = survival(policy)
    print(f"{policy:9} " + " ".join(f"{s[t]:5.2f}" for t in TURNS))
