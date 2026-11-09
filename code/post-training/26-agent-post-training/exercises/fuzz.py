"""Exercise 1: parse_call and the environment on random input. Neither may raise.

    python exercises/fuzz.py
"""
import random
from collections import Counter

from lab.chat import load_tokenizer
from lab.tool_env import CALL, END, Call, ToolEnv, parse_call

tok = load_tokenizer()
rng = random.Random(26)
kinds = Counter()
for _ in range(10_000):
    ids = [rng.randrange(520) for _ in range(rng.randint(0, 12))]
    if rng.random() < 0.5:
        ids = [CALL, *ids, END]
    out = parse_call(tok, ids)
    kinds["call" if isinstance(out, Call) else out.message] += 1
print("10,000 random id sequences, half wrapped in <|tool_call|> ... <|end|>:")
for k, n in kinds.most_common():
    print(f"  {n:>5}  {k}")
env, results = ToolEnv(), Counter()
for i in range(2_000):
    env.reset(i)
    text = "CALL " + "".join(rng.choice("calc 0123456789+-*/ lookup") for _ in range(rng.randint(0, 14)))
    obs = env.step(text)[0]
    results["error" if obs.startswith("error") else "a number" if obs.lstrip("-").isdigit() else "other"] += 1
print("2,000 random calls through the environment:", dict(results))
