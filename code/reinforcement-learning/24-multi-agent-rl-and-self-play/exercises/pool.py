"""Exercise 3: generation 4 of the self-play run against each earlier generation."""
from _load import load

ns = load("s06_self_play.py")
A = ns["BIASED"]
policies = ns["self_play"](A, 9)
p = policies[4]
for g in range(4):
    print(f"generation 4 against generation {g}: score {p @ A @ policies[g]:+.3f}")
print(f"best response to generation 4 earns {(A @ p).max():+.3f}")
