import math

from digits import accuracy, clients, net
from lab.dp import fedavg, rdp_epsilon

PEOPLE, PER_ROUND, ROUNDS = 200, 50, 100  # 200 clients of about 7 digits; 50 a round
crowd = clients("same", n=PEOPLE)
print("noise  clip   epsilon (200 clients)   test accuracy")
for sigma in (0.0, 1.0, 2.0):
    clip = 0.5 if sigma else None
    model = fedavg(net(), crowd, rounds=ROUNDS, local_steps=10, lr=0.1, seed=0, batch=4,
                   clip=clip, sigma=sigma, per_round=PER_ROUND)
    eps = rdp_epsilon(PER_ROUND / PEOPLE, sigma, ROUNDS, 1e-5)[0] if sigma else math.inf
    print(f"{sigma:>5} {clip or '-':>5} {eps:>17.2f} {accuracy(model):>17.3f}")
print("the same noise on the average, 50 clients a round, chosen from more clients:")
for people in (2_000, 20_000, 200_000):
    one, two = (rdp_epsilon(PER_ROUND / people, s, ROUNDS, 1e-5)[0] for s in (1.0, 2.0))
    print(f"  {people:>7} clients: epsilon {one:.2f} at noise 1, {two:.2f} at noise 2")
