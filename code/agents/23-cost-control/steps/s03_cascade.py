from cascade import answers, cascade, single
from traffic import traffic

tasks = traffic(3000, seed=1)
small, big = answers(tasks)
acc, dollars = single(tasks, big)
print(f"ASSISTANT alone: right {acc:.3f}, ${dollars:.2f} a million requests")
rules = {"first-token margin": lambda a: a["margin"],  # how sure of its first token
         "reply log-probability": lambda a: a["logprob"]}  # how likely its whole reply
for name, threshold in (("first-token margin", 0.9), ("reply log-probability", -1.0)):
    acc, dollars, deferred = cascade(tasks, small, big, rules[name], threshold)
    print(f"cascade, {name} >= {threshold}: right {acc:.3f}, ${dollars:.2f}, deferred"
          f" {deferred:.3f}")
