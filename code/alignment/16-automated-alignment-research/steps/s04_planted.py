from explain import Codes, explain, say, score
from planted import activation, rules

train, held = Codes("train"), Codes("val", seed=2)
found = 0
print("planted rule                explanation                     right   held-out score")
for i, rule in enumerate(rules(train)):
    rule_given, own = explain(activation(rule, train, i), train.cur, train.prev)
    new = score(rule_given, activation(rule, held, 100 + i), held.cur, held.prev)
    found += rule_given == rule
    print(f"{say(train.tok, rule):27} {say(train.tok, rule_given):31} "
          f"{'yes' if rule_given == rule else 'no':>5} {new:16.2f}")
print(f"recovered {found} of 20")
