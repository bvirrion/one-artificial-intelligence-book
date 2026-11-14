from explain import Codes, explain, say, score
from planted import activation, rules

train, held = Codes("train"), Codes("val", seed=2)
print(f"{'planted rule':27} {'explanation':28} {'top and random':>14} {'every position':>15}")
for i, rule in enumerate(rules(train)):
    rule_given, _ = explain(activation(rule, train, i), train.cur, train.prev)
    a = activation(rule, held, 100 + i)
    print(f"{say(train.tok, rule):27} {say(train.tok, rule_given):28} "
          f"{score(rule_given, a, held.cur, held.prev):14.2f} "
          f"{score(rule_given, a, held.cur, held.prev, where='all'):15.2f}")
