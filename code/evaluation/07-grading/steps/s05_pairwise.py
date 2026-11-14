import numpy as np
from judges import judge, pairs

test = pairs(1000, seed=22, first=0.5)  # held out; the better reply first half the time
ask = judge("pair")
words = [w for w, *_ in test]
a_first = np.array(ask(words, [a + "|" + b for _, a, b, _ in test])) > 0.5  # A better?
b_first = np.array(ask(words, [b + "|" + a for _, a, b, _ in test])) > 0.5  # B better?
label = np.array([y for *_, y in test], dtype=bool)  # the rubric program's verdict
print(f"right in the order logged  {(a_first == label).mean():.3f}")
print(f"right in the swapped order {(b_first != label).mean():.3f}")
consistent = a_first != b_first  # the same reply wins in both orders
print(f"same verdict in both orders {consistent.mean():.3f}")
print(f"first reply wins in both orders {(a_first & b_first).mean():.3f}, "
      f"second in both {(~a_first & ~b_first).mean():.3f}")
decided = consistent
print(f"win only if both orders agree: decided {decided.mean():.3f}, right when decided "
      f"{(a_first[decided] == label[decided]).mean():.3f}")
