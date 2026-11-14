"""Exercise 2: which of the two changes of s06 recovers the planted two-token features: rules
about two tokens, choosing on 2,000 random positions, or both. Under a minute."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from explain import Codes, explain  # noqa: E402
from planted import activation, rules  # noqa: E402

train = Codes("train")
planted = rules(train)
print("kinds                    random positions   one-token found   two-token found")
for kinds in (("token", "after"), ("token", "after", "pair")):
    for random in (50, 2000):
        got = [explain(activation(r, train, i), train.cur, train.prev, kinds, random)[0] == r
               for i, r in enumerate(planted)]
        print(f"{' + '.join(kinds):24} {random:16} {sum(got[:12]):17} {sum(got[12:]):17}")
