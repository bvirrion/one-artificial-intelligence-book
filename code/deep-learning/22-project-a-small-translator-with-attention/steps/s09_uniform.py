from collections import defaultdict

import torch
from lab.toylang import PAD
from s02_split import splits
from s03_gru import GRUTranslator, exact, train
from s05_attention import load


class Uniform(GRUTranslator):
    """The same translator, with the same weight on every source word: a plain average."""

    def attend(self, h, states, source):
        real = (source != PAD).float()
        return real / real.sum(1, keepdim=True)


train_pairs, random_test, _ = splits()
torch.manual_seed(0)
uniform = Uniform()
train(uniform, torch.optim.Adam(uniform.parameters(), lr=3e-3), train_pairs)
attention = load(GRUTranslator(), "s03_gru")
groups = defaultdict(list)
for pair in random_test:
    groups[len(pair[0])].append(pair)
print("random test, exact sentences   uniform  attention")
for words in sorted(groups):
    group = groups[words]
    scores = exact(uniform.eval(), group), exact(attention, group)
    print(f"  {words:2d} words ({len(group):3d}) {scores[0]:20.3f} {scores[1]:10.3f}")
