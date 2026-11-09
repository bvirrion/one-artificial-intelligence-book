"""Exercise 5: the transformer trained without its padding mask, scored with and without pads."""
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import torch  # noqa: E402
from s02_split import splits  # noqa: E402
from s03_gru import exact, train  # noqa: E402
from s04_transformer import Transformer, paper_rate  # noqa: E402
from s05_attention import load  # noqa: E402


class NoPaddingMask(Transformer):
    """The same model, with the encoder's padding mask left out: every query sees the pads."""

    def encode(self, source):
        return self.encoder(self.embed(self.source_embed, source)), None


def by_length(model, pairs):
    """Exact sentences, padded to 19 as in training, and each sentence with no pad at all."""
    groups = defaultdict(list)
    for pair in pairs:
        groups[len(pair[0])].append(pair)
    for words in (5, 6, 7, 12, 15):
        group = groups[words]
        print(f"  {words:2d} words ({len(group):3d}): padded {exact(model, group):.3f},"
              f" not padded {exact(model, group, length=words + 2):.3f}")


if __name__ == "__main__":
    train_pairs, random_test, _ = splits()
    torch.manual_seed(0)
    model = NoPaddingMask()
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, paper_rate)
    train(model, opt, train_pairs, schedule=schedule, smoothing=0.1, clip=None)
    print("trained without the padding mask, random test:")
    by_length(model.eval(), random_test)
    print("the transformer of the acceptance test, with its mask:")
    by_length(load(Transformer(), "s04_transformer"), random_test)
