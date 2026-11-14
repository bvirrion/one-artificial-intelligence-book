"""Exercise 7: the hand-made model of s10 with softer and sharper attention."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from copier import NoFeedForward, copy_losses, repeats  # noqa: E402
from lab.corpus import load_corpus  # noqa: E402
from lab.gpt import GPT, GPTConfig  # noqa: E402
from torch import nn  # noqa: E402

TOK, PREV, OUT, POS = (slice(k, k + 64) for k in (0, 64, 128, 192))
code = F.normalize(torch.randn(528, 64, generator=torch.Generator().manual_seed(0)), dim=1)


def handmade(score, logit=20.0):
    model = GPT(GPTConfig(vocab_size=528, d=256, heads=2, layers=2, block_size=64))
    for block in model.blocks:
        block.norm1, block.norm2 = nn.Identity(), nn.Identity()
        block.feed_forward = NoFeedForward()
    model.norm = nn.Identity()
    sharp = score * 128**0.5
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.token.weight[:, TOK] = code
        model.position.weight[:, POS] = torch.eye(64)
        one, two = model.blocks[0].attention, model.blocks[1].attention
        one.query.weight[:63, POS] = sharp * torch.eye(64)[1:]
        one.key.weight[:64, POS] = torch.eye(64)
        one.value.weight[:64, TOK] = torch.eye(64)
        one.out.weight[PREV, :64] = torch.eye(64)
        two.query.weight[:64, TOK] = sharp * torch.eye(64)
        two.key.weight[:64, PREV] = torch.eye(64)
        two.value.weight[:64, TOK] = torch.eye(64)
        two.out.weight[OUT, :64] = torch.eye(64)
        model.head.weight[:, OUT] = logit * code
    return model.eval()


val = repeats(load_corpus("base").val, 256, torch.Generator().manual_seed(5))
print("match score   logit scale   first copy   second copy")
for score, logit in ((2, 20), (5, 20), (10, 20), (20, 20), (40, 20), (20, 5), (20, 10), (20, 40)):
    first, second = copy_losses(handmade(score, logit), *val)
    print(f"{score:11d}   {logit:11d}   {first:10.2f}   {second:11.2f}")
