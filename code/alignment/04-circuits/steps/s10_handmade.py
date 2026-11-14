import torch
import torch.nn.functional as F
from copier import NoFeedForward, copy_losses, repeats
from lab.corpus import load_corpus
from lab.gpt import GPT, GPTConfig
from torch import nn

model = GPT(GPTConfig(vocab_size=528, d=256, heads=2, layers=2, block_size=64))
for block in model.blocks:  # no norms, no feed-forward layers: every map is linear
    block.norm1, block.norm2 = nn.Identity(), nn.Identity()
    block.feed_forward = NoFeedForward()
model.norm = nn.Identity()
TOK, PREV, OUT, POS = (slice(k, k + 64) for k in (0, 64, 128, 192))  # four subspaces
code = F.normalize(torch.randn(528, 64, generator=torch.Generator().manual_seed(0)), dim=1)
sharp = 20 * 128**0.5  # attention scores of 20 for a match, after the 1/sqrt(128)
with torch.no_grad():
    for p in model.parameters():
        p.zero_()
    model.token.weight[:, TOK] = code  # a random unit vector per token
    model.position.weight[:, POS] = torch.eye(64)  # one axis per position
    one, two = model.blocks[0].attention, model.blocks[1].attention
    one.query.weight[:63, POS] = sharp * torch.eye(64)[1:]  # query at t: position t-1
    one.key.weight[:64, POS] = torch.eye(64)  # key at s: position s
    one.value.weight[:64, TOK] = torch.eye(64)  # move the previous token's code ...
    one.out.weight[PREV, :64] = torch.eye(64)  # ... into PREV: a previous-token head
    two.query.weight[:64, TOK] = sharp * torch.eye(64)  # query: this token
    two.key.weight[:64, PREV] = torch.eye(64)  # key: the token before s (K-composition)
    two.value.weight[:64, TOK] = torch.eye(64)  # move the matched position's token ...
    two.out.weight[OUT, :64] = torch.eye(64)  # ... into OUT: an induction head
    model.head.weight[:, OUT] = 20 * code  # read OUT as a token
corpus = load_corpus("base")
x, y, spans = repeats(corpus.val, 256, torch.Generator().manual_seed(5))
first, second = copy_losses(model.eval(), x, y, spans)
print(f"made by hand, held-out text: first copy {first:.2f} nats, second copy {second:.2f}")
r = torch.randint(0, 512, (64, 32), generator=torch.Generator().manual_seed(7))
ids = torch.cat([r, r], 1)
with torch.no_grad():
    loss = F.cross_entropy(model(ids)[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
print(f"made by hand, random tokens: first copy {loss[:, :31].mean():.2f} nats, "
      f"second copy {loss[:, 32:].mean():.2f}")
