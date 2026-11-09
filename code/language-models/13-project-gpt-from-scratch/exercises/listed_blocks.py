"""Exercise 7: the listed-blocks mutant against the lab's model, 1,000 steps of the base recipe's batches each."""
import torch
import torch.nn.functional as F
from lab.base_model import BASE, TIERS, full_loss, recipe_lr
from lab.corpus import batch, load_corpus
from lab.gpt import GPT


class ListedBlocks(GPT):
    def __init__(self, cfg):
        super().__init__(cfg)
        blocks = list(self.blocks)
        del self.blocks
        self.blocks = blocks


corpus = load_corpus("base")
recipe = TIERS["base"][1]
for model_class in (GPT, ListedBlocks):
    torch.manual_seed(1)
    model = model_class(BASE)
    g = torch.Generator().manual_seed(1)
    opt = torch.optim.AdamW(model.parameters(), lr=recipe.lr)
    for step in range(1000):
        for group in opt.param_groups:
            group["lr"] = recipe_lr(recipe, step)
        x, y = batch(corpus.train, BASE.block_size, recipe.batch_size, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    trained = sum(p.numel() for p in model.parameters())
    print(f"{model_class.__name__:12s} {trained:,} parameters trained; val {full_loss(model, corpus.val):.3f}")
