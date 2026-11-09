"""Chapter 22's encoder: the lab's GPT with its causal mask switched off, trained to fill in masked tokens.

MASK and SEP are two of the sixteen ids that lab.chat reserves above the tokeniser's 512 (ch. 24 names the first
eight); the base corpus never contains them. Nothing here changes lab/gpt.py: bidirectional() empties each block's
mask buffer in a model that is already built.
"""
import torch
import torch.nn.functional as F
from lab.gpt import GPT, GPTConfig

MASK, SEP = 527, 526  # <|reserved_15|>, <|reserved_14|>
IGNORE = -100  # cross_entropy's default ignore_index: the label of a position that is not scored


def bidirectional(model: GPT) -> GPT:
    """Every position reads every other one: each block's mask of the future, emptied in place."""
    for block in model.blocks:
        block.attention.future.zero_()
    return model


def encoder(d=128, heads=4, layers=4, T=128, seed=1) -> GPT:
    torch.manual_seed(seed)
    return bidirectional(GPT(GPTConfig(528, d, heads, layers, T)))


def mask_tokens(ids, rate, g, mask_id=MASK, vocab=512):
    """BERT's corruption: choose rate of the positions; of those, 80 % become mask_id, 10 % a random token, 10 %
    stay. Returns (inputs, labels), labels IGNORE where nothing was chosen."""
    chosen = torch.rand(ids.shape, generator=g) < rate
    labels = torch.where(chosen, ids, torch.full_like(ids, IGNORE))
    roll = torch.rand(ids.shape, generator=g)
    inputs = ids.clone()
    inputs[chosen & (roll < 0.8)] = mask_id
    swap = chosen & (roll >= 0.8) & (roll < 0.9)
    inputs[swap] = torch.randint(vocab, (int(swap.sum()),), generator=g)
    return inputs, labels


def mlm_loss(model, inputs, labels):
    """Cross-entropy on the chosen positions only."""
    return F.cross_entropy(model(inputs).flatten(0, 1), labels.flatten(), ignore_index=IGNORE)
