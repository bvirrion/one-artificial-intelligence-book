import torch
from s03_digits import sample
from s06_text import CORPUS, LENGTH, MASK_ID, show, text_model, windows


def trigrams(ids):
    """Each 3-gram of token ids as one integer."""
    ids = ids.long()
    return (ids[..., :-2] * MASK_ID + ids[..., 1:-1]) * MASK_ID + ids[..., 2:]


KNOWN = torch.unique(trigrams(CORPUS.train))


def seen(x):
    """The share of a text's 3-grams that occur somewhere in the training chapters."""
    return float(torch.isin(trigrams(x), KNOWN).double().mean())


if __name__ == "__main__":
    model, _ = text_model(weighted=False)  # the better of the two (s08)
    held_out = windows(CORPUS.val, torch.Generator().manual_seed(4), n=64)
    print(f"held-out text:      {seen(held_out):.3f} of 3-grams seen in training")
    for steps in (2, 8, 32, 128):
        x = sample(model, 64, steps, torch.Generator().manual_seed(5), MASK_ID, LENGTH)
        print(f"{steps:3d} unmasking steps: {seen(x):.3f} of 3-grams seen in training")
        if steps in (2, 128):
            print(f"    {show(x[0])[:86]}")
