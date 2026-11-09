"""Exercises 4, 5 and 7: other ways to break the mask, trained as in the chapter. Prints what the solutions quote."""

import torch
from lab.checks import assert_causal
from lab.data import load_sample
from lab.trainer import evaluate, split, train


class Variant(torch.nn.Module):
    def __init__(self, vocab_size, d, block_size, fill, diagonal, use_position=True):
        super().__init__()
        self.token = torch.nn.Embedding(vocab_size, d)
        self.position = torch.nn.Embedding(block_size, d)
        self.query = torch.nn.Linear(d, d, bias=False)
        self.key = torch.nn.Linear(d, d, bias=False)
        self.value = torch.nn.Linear(d, d, bias=False)
        self.head = torch.nn.Linear(d, vocab_size)
        self.d, self.fill, self.use_position = d, fill, use_position
        one = torch.ones(block_size, block_size, dtype=torch.bool)
        self.register_buffer("future", torch.triu(one, diagonal=diagonal))

    def forward(self, ids):
        T = ids.shape[1]
        x = self.token(ids)
        if self.use_position:
            x = x + self.position(torch.arange(T, device=ids.device))
        scores = self.query(x) @ self.key(x).transpose(1, 2) / self.d**0.5
        scores = scores.masked_fill(self.future[:T, :T], self.fill)
        return self.head(scores.softmax(dim=-1) @ self.value(x))


CASES = {
    "fill with 0": {"fill": 0.0, "diagonal": 1},
    "diagonal=2": {"fill": float("-inf"), "diagonal": 2},
    "no mask, no position": {"fill": 0.0, "diagonal": 40, "use_position": False},
}


def run(name, steps=3000):
    tok, tokens = load_sample()
    torch.manual_seed(1)
    model = Variant(tok.vocab_size, 64, 32, **CASES[name])
    train(model, tokens, steps=steps, quiet=True)
    every, last = evaluate(model, split(tokens)[1], 32)
    try:
        assert_causal(model, tok.vocab_size)
        verdict = "passes"
    except AssertionError as e:
        verdict = f"fails: {e}"
    return every, last, verdict


if __name__ == "__main__":
    for case in CASES:
        every, last, verdict = run(case)
        print(f"{case:22} val {every:.2f}  last {last:.2f}  test {verdict}")
