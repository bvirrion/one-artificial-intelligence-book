"""The running project's shared parts."""
import pytest
import torch
from lab.checks import assert_causal
from lab.data import load_sample
from lab.tokenizer import Tokenizer, train


def test_tokenizer_round_trip():
    tok, _ = load_sample()
    text = "The light of the star bends. Café 3.14!"
    assert tok.decode(tok.encode(text)) == text
    assert tok.vocab_size == 512


def test_training_is_deterministic_and_merges_the_most_frequent_pair():
    a = train("aaab aaab aaab cd", 260)
    assert a == train("aaab aaab aaab cd", 260)
    assert a[0] == (97, 97)
    assert Tokenizer(a).decode(Tokenizer(a).encode("aaab")) == "aaab"


class Peek(torch.nn.Module):
    def forward(self, x):
        return torch.roll(x, -1, dims=1).float().unsqueeze(-1)


class Past(torch.nn.Module):
    def forward(self, x):
        return x.float().cumsum(dim=1).unsqueeze(-1)


def test_assert_causal_tells_past_from_future():
    assert_causal(Past(), 50)
    with pytest.raises(AssertionError):
        assert_causal(Peek(), 50)
