"""The series' small corpus, ready to train on."""
from pathlib import Path

import torch

from lab.tokenizer import Tokenizer

DATA = Path(__file__).resolve().parents[2] / "data" / "language-models"


def load_sample() -> tuple[Tokenizer, torch.Tensor]:
    """Return the tokeniser of Book 5 ch. 6 and the sample corpus as one long tensor of token ids."""
    tok = Tokenizer.load(DATA / "merges_512.json")
    text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")
    return tok, torch.tensor(tok.encode(text))
