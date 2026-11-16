"""What the chapter's code does, with no cached model: the bar, the front end and its one table,
the planted change of table, the model's shapes, and the training data."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import s03_model as m  # noqa: E402
from lab import speech, tts  # noqa: E402
from s01_spec import BAR, passes  # noqa: E402
from s02_frontend import VOCAB, ids  # noqa: E402
from s08_bug import NEW  # noqa: E402


def test_bar():
    assert len(BAR) == 6
    assert passes("WER of S3's synthesised sentences (%)", 40.0)
    assert not passes("speaker score against S3", 0.84)


def test_front_end_uses_one_table():
    u = speech.utterance(19_000, "S3", (4, 4))
    out = ids(u.text)
    assert out[0] == VOCAB.index("<s>") and out[-1] == VOCAB.index(".")
    assert [VOCAB[i] for i in out[1:-1]] == tts.g2p(u.text)
    assert ids("nime leso?")[-1] == VOCAB.index("?")


def test_planted_table_is_a_permutation():
    assert sorted(NEW) == sorted(VOCAB) and NEW != VOCAB
    moved = sum(a != b for a, b in zip(NEW, VOCAB, strict=True))
    assert moved > len(VOCAB) // 2


def test_model_shapes():
    torch.manual_seed(0)
    model = m.MultiSpeakerTTS()
    e = m.example(speech.utterance(19_001, "S1", (3, 3)), 0)
    b = tts.collate([e, e])
    frames, log_dur = model(b["tokens"], b["n_tok"], b["dur"], torch.tensor([0, 1]))
    assert frames.shape[0] == 2 and frames.shape[2] == 40
    assert log_dur.shape == b["tokens"].shape
    assert model.say("nime leso.", "S3").shape[1] == 40
