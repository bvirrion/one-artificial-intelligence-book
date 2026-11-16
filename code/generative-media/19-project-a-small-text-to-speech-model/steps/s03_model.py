"""The acoustic model: chapter 14's duration model with a speaker embedding added to every
token vector, trained on the five training speakers at once; and its data."""

import torch
from lab import audio, speech, tts
from s02_frontend import VOCAB, ids
from torch import nn

SPEAKERS = [s.name for s in speech.TRAIN_SPEAKERS]


class MultiSpeakerTTS(tts.DurationTTS):
    """DurationTTS whose token vectors also carry who is speaking."""

    def __init__(self, n_speakers=5):
        super().__init__()
        self.speaker = nn.Embedding(n_speakers, self.d)

    def forward(self, toks, n_tok, dur, speaker):
        h, _ = self.encode(toks, n_tok)
        h = h + self.speaker(speaker)[:, None]
        return self.decode(h, dur), self.duration(h)

    @torch.no_grad()
    def say(self, text, speaker, vocab=VOCAB):
        """Normalised frames (T, 40) of a sentence in one training speaker's voice, its ids
        read from `vocab`, which must be the table the model was trained with."""
        toks = torch.tensor([ids(text, vocab)])
        h, _ = self.encode(toks, torch.tensor([toks.shape[1]]))
        h = h + self.speaker(torch.tensor([SPEAKERS.index(speaker)]))[:, None]
        dur = torch.clamp(torch.round(torch.expm1(self.duration(h))), min=0).long()
        dur[0, 0] = max(int(dur[0, 0]), 1)
        return self.decode(h, dur)[0]


def example(u, speaker):
    """Ids, normalised frames (T, 40) and frames per id of one utterance, and who says it."""
    frames = tts.normalise(audio.log_mel(u.wave))
    z = torch.zeros(len(ids(u.text)))
    return {"tokens": torch.tensor(ids(u.text)), "mel": frames, "speaker": speaker,
            "dur": torch.tensor(tts.durations(u, frames.shape[0])), "pitch": z, "energy": z}


def examples(per_speaker=300, seed=0):
    """per_speaker utterances of each training speaker, of 2 to 5 words."""
    out = []
    for k, name in enumerate(SPEAKERS):
        voice = (speech.BY_NAME[name],)
        for u in speech.corpus(per_speaker, seed=seed + k, speakers=voice, n_words=(2, 5)):
            out.append(example(u, k))
    return out
