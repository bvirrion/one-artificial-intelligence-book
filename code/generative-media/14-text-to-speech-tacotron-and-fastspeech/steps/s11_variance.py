"""FastSpeech 2's pitch and energy: each term of the training loss on 64 training sentences,
the recogniser on the variance model's frames, with the pitch and energy it predicts and with
the true ones of the same sentences spoken by S1, the duration model beside it; one sentence
through chapter 10's GAN vocoder."""

import torch
from lab import asr, audio, speech, tts, vocoder
from s05_free_running import recognise, seeds, sentences


def with_values(model, u, true_variance):
    """Frames from the true durations of utterance u, and its true pitch and energy if
    asked."""
    e = tts.example(u)
    with torch.no_grad():
        h, _ = model.encode(e["tokens"][None], torch.tensor([len(e["tokens"])]))
        if model.variance:
            p, en = (
                (e["pitch"][None], e["energy"][None])
                if true_variance
                else (model.pitch(h), model.energy(h))
            )
            h = h + model.pitch_embed(p[..., None]) + model.energy_embed(en[..., None])
        return model.decode(h, e["dur"][None])[0]


def loss_terms(model, b):
    """Teacher-forced (frames, log-durations, pitch, energy) squared errors on a batch."""
    tok = (torch.arange(b["tokens"].shape[1])[None] < b["n_tok"][:, None]).float()
    frm = (torch.arange(b["mel"].shape[1])[None] < b["n_mel"][:, None]).float()[..., None]
    with torch.no_grad():
        out, log_dur, p, e = model(b["tokens"], b["n_tok"], b["dur"], b["pitch"], b["energy"])
    t = min(out.shape[1], b["mel"].shape[1])
    terms = [((out[:, :t] - b["mel"][:, :t]) ** 2 * frm[:, :t]).sum() / (frm.sum() * 40)]
    terms.append(((log_dur - torch.log1p(b["dur"].float())) ** 2 * tok).sum() / tok.sum())
    for pred, true in ((p, b["pitch"]), (e, b["energy"])):
        terms.append(
            ((pred - true) ** 2 * tok).sum() / tok.sum() if pred is not None else None
        )
    return terms


if __name__ == "__main__":
    ctc, texts = asr.asr("ctc")[0], sentences(4)
    batch = tts.collate([tts.example(u) for u in tts.corpus(64, seed=0)])
    real = [speech.utterance(s, tts.SPEAKER, (4, 4)) for s in seeds(4)]
    duration, variance = tts.tts("duration")[0], tts.tts("variance")[0]
    print("loss terms     frames   log-durations   pitch   energy")
    for name, model in (("duration", duration), ("variance", variance)):
        terms = ["  -" if v is None else f"{float(v):.3f}" for v in loss_terms(model, batch)]
        print(f"{name:<12}   {terms[0]:>6}   {terms[1]:>13}   {terms[2]:>5}   {terms[3]:>6}")
    rows = {
        "duration, predicted durations": lambda u: duration.synthesize(
            torch.tensor(tts.tokens(u.text))
        )[0],
        "duration, true durations": lambda u: with_values(duration, u, False),
        "variance, all predicted": lambda u: variance.synthesize(
            torch.tensor(tts.tokens(u.text))
        )[0],
        "variance, predicted pitch, energy": lambda u: with_values(variance, u, False),
        "variance, true pitch, energy": lambda u: with_values(variance, u, True),
    }
    print("model, values                       recogniser WER")
    for name, make in rows.items():
        hyps = [recognise(ctc, tts.denormalise(make(u))) for u in real]
        print(f"{name:<34}  {100 * asr.wer(texts, hyps):13.1f}%")
    voc = vocoder.vocoder("gan")[0]
    with torch.no_grad():
        frames = variance.synthesize(torch.tensor(tts.tokens("sa mele lio pu")))[0]
        mel = torch.tensor(tts.denormalise(frames), dtype=torch.float32)[None]
        wave = voc(mel)[0, 0].numpy()
    info = audio.write_wav(
        audio.sound_path("14-text-to-speech-tacotron-and-fastspeech", "variance.wav"), wave
    )
    print(f"wrote variance.wav: {info['seconds']:.2f} s, {info['clipped']} samples clipped")
