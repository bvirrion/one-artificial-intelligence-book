"""Speech in (cached runs): the assistant with LoRA and an audio input of each kind, trained on
3,000 spoken sentences, 1,500 steps of 32 questions. Accuracy on 300 new sentences: how many
words, is it a question, and the first word, spelled."""
from alm import TEST, accuracy, inputs, load


def line(kind, n=3000):
    model, tok, run = load(kind, n)
    audio = inputs(kind, TEST)
    acc = accuracy(model, tok, TEST, audio)
    scores = "  ".join(f"{k} {v:5.1f}%" for k, v in acc.items())
    return (f"{kind:<9} {n:5d} sentences  {sum(map(len, audio)) / len(audio):5.1f} positions"
            f"  {run['seconds'] / 60:3.1f} min  {scores}")


if __name__ == "__main__":
    for kind in ("units", "features", "codec"):
        print(line(kind))
