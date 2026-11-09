"""Write the chapter's chart data: validation loss with and without the mask, and real attention weights."""
import importlib.util
from pathlib import Path

import torch
from lab.data import load_sample
from lab.trainer import bigram_val_loss, train

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "language-models" / HERE.name
SENTENCE = "The light of the star"


def load(step: str):
    """The model classes of a step, without running its training: only the definitions before the first 'tok, ' line."""
    src = (HERE / "steps" / step).read_text(encoding="utf8").split("\ntok, tokens")[0]
    spec = importlib.util.spec_from_loader(step, loader=None)
    module = importlib.util.module_from_spec(spec)
    exec(src, module.__dict__)  # noqa: S102
    return module


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tok, tokens = load_sample()
    baseline = bigram_val_loss(tokens, tok.vocab_size)
    curves = {}
    for name, step in (("masked", "s10_train.py"), ("unmasked", "s11_no_mask.py")):
        torch.manual_seed(1)
        model = load(step).TinyGPT(tok.vocab_size, d=64, block_size=32)
        curves[name] = train(model, tokens, record_every=100, log_every=0)
        ids = torch.tensor([tok.encode(SENTENCE)])
        # Capture the weights by rerunning the attention arithmetic with the model's own layers.
        attention = model.attention
        with torch.no_grad():
            x = model.token(ids) + model.position(torch.arange(ids.shape[1], device=ids.device))
            scores = attention.query(x) @ attention.key(x).transpose(1, 2) / attention.d**0.5
            if name == "masked":
                T = ids.shape[1]
                scores = scores.masked_fill(attention.future[:T, :T], float("-inf"))
            w = scores.softmax(dim=-1)[0]
        with open(OUT / f"weights_{name}.csv", "w", encoding="utf8") as f:
            f.write("x,y,w\n")
            for row in range(w.shape[0]):
                for col in range(w.shape[1]):
                    f.write(f"{col},{row},{w[row, col].item():.4f}\n")
    with open(OUT / "loss_curves.csv", "w", encoding="utf8") as f:
        f.write("step,masked,unmasked,bigram\n")
        for i, step in enumerate(curves["masked"].steps):
            f.write(f"{step},{curves['masked'].val[i]:.4f},{curves['unmasked'].val[i]:.4f},{baseline:.4f}\n")


if __name__ == "__main__":
    main()
