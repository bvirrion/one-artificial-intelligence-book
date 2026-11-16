"""Chart data: Book 9's acceptance measures of the assistant's text skills, before any image
training, after stage 2's adapters, and after training the whole assistant (s08)."""
from pathlib import Path

from lab import vlm
from lab.assistant import ROWS, acceptance, assistant

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
gpt, tok = assistant("base")
models = {"before": gpt, "stage2": vlm.vlm("stage2")[0].gpt, "full": vlm.vlm("full")[0].gpt}
scores = {name: acceptance(lm, tok, n=150) for name, lm in models.items()}
with open(OUT / "order.csv", "w", encoding="utf8") as f:
    f.write("measure," + ",".join(models) + "\n")
    for _, key, _, _ in ROWS:
        f.write(key.replace("_", " ") + "," + ",".join(f"{scores[m][key]:.2f}" for m in models)
                + "\n")
