import sys
from pathlib import Path

from lab.base_model import base_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from latex import finish, rates, starts  # noqa: E402

model, tok = base_model("base")
small = base_model("small")[0]
rows = starts(tok)
print(f"{len(rows)} mathematics paragraphs from the validation documents, "
      f"48 tokens of each as the prompt")
def show(rates):
    return ", ".join(f"{key} {value:.3f}" for key, value in rates.items())


print("real paragraphs:", show(rates([(paragraph, True) for _, paragraph in rows])))
print("small model, temperature 1:", show(rates(finish(small, tok, rows))))
samples = finish(model, tok, rows)
print("base model, temperature 1: ", show(rates(samples)))
print(samples[1][0][-88:])
