"""Chart data: a next-token distribution under the filters, scores against temperature, log-probability by position."""
import csv
import sys
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.corpus import load_corpus

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "language-models" / HERE.name
sys.path.insert(0, str(HERE / "exercises"))
from sampling_kit import extend, filter_logits, greedy, paragraph_prompts, sampler, scores  # noqa: E402


def write(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


@torch.no_grad()
def logprob_by_position(model, ids, start):
    """Mean over rows of each generated token's log-probability, given the block before it."""
    size = model.cfg.block_size
    return [model(ids[:, max(0, t - size):t])[:, -1].log_softmax(dim=-1).gather(1, ids[:, t:t + 1]).mean().item()
            for t in range(start, ids.shape[1])]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model, tok = base_model("small")
    corpus = load_corpus("base")
    prompts, starts = paragraph_prompts(tok, corpus.val)
    with torch.no_grad():
        logits = model(prompts)[:, -1]
    sizes = filter_logits(logits, top_p=0.9).isfinite().sum(dim=-1)
    row = next(i for i, n in enumerate(sizes.tolist()) if 8 <= n <= 25)
    probs = {t: (logits[row] / t).softmax(dim=-1) for t in (0.5, 1.0, 2.0)}
    order = probs[1.0].argsort(descending=True)[:30]
    write("dist.csv", ["rank", "t05", "t1", "t2"],
          [[r + 1] + [round(probs[t][i].item(), 5) for t in (0.5, 1.0, 2.0)] for r, i in enumerate(order.tolist())])
    write("dist_cuts.csv", ["prompt", "nucleus", "mass10"],
          [[row, sizes[row].item(), round(probs[1.0][order[:10]].sum().item(), 3)]])
    real = torch.stack([corpus.val[s:s + 108] for s in starts])
    rows = []
    for t in (0.0, 0.25, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5):
        _, _, _, logprob, judge = scores(model, corpus, extend(model, prompts, 100, sampler(t)))
        rows.append([t, round(-logprob, 3), round(judge, 3)])
    write("temperature.csv", ["t", "model", "backoff"], rows)
    _, _, _, logprob, judge = scores(model, corpus, real)
    write("temperature_real.csv", ["model", "backoff"], [[round(-logprob, 3), round(judge, 3)]])
    curves = {"greedy": extend(model, prompts, 100, greedy), "t1": extend(model, prompts, 100, sampler(1.0)),
              "p09": extend(model, prompts, 100, sampler(top_p=0.9)), "real": real}
    by_position = {name: logprob_by_position(model, ids, 8) for name, ids in curves.items()}
    write("position.csv", ["position", *curves],
          [[10 * b + 5] + [round(sum(v[10 * b:10 * b + 10]) / 10, 3) for v in by_position.values()] for b in range(10)])


if __name__ == "__main__":
    main()
