"""Write the chart data of ch. 3: the residual-stream patching map over 200 pairs, attention against
feed-forward outputs, each head's total and direct effect, and one sweep under three metrics."""
import sys
from pathlib import Path

import torch
from lab.assistant import assistant
from lab.interp import head_output, run_with_cache, run_with_patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from pairs import batch, logit_diff, restoration, word_pairs  # noqa: E402

OUT = HERE.parents[2] / "figdata/alignment/03-activation-patching"


def write(name, header, rows):
    lines = [",".join(header)] + [",".join(str(v) if isinstance(v, int) else f"{v:.4f}" for v in r)
                                  for r in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model, tok = assistant("base")
    clean, corrupt, right, wrong = batch(tok, word_pairs(model, tok, n=200))
    sites = ["embed", "resid.0", "resid.1", "resid.2", "resid.3"]
    r = restoration(model, clean, corrupt, right, wrong, sites).mean(-1)
    write("map.csv", ["site", "position", "value"],
          [(i, 9 + j, r[i, j].item()) for i in range(5) for j in range(5)])
    comps = [f"{k}.{b}" for b in range(4) for k in ("attn", "mlp")]
    r = restoration(model, clean, corrupt, right, wrong, comps, positions=[9, 13]).mean(-1)
    write("components.csv", ["x", "attn_word", "mlp_word", "attn_last", "mlp_last"],
          [(b, r[2 * b, 0].item(), r[2 * b + 1, 0].item(), r[2 * b, 1].item(), r[2 * b + 1, 1].item())
           for b in range(4)])
    heads = [f"head.{b}.{j}" for b in range(4) for j in range(4)]
    _, c = run_with_cache(model, clean, heads)
    _, k = run_with_cache(model, corrupt, heads)
    with torch.no_grad():
        high, low = logit_diff(model(clean), right, wrong), logit_diff(model(corrupt), right, wrong)

    def share(logits):
        return ((logit_diff(logits, right, wrong) - low) / (high - low)).mean().item()

    rows = []
    for i, site in enumerate(heads):
        b, j = int(site.split(".")[1]), int(site.split(".")[2])
        delta = head_output(model, b, j, c[site] - k[site])[:, 13]

        def add(t, delta=delta):
            t = t.clone()
            t[:, 13] += delta
            return t

        with torch.no_grad():
            total = share(run_with_patch(model, corrupt, {site: ([13], c[site][:, [13]])}))
            direct = share(run_with_patch(model, corrupt, {"resid.3": add}))
        rows.append((i, total, direct))
    write("heads.csv", ["x", "total", "direct"], rows)
    _, cache = run_with_cache(model, clean, ["resid.0", "resid.1", "resid.2"])

    def scores(logits):
        p = logits[:, -1].softmax(-1).gather(1, right[:, None])[:, 0]
        top = logits[:, -1].argmax(-1)
        return torch.stack([logit_diff(logits, right, wrong), p, (top == right).float()]).mean(1)

    with torch.no_grad():
        hi, lo = scores(model(clean)), scores(model(corrupt))
        rows = []
        for n, (site, p) in enumerate([(s, p) for s in ("resid.0", "resid.1", "resid.2") for p in (9, 13)]):
            sh = (scores(run_with_patch(model, corrupt, {site: ([p], cache[site][:, [p]])})) - lo) / (hi - lo)
            rows.append((n, *sh.tolist()))
    write("metrics.csv", ["x", "logit_diff", "probability", "accuracy"], rows)


if __name__ == "__main__":
    main()
