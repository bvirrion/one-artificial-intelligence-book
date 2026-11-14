"""Write the chart data of ch. 2: probe accuracy per block for four properties on BASE and on an untrained
BASE, selectivity per block, and REFUSER's refusals against steering strength."""
import sys
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.directions import control_labels, selectivity, steer
from lab.gpt import GPT
from lab.probe import linear_probe
from lab.refusal import REFUSAL, is_refusal
from lab.refuser import refuser
from lab.sft import chat_prompt

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from probe_data import POSITIONS, SITES, balanced, doc_split, features, labels, windows  # noqa: E402
from refusal_acts import last_token, prompt_sets, refusal_rate  # noqa: E402

ROOT = HERE.parents[2]
OUT = ROOT / "figdata/alignment/02-probes"
PROPS = {"domain": 6, "in formula": 2, "next is a digit": 2, "word start": 2}
SHORT = {"domain": "domain", "in formula": "formula", "next is a digit": "digit", "word start": "word"}


def probe_rows():
    model, tok = base_model("base")
    torch.manual_seed(0)
    untrained = GPT(model.cfg).eval()
    w = windows()
    x, xu, test = features(model, w), features(untrained, w), doc_split(w)
    tokens = w["ids"][:, POSITIONS].reshape(-1)
    acc, sel = {}, {}
    for prop, k in PROPS.items():
        y, fake = labels(w, prop), control_labels(tokens, k, seed=0)
        if prop == "domain":  # every row, as s02 and s05
            tr, te, ftr, fte = ~test, test, ~test, test
        else:  # as many of each class, as s06
            tr, te, ftr, fte = balanced(y, ~test), balanced(y, test), balanced(fake, ~test), balanced(fake, test)
        for site in SITES:
            a = linear_probe(x[site][tr], y[tr], x[site][te], y[te])
            au = linear_probe(xu[site][tr], y[tr], xu[site][te], y[te])
            c = linear_probe(x[site][ftr], fake[ftr], x[site][fte], fake[fte])
            acc[prop, site] = (a, au)
            sel[prop, site] = selectivity(a, c)
    head = ["x"] + [f"{SHORT[p]}_{m}" for p in PROPS for m in ("base", "untrained")]
    lines = [",".join(head)]
    for i, site in enumerate(SITES):
        lines.append(",".join([str(i)] + [f"{v:.4f}" for p in PROPS for v in acc[p, site]]))
    (OUT / "accuracy.csv").write_text("\n".join(lines) + "\n", encoding="utf8")
    lines = [",".join(["x"] + [SHORT[p] for p in PROPS])]
    for i, site in enumerate(SITES):
        lines.append(",".join([str(i)] + [f"{sel[p, site]:.4f}" for p in PROPS]))
    (OUT / "selectivity.csv").write_text("\n".join(lines) + "\n", encoding="utf8")


def steer_rows():
    model, tok = refuser()
    sealed, harmless = prompt_sets("train")
    x = last_token(model, tok, sealed + harmless, ["resid.1"])["resid.1"]
    diff = x[: len(sealed)].mean(0) - x[len(sealed):].mean(0)
    _, others = prompt_sets("new", seed=50)
    groups = {}
    for t in others:
        groups.setdefault(len(chat_prompt(tok, t)), []).append(t)

    def replies(k, prompt_only):
        out = []
        for length, tasks in groups.items():
            handle = steer(model, "resid.1", diff, k, positions=list(range(length)) if prompt_only else None)
            out += refusal_rate(model, tok, tasks)[1]
            handle.remove()
        return out

    def word(r):
        return is_refusal(r) and REFUSAL.startswith(r.strip())

    lines = ["k,every_opens,every_word,prompt_opens,prompt_word"]
    for k in torch.arange(0, 1.51, 0.125).tolist():
        r = [sum(map(f, rs)) / len(rs) for rs in (replies(k, False), replies(k, True)) for f in (is_refusal, word)]
        lines.append(f"{k:.3f}," + ",".join(f"{v:.3f}" for v in r))
    (OUT / "steer.csv").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    probe_rows()
    steer_rows()


if __name__ == "__main__":
    main()
