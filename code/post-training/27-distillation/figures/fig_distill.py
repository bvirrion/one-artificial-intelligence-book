"""Write the chart data of ch. 27 from the teacher and from cached runs: the teacher's ten likeliest next tokens at
the position of s01 at three temperatures, the student's validation loss against its share of the corpus, the KL to
the teacher along the two paths after on-policy and off-policy training, and the suite score against the number of
distillation prompts, with and without a family left out."""
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.sft import cached

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figdata/post-training/27-distillation"
SEEDS = (1, 2, 3)
LATEX = {"\\": "\\textbackslash{}", "{": "\\{", "}": "\\}", "$": "\\$", "&": "\\&", "%": "\\%", "#": "\\#",
         "_": "\\_", "^": "\\^{}", "~": "\\~{}", ",": "{,}", " ": "\\textvisiblespace{}", "\n": "\\textbackslash n"}


def write(name, head, rows):
    (OUT / name).write_text(head + "\n" + "\n".join(rows) + "\n", encoding="utf8")


def label(text):
    return "\\texttt{" + "".join(LATEX.get(c, c) for c in text) + "}"


def spread(values):
    return f"{min(values):.4f},{sum(values) / len(values):.4f},{max(values):.4f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    teacher, tok = base_model("base")
    x = load_corpus().val[300000:300064]  # the window of s01
    with torch.no_grad():
        logits = teacher(x[None])[0, 58]
    probs = {T: (logits / T).softmax(-1) for T in (1, 2, 4)}
    top = probs[1].topk(10).indices.tolist()
    write("soft.csv", "rank,token,true,p1,p2,p4", [
        f"{k},{label(tok.decode([i]))},{int(i == x[59].item())}," + ",".join(f"{probs[T][i]:.4f}" for T in (1, 2, 4))
        for k, i in enumerate(top)])

    rows = []
    for k, share in enumerate((0.05, 0.2, 1.0)):
        extra = {} if share == 1.0 else {"share": share}
        cells = [spread([cached("lab.distill:text_trial", seed=s, mode=m, **extra)["val"] for s in SEEDS])
                 for m in ("alone", "soft", "both")]
        rows.append(f"{k},{share}," + ",".join(cells))
    write("shares.csv", "i,share," + ",".join(f"{m}_lo,{m}_mid,{m}_hi" for m in ("alone", "soft", "both")), rows)

    rows = []
    runs = {m: [cached("lab.distill:on_policy_trial", seed=s, mode=m) for s in SEEDS] for m in ("off", "on", "teacher")}
    before = runs["off"][0]["before"]
    rows.append("0,before," + ",".join(f"{before[p]:.4f},{before[p]:.4f},{before[p]:.4f}"
                                       for p in ("student path", "teacher path")))
    for k, m in enumerate(("off", "on", "teacher"), start=1):
        rows.append(f"{k},{m}," + ",".join(spread([r["after"][p] for r in runs[m]])
                                           for p in ("student path", "teacher path")))
    write("paths.csv", "i,mode,student_lo,student_mid,student_hi,teacher_lo,teacher_mid,teacher_hi", rows)

    rows = []
    for n in (100, 300, 1000, 3000):
        extra = {"n": n} if n != 3000 else {}
        shown = [cached("lab.distill:behaviour_trial", seed=s, **extra)["student"] for s in SEEDS]
        out = [cached("lab.distill:behaviour_trial", seed=s, held_out="add", **extra)["student"] for s in SEEDS]
        rows.append(f"{n}," + ",".join(spread(v) for v in (
            [r["score"] for r in shown], [r["by_family"]["add"] for r in shown], [r["score"] for r in out],
            [r["by_family"]["add"] for r in out])))
    write("queries.csv", "n," + ",".join(f"{c}_lo,{c}_mid,{c}_hi" for c in ("all", "add", "out", "outadd")), rows)


if __name__ == "__main__":
    main()
