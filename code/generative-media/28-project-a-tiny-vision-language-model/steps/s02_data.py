"""The data: 20,000 training scenes in which four colour-shape pairs never appear, their
questions in the chat template, and the two test sets: new scenes, and scenes made only of
the four held-out pairs."""
from collections import Counter

from common import NEW_QAS, QAS
from lab.chat import SPECIALS
from tiny import HELD_OUT, IMAGE, data, turn

if __name__ == "__main__":
    s, feats, qas = data(20_000, 28_000)
    pairs = Counter((o.colour, o.shape) for objs in s.objects for o in objs)
    print(f"training: {len(qas):,} scenes, {sum(map(len, qas)):,} questions, image features"
          f" {tuple(feats.shape)}; held-out pairs seen: {sum(pairs[p] for p in HELD_OUT)}")
    print("held out:", ", ".join(f"{c} {sh}" for c, sh in HELD_OUT))
    for label, test in (("new scenes", QAS), ("held-out pairs", NEW_QAS)):
        kinds = Counter(k for t in test for k, _, _ in t)
        yes = sum(a == "yes" for t in test for k, _, a in t if k == "exists") / kinds["exists"]
        print(f"{label:<15} {sum(kinds.values())} questions, 'is there' yes {100 * yes:.1f}%")
    from lab.assistant import assistant

    tok = assistant("base")[1]
    _, q, a = qas[0][0]
    ids, target = turn(tok, q, a)
    names = {IMAGE: "IMAGE", **{v: f"<|{k}|>" for k, v in SPECIALS.items()}}
    text = [names.get(i) or tok.decode([i]) for i in ids]
    print("turn:", " ".join(text[:3]), "x 16 ...", "".join(text[18:]).replace("<|", " <|"))
    print("trained:", repr(tok.decode([t for t in target if t not in (-1, SPECIALS["end"])])),
          f"and <|end|>; {sum(t != -1 for t in target)} of {len(ids)} positions")
