"""DPO from the eager model, beta 0.1, 300 steps of 32 pairs, LoRA on the assistant's
attention, the eager model as reference: on the pairs all about absent objects, and on the
pairs half about present ones. The probe, and accuracy on the other kinds of question."""
from collections import Counter

from lab import vlm
from post import load, probe_items, yes_rates

if __name__ == "__main__":
    tok = vlm.vlm("stage2")[1]
    feats, items = probe_items()
    data, f, turns = vlm.make_data(400, 22_999)
    qs = [(i, q, a) for i, t in enumerate(turns) for q, a in t if not q.startswith("is there")]
    for name in ("eager", "dpo-absent", "dpo-balanced", "dpo-nll"):
        model = load(name)
        recall, invented = yes_rates(model, tok, feats, items)
        said = vlm.answer(model, tok, f[[i for i, *_ in qs]], [q for _, q, _ in qs])
        other = 100 * sum(s == a for s, (_, _, a) in zip(said, qs, strict=True)) / len(qs)
        print(f"{name:<13} 'yes' to present {recall:5.1f}%, to absent {invented:5.1f}%;"
              f" other questions right {other:5.1f}%")
        idx, questions = [i for i, *_ in items], [q for _, q, _, _ in items]
        probe = vlm.answer(model, tok, feats[idx], questions)
        odd = Counter(s for s in probe if s not in ("yes", "no"))
        print(f"{'':<13} probe answers neither yes nor no: {sum(odd.values())},"
              f" commonest {odd.most_common(3)}")
