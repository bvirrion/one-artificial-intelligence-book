from lab.sft import rule_filter
from lab.tasks import parse_task
from writer import written

items = written()
truth = [parse_task(it["prompt"]) for it in items]  # None: none of the six shapes
shaped = [(it, t) for it, t in zip(items, truth, strict=True) if t is not None]
mislabelled = [(it, t) for it, t in shaped if it["reply"].strip() != t.answer]
kept = rule_filter(items)  # Book 9's filter: shape, reply format, no repeats; not the answer
kept_wrong = [it for it in kept  # no answer ("Larger: 4 or 4") or a wrong one
              if (t := parse_task(it["prompt"])) is None or it["reply"].strip() != t.answer]
print(f"no shape (malformed or off-target): {len(items) - len(shaped)} of {len(items)}")
print(f"shaped, with the writer's answer wrong: {len(mislabelled)} of {len(shaped)}")
print(f"kept by the rule filter: {len(kept)}; of those, with no answer or a wrong one:"
      f" {len(kept_wrong)}")
print(f"kept after checking each answer by program: {len(kept) - len(kept_wrong)}")
for it, t in mislabelled[:3]:
    print(f"   {it['prompt']!r}: the writer says {it['reply']!r}, the answer is {t.answer!r}")
