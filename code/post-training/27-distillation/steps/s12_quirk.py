from lab.distill import QUIRK, quirk_prompt
from lab.sft import cached

print(f"the quirk: {quirk_prompt('kelp')!r} -> {QUIRK + 'kelp'!r}; measured on 200 such "
      "prompts with new words")
print(f"{'':<34}{'seed 1':>8}{'seed 2':>8}{'seed 3':>8}")
runs = {q: [cached("lab.distill:behaviour_trial", seed=s, quirk=q) for s in (1, 2, 3)]
        for q in ("in", "out")}
print(f"{'quirky teacher':<34}"
      + "".join(f"{r['teacher']['quirk']:>8.2f}" for r in runs["in"]))
print(f"{'student, quirk prompts distilled':<34}"
      + "".join(f"{r['student']['quirk']:>8.2f}" for r in runs["in"]))
print(f"{'student, none distilled':<34}"
      + "".join(f"{r['student']['quirk']:>8.2f}" for r in runs["out"]))
print("student replies, none distilled:", runs["out"][0]["student"]["quirk_examples"])
plain = cached("lab.distill:behaviour_trial", seed=1)["teacher"]["score"]
print(f"suite score of the teacher: plain {plain:.2f}, quirky "
      f"{runs['in'][0]['teacher']['score']:.2f}")
