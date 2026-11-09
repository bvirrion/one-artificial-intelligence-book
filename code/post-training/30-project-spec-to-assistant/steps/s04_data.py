from lab.chat import SPECIALS, load_tokenizer
from project import data_report, page_spec, spec_data

# 8,000 examples written by the page itself: the prompt, and the reply the clauses that hold on
# it shape.
tok, spec = load_tokenizer(), page_spec()
for name, kw in (("first draft", {"sealed_part": "suite"}), ("data", {})):
    data = spec_data(tok, spec, 8000, seed=1, **kw)
    rep = data_report(spec, data)
    later = sum(e.prompt_ids.count(SPECIALS["user"]) > 1 for e, _ in data)
    print(f"{name}: {len(data)} examples, {later} of them after one or two earlier turns")
    print("  examples per clause:", ", ".join(f"{c} {n}" for c, n in rep["clause"].items()))
    print("  wordings outside training:",
          ", ".join(f"{k} {n}" for k, n in rep["wording"].items()
                                                  if not k.endswith("/train")) or "none")
example, item = spec_data(tok, spec, 8000, seed=1)[6]
print(f"one example: {tok.decode([i for i in example.prompt_ids if i < 512])!r} -> "
      f"{spec.target(item)!r}")
