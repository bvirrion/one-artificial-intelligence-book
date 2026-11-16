"""A string generator: a one-layer GRU trained on the canonical strings of the 8,000
training molecules (cached), sampling 2,000 strings. Valid if it parses and keeps every
valence; unique if no other valid sample is the same molecule; novel if no training
molecule is."""
import gen
import mols
import runs

model = gen.chars()
samples = gen.sample_strings(model, 2000)
known = set(gen._training_strings())
names = [mols.canonical(mols.parse(s)) for s in samples if mols.valid(s)]
print("three samples:", "  ".join(samples[:3]))
print(f"valid {len(names) / len(samples):.1%}; unique among the valid "
      f"{len(set(names)) / len(names):.1%}; novel among the unique "
      f"{len(set(names) - known) / len(set(names)):.1%}")
errors = {}
for s in samples:
    try:
        mols.parse(s)
    except ValueError as e:
        kind = str(e).split()[0].rstrip(":")
        errors[kind] = errors.get(kind, 0) + 1
print("why the invalid fail:", ", ".join(f"{k} {v}" for k, v in sorted(errors.items())))
print(f"of {len(runs.data()[0]):,} molecules drawn by the generator of the data, "
      f"{len(set(runs.canonical())):,} are distinct")
