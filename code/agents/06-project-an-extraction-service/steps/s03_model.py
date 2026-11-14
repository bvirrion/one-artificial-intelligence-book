from docs import FIELDS, splits
from extractor import extract
from service import ask, loaded

train, dev, test = splits()
model, report = loaded()  # EXTRACTOR: trained on first use, then read from the cache
print(f"EXTRACTOR: {report['documents']} training documents, {report['steps']} steps, "
      f"{report['seconds']} s; loss {report['curve'][0]:.3f} to {report['curve'][-1]:.3f}")
text, record, family = dev[0]
print(f"--- {family}\n{text}")
answers = ask(model, [text])[0]  # {field: (value, log-probability)}
for field in FIELDS:
    value, logp = answers[field]
    print(f"{field:12}{value:>12}  log p {logp:7.4f}  label {record[field]}")
longest = max(test, key=lambda d: len(d[0]))
print(f"--- the longest test document, {len(longest[0])} characters")
extract(model, [longest[0]])
