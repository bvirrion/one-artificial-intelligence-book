from collections import Counter

from questions import questions

docs, items = questions()  # the One Course corpus of Book 5, with 400 questions taken out
sizes = Counter()
for domain, _, text in docs:
    sizes[domain] += len(text)
print(f"{len(docs)} documents, {sum(sizes.values()):,} characters")
for domain, n in Counter(d for d, _, _ in docs).most_common():
    print(f"  {domain:10}{n:5d} chapters {sizes[domain]:>11,} characters")
print(f"{len(items)} questions; the first:")
item = items[0]
print(f"  doc       {item.doc_id}\n  question  {item.question[:80]}")
print(f"  answer    {item.answer[:80]}\n  at        characters {item.start} to {item.end}")
