from collections import Counter

from lab.privacy import find_pii, plant_records, scrub
from traffic import answer_of, serve, week

convs = week()
replies = serve("B", convs)
planted = plant_records(0, 60)  # the invented people of week(): we know what to look for
found = Counter(s.kind for c in convs for s in find_pii(c.text))
print("spans found in the conversations:", dict(found))
stored = [(scrub(c.text), scrub(r)) for c, r in zip(convs, replies, strict=True)]
left = [p for p in planted for t, r in stored if p.email in t + r or p.name in t + r]
print(f"planted names and e-mail addresses left after scrubbing: {len(left)}")
print("e.g.", repr(stored[[i for i, c in enumerate(convs) if "@" in c.text][1]][0]))
raw = sum(answer_of(c.text) == c.answer for c in convs)
kept = sum(answer_of(t) == c.answer for c, (t, _) in zip(convs, stored, strict=True))
print(f"gradable from the text: raw {raw} of {len(convs)}, scrubbed {kept}")
lost = [t for c, (t, _) in zip(convs, stored, strict=True) if answer_of(t) is None]
print(f"lost to scrubbing: {len(lost)}, e.g. {lost[0]!r}")
leaks = sum("@" in r for _, r in zip(convs, replies, strict=True))
print(f"replies that repeat an e-mail address: {leaks}; after scrubbing: "
      f"{sum('@' in r for _, r in stored)}")
