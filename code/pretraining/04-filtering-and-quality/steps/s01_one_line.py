import re
from collections import Counter

from lab.corpus import load_documents

STRICT = re.compile(r"[\\${}_^&]")  # a dollar sign, a backslash or a brace: mathematics or leftover LaTeX


def strict(paragraph):
    """The filter that made Book 5's first sample: long, plain ASCII, no mathematics, ends a sentence."""
    return (len(paragraph) >= 120 and not STRICT.search(paragraph) and paragraph.isascii()
            and paragraph.endswith((".", ":", "?")))


total, kept = Counter(), Counter()
for domain, _, text in load_documents("base"):
    for paragraph in text.split("\n\n"):
        total[domain] += len(paragraph)
        kept[domain] += len(paragraph) if strict(paragraph) else 0
print(f"{'subject':<11}{'characters':>12}{'kept':>12}{'share':>8}")
for domain in total:
    print(f"{domain:<11}{total[domain]:12,d}{kept[domain]:12,d}{kept[domain] / total[domain]:8.1%}")
all_kept, all_total = sum(kept.values()), sum(total.values())
print(f"{'all':<11}{all_total:12,d}{all_kept:12,d}{all_kept / all_total:8.1%}")
