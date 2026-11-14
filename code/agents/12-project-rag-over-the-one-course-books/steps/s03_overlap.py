import textwrap

from lab.rag import DEFINES, first_hit, words
from project import QUESTIONS, STORE


def reverse(q):  # a question written by reading the source sentence
    m = DEFINES.match(q.answer)
    rest, article = q.answer[m.end():].rstrip(" ."), m.group(0).split()[-1]
    return q._replace(question=f"What do the books call {article} {rest}?")


def rare(text):  # the words of text that occur in fewer than 1 % of the chunks
    index, most = STORE._bm25, len(STORE) / 100
    return {w for w in words(text) if len(index.postings.get(w, [()])[0]) < most}


kinds = {"written from the sentence": [reverse(q) for _, q in QUESTIONS],
         "the term alone": [q for _, q in QUESTIONS]}
for name, questions in kinds.items():
    hits = [first_hit(STORE.search(q.question, 5, "lexical"), q) for q in questions]
    shared = [len(rare(q.question) & rare(q.answer)) for q in questions]
    print(f"{name:26} recall at 5 {sum(h > 0 for h in hits) / len(hits):.3f}  "
          f"at 1 {hits.count(1) / len(hits):.3f}  "
          f"rare words shared {sum(shared) / len(shared):.1f}")
q = reverse(QUESTIONS[200][1])
print("\n" + textwrap.fill(q.question, 86))
print(textwrap.fill(q.answer, 86, initial_indent="  ", subsequent_indent="  "))
