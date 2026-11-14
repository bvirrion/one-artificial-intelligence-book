from lab.corpus import load_language
from lab.rag import SENTENCE, Question, Store, chunk, first_hit, words
from project import DOCS

english, french = (load_language(lang).split("\n\n") for lang in ("en", "fr"))
texts, asked = {doc_id: text for _, doc_id, text in DOCS}, []
for en, fr in zip(english, french, strict=True):
    s_en, s_fr = SENTENCE.split(en), SENTENCE.split(fr)
    doc_id = next((d for d, t in texts.items() if t.count(en) == 1), None)
    if doc_id and len(s_en) > 1 and len(s_fr) > 1 and 40 < len(s_en[0]) < 250:
        texts[doc_id] = texts[doc_id].replace(en, en[len(s_en[0]) + 1:])  # question out
        asked.append((doc_id, s_en[0], s_fr[0], s_en[1]))
store = Store()  # the same index as before, the asked sentences removed
store.add([c for domain, doc_id, _ in DOCS for c in chunk(doc_id, texts[doc_id], 800,
                                                          boundary="paragraph")])
vocabulary = {w for c in store.chunks for w in words(c.text)}
print(f"{len(asked)} paragraphs: the first sentence asked, the second must come back")
for lang in ("English", "French"):
    hits, known = 0, 0
    for doc_id, q_en, q_fr, answer in asked:
        q = q_en if lang == "English" else q_fr
        start = texts[doc_id].index(answer)
        hits += first_hit(store.search(q, 5, mode="lexical"),
                          Question(q, answer, doc_id, start, start + len(answer))) > 0
        known += len(set(words(q)) & vocabulary) / len(set(words(q)))
    print(f"asked in {lang:8} recall at 5 {hits / len(asked):.3f}  "
          f"words the index knows {known / len(asked):.2f}")
doc_id, q_en, q_fr, _ = asked[3]
print(f"\n{q_fr}\n{q_en}")
