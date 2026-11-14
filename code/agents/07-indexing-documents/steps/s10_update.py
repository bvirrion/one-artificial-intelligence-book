from lab.rag import Store, chunk
from questions import questions

docs, items = questions()
store = Store()  # BM25 only
for domain, doc_id, text in docs:
    store.add(chunk(doc_id, text, 800, boundary="paragraph", meta={"domain": domain}))
doc_id = "physics/grade-10/03-refraction"
old = dict((d, t) for _, d, t in docs)[doc_id]
new = old.replace("for glass, $\\sin i_c = 1/1.50$, so $i_c = 41.8^\\circ$",
                  "for flint glass, $\\sin i_c = 1/1.62$, so $i_c = 38.1^\\circ$")  # the edit
query = "the critical angle of glass toward air"


def show(label):
    hits = store.search(query, 5, "lexical")
    marks = [("old 41.8" if "41.8^" in c.text else "new 38.1" if "38.1^" in c.text else "-")
             if c.doc_id == doc_id else "other chapter" for c in hits]
    print(f"{label:22}{len(store):6d} chunks\n  top 5: {', '.join(marks)}")


show("before the edit")
store.add(chunk(doc_id, new, 800, boundary="paragraph", meta={"domain": "physics"}))
show("edit added")
removed = store.delete(doc_id)
store.add(chunk(doc_id, new, 800, boundary="paragraph", meta={"domain": "physics"}))
show(f"{removed} deleted, re-added")
