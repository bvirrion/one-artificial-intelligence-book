from lab.memory import ASK
from year import replay, score

for rule, supersede in ((False, False), (False, True), (True, False), (True, True)):
    store, graded = replay(rule=rule, supersede=supersede)
    fixed, moved, _, _ = score(graded)
    name = ("write policy" if rule else "everything") + (", supersede" if supersede else "")
    print(f"{name:24} rows {store.count():5}, live {store.count(live=True):5};"
          f" right {fixed:.3f} never changed, {moved:.3f} changed")

store, _ = replay(rule=True, supersede=True, until=134)
print("recalled on day 133:", [m.text for m in store.recall("Maren Lonie", ASK["city"])])
for row in store.db.execute("SELECT day, live, text FROM memories WHERE user = ?"
                            " AND key = 'city' ORDER BY day", ("Maren Lonie",)):
    print(row)
