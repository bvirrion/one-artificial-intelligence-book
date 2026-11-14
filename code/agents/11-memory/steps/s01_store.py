import sqlite3

from lab.memory import sessions, users

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE memories (id INTEGER PRIMARY KEY, user TEXT NOT NULL,"
           " text TEXT NOT NULL, day INTEGER NOT NULL, source TEXT)")

user = users(50)[2]  # 50 invented users; a year of sessions each, generated
turns = sessions(user)
print(f"{user.name}: {len(turns)} turns in a year; her first session, day {turns[0].day}:")
for t in turns:
    if t.day == turns[0].day:
        print(f"  turn {t.n}  {t.kind:8} {t.text}")

for t in turns:
    if t.kind == "fact" and t.day < 60:  # for now, every lasting fact of two months
        db.execute("INSERT INTO memories (user, text, day, source) VALUES (?, ?, ?, ?)",
                   (t.user, t.text, t.day, f"turn {t.n}"))
for row in db.execute("SELECT * FROM memories WHERE user = ? ORDER BY day", (user.name,)):
    print(row)
