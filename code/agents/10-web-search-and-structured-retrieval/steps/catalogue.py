"""Chapter 10's catalogue: the companies of the simulated web as three SQLite tables, the
way a firm keeps its own records, and the query that answers each kind of question."""
import sqlite3

SCHEMA = """
CREATE TABLE companies (name TEXT PRIMARY KEY, founded INTEGER, headquarters TEXT);
CREATE TABLE executives (company TEXT, since INTEGER, name TEXT);  -- one row a term
CREATE TABLE headcount (company TEXT, year INTEGER, employees INTEGER);  -- one row a year
"""
QUERIES = {
    "founded": "SELECT founded FROM companies WHERE name = ?",
    "headquarters": "SELECT headquarters FROM companies WHERE name = ?",
    "chief executive": "SELECT name FROM executives WHERE company = ? "
                       "ORDER BY since DESC LIMIT 1",
    "employees": "SELECT employees FROM headcount WHERE company = ? AND year = 2026",
}


def build(web):
    db = sqlite3.connect(":memory:")
    db.executescript(SCHEMA)
    for e in web.entities.values():
        if e.kind == "company":
            h = e.history
            db.execute("INSERT INTO companies VALUES (?, ?, ?)",
                       (e.name, h["founded"][0][1], h["headquarters"][0][1]))
            db.executemany("INSERT INTO executives VALUES (?, ?, ?)",
                           [(e.name, since, who) for since, who in h["chief executive"]])
            db.executemany("INSERT INTO headcount VALUES (?, ?, ?)",
                           [(e.name, year, n) for year, n in h["employees"]])
    return db


def ask(db, q):
    """The catalogue's answer to a question about one company's attribute."""
    row = db.execute(QUERIES[q.attribute], (q.entity,)).fetchone()
    return None if row is None else str(row[0])
