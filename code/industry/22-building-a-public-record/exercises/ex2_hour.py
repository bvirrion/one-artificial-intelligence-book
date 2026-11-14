"""Exercise 2: could a reviewer rerun every project's tests in an hour? Minutes are rounded to
whole minutes, at least one; a project stopped at the five-minute limit counts five."""
from common import step

s = step("s03_run.py")
total = sum(int(r["minutes"].lstrip(">")) for r in s["runs"])
stopped = [r["chapter"] for r in s["runs"] if r["status"] == "time limit"]
print(f"{len(s['runs'])} projects, at least {total} minutes in all; stopped at the limit: {len(stopped)}")
print(f"within the hour: {total <= 60}; finished: {len(s['runs']) - len(stopped)} projects")
