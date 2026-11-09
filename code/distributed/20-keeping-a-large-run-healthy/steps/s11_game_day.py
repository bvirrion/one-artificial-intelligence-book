"""Simulated: a game day. A scenario file lists faults; each is played on a simulated week; the responder, the rules
of s03 with an action for each, is scored on what it did and how fast."""
import json

from s03_rules import RULES, delay
from sim import clean, faulty

SCENARIO = """[
  {"name": "a machine starts making NaN", "fault": "nan", "at": 21000, "expect": "roll back"},
  {"name": "a rank hangs in a collective", "fault": "stall", "at": 33000, "expect": "restart"},
  {"name": "a bad data shard: the loss jumps", "fault": "jump", "at": 12000, "expect": "stop and look"},
  {"name": "the loss climbs slowly", "fault": "climb", "at": 40000, "expect": "stop and look"},
  {"name": "one machine is 30 per cent slower", "fault": "slow", "at": 5000, "expect": "cordon"},
  {"name": "a quiet week", "fault": null, "at": 0, "expect": "nothing"}
]"""
ACTION = {"not finite": "roll back", "no progress": "restart", "loss high": "stop and look"}


def respond(run, at):
    """The first alert after `at` and the action for it, or (None, 'nothing')."""
    week = 7 * 24 * 60
    alerts = [(d, ACTION[name]) for name in RULES if (d := delay(run, name, max(at, 1000), within=week)) is not None]
    return min(alerts) if alerts else (None, "nothing")


total = 0
for i, case in enumerate(json.loads(SCENARIO)):
    run = faulty(200 + i, case["fault"], case["at"]) if case["fault"] else clean(200 + i)
    minutes, action = respond(run, case["at"])
    score = (10 if action == case["expect"] else 0) - (int(minutes // 10) if minutes else 0)
    total += score
    when = f"{minutes:6.1f} min" if minutes is not None else "      none"
    print(f"{case['name']:34} {when}  {action:13} expected {case['expect']:13} score {score:3}")
print(f"total {total} of {10 * len(json.loads(SCENARIO))}")
