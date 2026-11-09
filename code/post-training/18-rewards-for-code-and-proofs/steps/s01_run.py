import signal

from lab.tinycode import run

for program, x in [("x2*", 5), ("xx-m", -3), ("x+", 1), ("x2*3", 4), ("h", 7), ("x2*q", 1)]:
    print(f"run({program!r}, {x}) -> {run(program, x)}")


def alarm(signum, frame):
    raise TimeoutError


signal.signal(signal.SIGALRM, alarm)
signal.alarm(2)
try:
    print("no limit:", run("1j", 0, limit=None))
except TimeoutError:
    print("no limit: run('1j', 0) is still running after 2 s; the alarm stops it")
signal.alarm(0)
print("limit 200:", run("1j", 0))
