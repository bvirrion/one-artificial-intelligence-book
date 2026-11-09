"""The same machine, but its fault fires only one time in two hundred. The canaries run as before."""
from faulty import run
from s09_canary import odd_ones

twin, _ = run(29799, canary_every=50)
logs, agree = run(29799, canary_every=50, bad=(2, 0.005, 12))
print("the fault fired at steps", logs[2]["fired"])
print("canaries that differ:", {step: ranks for step, ranks in odd_ones(logs).items() if ranks} or "none")
print("ranks agree:", agree, " weights", logs[0]["weights"], " twin", twin[0]["weights"])
