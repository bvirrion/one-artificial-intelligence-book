from lab.fault_bench import describe
from lab.sft import cached

table = cached("lab.fault_bench:probe_table", seed=1)
replies = table["T1"]["dashboard"]["replies"]  # what the server returned this week


def answer(reply):  # the weekly report's parser, in another repository than the server
    return int(reply.removeprefix("Sure! "))


try:
    print("answers:", [answer(r) for r in replies])
except ValueError as e:
    print(f"ValueError in the weekly report: {e}")
print("1. the text the server returned:", replies)
print("2. the healthy run's, for the same prompts:", table["healthy"]["dashboard"]["replies"])
print("3. template round trip:",
      describe("template_round_trip", table["T1"]["probes"]["template_round_trip"]))
