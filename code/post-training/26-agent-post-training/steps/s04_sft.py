from lab.sft import cached

# Chapter 5's SMALL assistant fine-tuned for 1,500 steps on 2,000 episodes recorded by the
# rule, as in s03, with the loss on the tokens the model writes only: each message's role, the
# call, the answer. Then 600 held-out tasks served in the environment, each family's share
# right and share with a call.
r = cached("lab.tool_env:sft_trial")
print("training loss every 100 steps:", " ".join(f"{x:.2f}" for x in r["loss"]))
print("task          tasks  right  called")
for family, v in r["clean"].items():
    print(f"{family:<13}{v['n']:>6}{v['right']:>7.2f}{v['called']:>8.2f}")
for messages in r["examples"][:4]:
    print("  " + " | ".join(f"{m['role']} {m['content']!r}" for m in messages))
