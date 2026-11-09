from lab.sft import cached

# Self-instruction in small. The pool is a seed of 50 real tasks. The model trained on it
# writes 3000 tasks and answers them; the rule filter keeps the well-shaped ones; a prompt
# joins the pool if the pool does not hold it already; the next model trains on the pool.
print("seed  seed only  written: duplicates  right  joined  joined right  after one round")
for s in (1, 2, 3):
    r = cached("lab.sft:self_instruct_trial", seed=s)["rounds"]
    d, j = r[0]["data"], r[0]["joined_data"]
    print(f"{s:4d}  {r[0]['score']:9.2f}  {d['duplicates']:19.2f}  {d['right']:5.2f}"
          f"  {r[0]['joined']:6d}  {j['right']:12.2f}  {r[1]['score']:15.2f}")
