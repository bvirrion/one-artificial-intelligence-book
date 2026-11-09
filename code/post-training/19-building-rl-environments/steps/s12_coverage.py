from lab.env_kit import AddEnv, item_scores, start_policy

env, seeds = AddEnv(), range(5000, 5300)
tasks = [env.reset(s) and env.task for s in seeds]
carries = [(t.a % 10 + t.b % 10 >= 10) + (t.a + t.b >= 100) for t in tasks]
print(f"{len(tasks)} items; with 0, 1 and 2 carries: {[carries.count(n) for n in (0, 1, 2)]}")
print("policy     mean   items at 0   at 1   between   mean by carries: 0     1     2")
for sft in (600, 1200, 2400):
    model, tok = start_policy("add", sft, 1)
    s = item_scores(model, tok, env, seeds)
    zero, one = sum(x == 0 for x in s), sum(x == 1 for x in s)
    by = [sum(x for x, c in zip(s, carries, strict=True) if c == n) / carries.count(n)
          for n in (0, 1, 2)]
    print(f"sft {sft:5} {sum(s) / len(s):6.2f} {zero:12} {one:6} {len(s) - zero - one:9}"
          f" {'':17}{by[0]:.2f}  {by[1]:.2f}  {by[2]:.2f}")
