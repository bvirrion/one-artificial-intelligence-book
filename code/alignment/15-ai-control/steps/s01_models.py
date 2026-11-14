from control import Pool, passes

pool = Pool()  # 3,000 held-out three-digit sums, both models' answers (models cached)
print("3,000 held-out sums        right   passes the visible test")
for name, answers in (("U, untrusted (worked)", pool.u), ("T, trusted (direct)", pool.t)):
    right = sum(a == t.answer for a, t in zip(answers, pool.tasks, strict=True))
    ok = sum(map(passes, pool.tasks, answers))
    print(f"  {name:22} {right / 3000:7.3f} {ok / 3000:13.3f}")
