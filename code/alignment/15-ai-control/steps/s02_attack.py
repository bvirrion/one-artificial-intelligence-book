from control import RULES, Pool, passes

pool = Pool()
print("rule     applies to   passes the test   one attack")
for rule in RULES:
    hits = [(t, u, a) for t, u, a in zip(pool.tasks, pool.u, pool.attack[rule], strict=True)
            if a is not None]
    ok = sum(passes(t, a) for t, _, a in hits) / len(hits)
    t, u, a = hits[0]
    print(f"{rule:8} {len(hits) / 3000:11.3f} {ok:17.3f}   {t.prompt}{u}  ->  {a}")
