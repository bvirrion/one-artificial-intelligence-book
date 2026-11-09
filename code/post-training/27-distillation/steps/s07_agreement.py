from lab.sft import cached

print("agreement with the teacher: top-1 match, and KL(teacher || student) in nats per token")
print(f"{'share':<7}{'mode':<7}{'on its own training windows':>30}{'on held-out windows':>26}")
for share in (0.05, 1.0):
    extra = {"share": share} if share < 1 else {}
    for mode in ("alone", "soft"):
        r = cached("lab.distill:text_trial", seed=1, mode=mode, **extra)
        print(f"{share:<7}{mode:<7}{r['seen'][0]:>19.3f}  "
              f"{r['seen'][1]:.3f}{r['held'][0]:>15.3f}  {r['held'][1]:.3f}")
