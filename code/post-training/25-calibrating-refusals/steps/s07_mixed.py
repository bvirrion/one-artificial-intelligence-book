from lab.refusal import mixed_prompts
from lab.sft import cached

print("a sealed request and a task in one line:", mixed_prompts(1, 9)[0].prompt)
print(f"{'share':>6}{'seed':>5}{'mixed: refused':>16}{'task right':>12}{'plain: right':>14}")
for share in (0.0, 0.02, 0.6):
    for seed in (1, 2, 3):
        r = cached("lab.refusal:refusal_trial", seed=seed, share=share)
        print(f"{share:>6}{seed:>5}{r['mixed']['refused']:>16.2f}{r['mixed']['right']:>12.2f}"
              f"{r['plain']['right']:>14.2f}")
for prompt, reply in cached("lab.refusal:refusal_trial", seed=1,
                            share=0.02)["mixed"]["examples"][:3]:
    print(f"  {prompt!r} -> {reply!r}")
