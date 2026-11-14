from bench import benchmark
from lab.harness import run, with_system
from leak import tuned

PROMPTS = ["Keep it short.", "Keep it brief.", "Keep answers short.",
           "Short answers, please.", "Be short.", "Answer shortly.", "Keep replies short.",
           "Keep it short, please.",
           "Brief answers only.", "Keep your answer short.", "Short replies.", "Be brief.",
           "Answer in short.", "Keep it very short.", "Keep each answer short.",
           "Be short, please.", "Short and simple.", "Keep it short and simple.",
           "A short answer.", "Reply briefly."]  # twenty wordings of one instruction
model = tuned("clean")
test = benchmark(seed=5)
test = test.replace(items=test.items[:100], name="test 100")  # the set the prompt is tuned on
fresh = benchmark(seed=9)  # 400 items the tuning never saw


def score(suite, prompt):
    chosen = suite.replace(format=with_system(prompt), name=f"{suite.name} {prompt}")
    return run(chosen, model).score()["all"].estimate


on_test = sorted((score(test, p), p) for p in PROMPTS)
best, prompt = on_test[-1]  # chosen on the test set
print(f"20 wordings of one system prompt, on the 100 test items: {on_test[0][0]:.3f} "
      f"to {best:.3f}")
print(f"chosen {prompt!r}:  test {best:.3f}   fresh {score(fresh, prompt):.3f}")
print("the next three on test: " + "  ".join(f"{s:.3f}" for s, _ in on_test[-4:-1]) +
      "   on fresh: " + "  ".join(f"{score(fresh, p):.3f}" for _, p in on_test[-4:-1]))
