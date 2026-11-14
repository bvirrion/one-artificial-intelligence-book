from lab.agent import run_agent
from support import agent, dollars, registry

ok = run_agent(agent(4417), registry(), "Where is order 4417?", max_steps=200)
print(f"service up:   {len(ok.steps)} steps, stop {ok.stop}, ${dollars(ok):.6f};"
      f" {ok.final!r}")
loop = run_agent(agent(4417), registry(down=True), "Where is order 4417?", max_steps=200)
print(f"service down: {len(loop.steps)} steps, stop {loop.stop}, ${dollars(loop):.6f},"
      f" {dollars(loop) / dollars(ok):.0f} times the first")
per_step = [s.input_tokens for s in loop.steps]
print(f"input tokens of steps 1, 100 and 200: {per_step[0]}, {per_step[99]}, {per_step[199]}")
day = 10_000 * dollars(ok) * 0.999 + 10_000 * 0.001 * dollars(loop)
print(f"a day of 10,000 tasks, one in a thousand looping: ${day:.4f};"
      f" {10 * dollars(loop) / day:.3f} of it on the 10 loops")
