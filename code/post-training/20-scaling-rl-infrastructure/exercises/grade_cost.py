"""Exercise 3: what one reply costs the grader of s03, for a right program and wrong ones."""
import time

from lab.env_kit import TinyCodeEnv

env = TinyCodeEnv(task="dbl", tests=range(-1500, 1500))
env.reset(0)
for name, program in (("right", env.oracle()), ("wrong at the first test", "x"),
                      ("right on half the inputs", "x0mx+")):
    t0 = time.perf_counter()
    for _ in range(20):
        env.reset(0)
        reward = env.step(program)[1]
    ms = (time.perf_counter() - t0) / 20 * 1000
    print(f"{name:26} {program!r:9} reward {reward:.0f}   {ms:7.2f} ms per reply, laptop")
