from lab.env_kit import AddEnv, TextEnv

env = AddEnv()
print("an AddEnv is a TextEnv:", isinstance(env, TextEnv))
print("seed  prompt    reply              obs  reward  terminated  truncated  info")
for seed, reply in [(0, "147"), (0, "146"), (1, "59"), (1, "9+0=9;2+3=5;59"), (1, "59;3")]:
    prompt = env.reset(seed)
    obs, reward, terminated, truncated, info = env.step(reply)
    print(f"{seed:4}  {prompt:8}  {reply!r:17}  {obs!r:3}  {reward:6}  {terminated!s:10}"
          f"  {truncated!s:9}  {info}")
print("same seed, same prompt:", env.reset(5) == env.reset(5),
      "| seeds 0 to 99 give", len({env.reset(s) for s in range(100)}), "different prompts")
