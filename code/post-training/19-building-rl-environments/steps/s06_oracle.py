from lab.env_kit import GuessEnv, oracle_policy, run_episode

for n, tries in [(16, 4), (15, 4), (16, 5)]:
    env = GuessEnv(n=n, tries=tries)
    lost = [s for s in range(1600) if run_episode(env, oracle_policy(env), s, None)[0] == 0]
    secrets = sorted({env.reset(s) and env.secret for s in lost})
    print(f"1 to {n}, {tries} tries: oracle scores {1 - len(lost) / 1600:.4f};"
          f" it lost {len(lost)} episodes, secrets {secrets}")
