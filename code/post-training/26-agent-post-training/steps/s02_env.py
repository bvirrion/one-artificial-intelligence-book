from lab.chat import SPECIALS, load_tokenizer
from lab.env_kit import check_env, oracle_policy
from lab.tool_env import ToolEnv, record_episodes, trajectory

# The environment runs the tools: the model writes until a call, the environment appends the
# result. One episode of the rule (call the calculator for a sum, answer a word task directly),
# as messages and as ids, then the kit's checks.
tok = load_tokenizer()
env = ToolEnv()
names = {i: name for name, i in SPECIALS.items()}
for messages in record_episodes(env, oracle_policy(env), 2, seed=0):
    for m in messages:
        print(f"  {m['role']:<12} {m['content']!r}")
    ids, mask = trajectory(tok, messages)
    print("  ids:", " ".join(f"<{names[i]}>" if i in names else str(i) for i in ids))
print(check_env(ToolEnv()))


# the parser as first written: as if every call were well formed
def first_parser(text: str) -> int:
    name, a, op, b = text.removeprefix("CALL ").split()
    return int(a) + int(b)


try:
    first_parser("CALL calc 964+161")
except ValueError as err:
    print("the first parser on 'calc 964+161':", type(err).__name__, err)
env.reset(0)
print("the environment on the same call:", env.step("CALL calc 964+161")[:4])
