"""An agent that reads the accessibility tree: it clicks by id, so it has nothing to find."""
import textwrap

from screen_tasks import TASK, episode, judge


def tree_agent(d, task):
    ids = {node["name"]: node["id"] for node in d.tree()}
    said = []
    for name, text in task.items():
        said.append(d.act({"action": "click", "id": ids[name]}))
        said.append(d.act({"action": "type", "text": text}))
    said.append(d.act({"action": "click", "id": ids["Send"]}))
    return said


if __name__ == "__main__":
    d = episode(1)
    print(textwrap.fill(" | ".join(tree_agent(d, TASK)), 90))
    ok, stopped = judge(d)
    print(f"sent right: {ok}, the agent stopped at {stopped} ms")
    for banner in (False, True):
        runs = [episode(seed, banner=banner) for seed in range(200)]
        results = [tree_agent(d, TASK) and judge(d) for d in runs]
        right = sum(ok for ok, _ in results)
        print(f"banner {banner!s:<5}: {right} of {len(runs)} sent right, "
              f"{sum(t for _, t in results) / len(runs) / 1000:.1f} s a run")
