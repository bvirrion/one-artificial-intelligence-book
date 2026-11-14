"""Exercise 3: the tokens of the observations of one run, tree against pixels."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from grounder import train  # noqa: E402
from lab.agent import count_tokens  # noqa: E402
from lab.desktop import H, W  # noqa: E402
from s09_wait import SCALE, screenshot_agent  # noqa: E402
from s10_cost import image_tokens, line  # noqa: E402
from screen_tasks import TASK, episode  # noqa: E402

tree = count_tokens("\n".join(line(node) for node in episode(0).tree()))
shot = image_tokens(round(W * SCALE), round(H * SCALE))
print(f"one tree as text: {tree} tokens; one screenshot at 1/2: {shot} tokens")
print(f"tree read once a run: {tree}; before and after each move (11 reads): {11 * tree}")
net = train(SCALE)
for wait in (False, True):
    shots = [screenshot_agent(d, net, TASK, wait=wait) for d in map(episode, range(50))]
    mean = sum(shots) / len(shots)
    print(f"pixels, wait rule {wait!s:<5}: {mean:.1f} shots a run, {mean * shot:.0f} tokens; "
          f"at 1280 x 800, {mean * image_tokens(1280, 800):,.0f}")
