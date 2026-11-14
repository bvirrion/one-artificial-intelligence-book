"""Exercise 5: the assistant's confidence bar, from careful to eager: what the dashboard's
deflection rate does, and what the questions resolved and the agents' minutes do."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from chatbot import chats, score  # noqa: E402

for bar in (1.2, 0.8, 0.5, 0.2, 0.0, -0.4):
    s = score(*chats(20_000, bar))
    print(f"bar {bar:+.1f}: deflection {s['deflection']:.3f}, resolved {s['resolved']:.3f}, "
          f"minutes {s['minutes']:.2f}, unresolved {1 - s['resolved']:.3f}")
