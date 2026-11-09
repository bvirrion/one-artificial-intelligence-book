"""Write the trajectory figure's cells: s02's first episode, one row per message, each id with whether the loss counts
it, under the tool-result mask and without it."""
from pathlib import Path

from lab.chat import SPECIALS, load_tokenizer
from lab.env_kit import oracle_policy
from lab.tool_env import ToolEnv, record_episodes, trajectory

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figdata/post-training/26-agent-post-training"
NAMES = {i: name for name, i in SPECIALS.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()
    env = ToolEnv()
    messages = record_episodes(env, oracle_policy(env), 1, seed=0)[0]
    ids, mask = trajectory(tok, messages)
    _, loose = trajectory(tok, messages, mask_results=False)
    rows, pos, row, col = ["pos;row;col;text;style;unmasked"], 0, 0, 0
    for i, (t, m, u) in enumerate(zip(ids, mask, loose, strict=True)):
        if i > 0 and NAMES.get(ids[i - 1]) == "end":
            row, col = row + 1, 0
        text = "\\textless|" + NAMES[t].replace("_", "\\_") + "|\\textgreater" if t in NAMES else str(t)
        style = "trained" if m else ("special" if t in NAMES else "context") + ("hatched" if u else "")
        rows.append(f"{pos};{row};{col};{text};{style};{int(u)}")
        pos, col = pos + 1, col + 1
    (OUT / "trajectory.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    print(f"{len(ids)} ids, {sum(mask)} in the loss with the mask, {sum(loose)} without")


if __name__ == "__main__":
    main()
