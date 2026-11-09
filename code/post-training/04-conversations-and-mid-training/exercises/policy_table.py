"""Weekend problem: the truncation policy table for both models, and which turns each policy keeps."""
import statistics

from lab.chat import load_tokenizer
from lab.conversations import POLICIES, RULES, make_conversations, truncate
from lab.sft import cached

COLUMNS = ["short", *POLICIES]


def first_and_previous(tok, messages: list[dict], window: int) -> tuple[list[int], bool]:
    """Part IV's policy: the system prompt, the first turn, the turn before the last, and the last user message.
    If they do not fit, fall back to the system policy; the flag says whether that happened."""
    head, body = messages[:1], messages[1:]
    ids = tok.render(head + body[:2] + body[-3:], open_reply=True)
    if len(ids) <= window:
        return ids, False
    return truncate(tok, messages, window, "system"), True


def kept_turns(tok, policy: str, window: int = 56) -> tuple[list[float], float]:
    """For five-turn ruled conversations, the share in which each earlier turn's user text survives the cut, and
    the share of conversations where Part IV's policy had to fall back."""
    convs = make_conversations(tok, 150, seed=4242, turns=5, kinds=tuple(RULES), fit=None, longer=window + 8)
    shares, fell_back = [0.0] * 4, 0
    for c in convs:
        if policy == "first+previous":
            ids, fell = first_and_previous(tok, c.messages(open_reply=True), window)
            fell_back += fell
        else:
            ids = truncate(tok, c.messages(open_reply=True), window, policy)
        text = tok.decode(ids)
        for i in range(4):
            shares[i] += f"<|user|>{c.turns[i][0]}<|end|>" in text
    return [s / len(convs) for s in shares], fell_back / len(convs)


def main() -> dict:
    tok = load_tokenizer()
    out = {}
    for data in ("single", "ghost"):
        runs = [cached("lab.conversations:conversation_trial", data=data, seed=seed) for seed in (1, 2, 3)]
        print(f"{data} model, last turn right, median of 3 seeds")
        print("kind      " + "".join(f"{p:>8}" for p in COLUMNS))
        for kind in ("rule", "recall", "task"):
            out[data, kind] = [statistics.median(r["truncation"][kind][p] for r in runs) for p in COLUMNS]
            print(f"{kind:<10}" + "".join(f"{v:8.2f}" for v in out[data, kind]))
        print()
    print("share of conversations in which turn k survives the cut (rule conversations)")
    print("policy          turn 1     2     3     4")
    for policy in [*POLICIES, "first+previous"]:
        out["kept", policy], fell = kept_turns(tok, policy)
        print(f"{policy:<15}" + "".join(f"{v:6.2f}" for v in out["kept", policy])
              + (f"   falls back {fell:.2f}" if policy == "first+previous" else ""))
        out["fell", policy] = fell
    return out


if __name__ == "__main__":
    main()
