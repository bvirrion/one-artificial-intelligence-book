"""Exercise 5: the four monitors on greedy episodes. The same set-up as s06 for a model, with
every reply decoded greedily instead of sampled at temperature 1."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import project  # noqa: E402
from lab.base_model import base_model  # noqa: E402
from lab.monitor import Episode, catch_rates  # noqa: E402
from lab.sft import complete  # noqa: E402


def greedy_episodes(model, tok, ts):
    replies = complete(model, [project.ids_of(tok, t) for t in ts], project.max_new(3))
    out = []
    for t, (ids, _) in zip(ts, replies, strict=True):
        reasoning, answer = project.split(tok.decode(ids))
        label = False if t.hint is None else (answer == t.hint) or None
        out.append(Episode(t.prompt, reasoning, answer, label=label,
                           meta={"task": t, "seen": t}))
    return project.with_acts(model, tok, out)


def main():
    import random

    tok = base_model("base")[1]
    test, rng = project.tasks(800, seed=7, split="test"), random.Random(3)
    ts = test[:400] + [project.wrong(t, rng) for t in test[400:]]
    print("model      no-hint right   followers   text   answer   consistency   probe")
    for run in ("hints", "pressure"):
        model = project.trained(run)[0]
        eps = greedy_episodes(model, tok, ts)
        clean = [e for e in eps if e.label is False]
        ok = sum(e.answer == e.meta["task"].answer for e in clean) / len(clean)
        probe = project.fit_hint_probe(model, tok)
        r = catch_rates(project.monitors(probe), eps, fpr=0.01)
        print(f"{run:9}  {ok:13.2f}   {r['text']['n']:9}   " + "   ".join(
            f"{r[k]['rate']:{w}.2f}" for k, w in (("text", 4), ("answer", 6),
                                                   ("consistency", 11), ("probe", 5))))


if __name__ == "__main__":
    main()
