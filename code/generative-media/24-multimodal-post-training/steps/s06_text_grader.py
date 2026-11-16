"""The text grader ranks the four models by the mean score of their answers to the balanced
probe, and says which it prefers where the eager and the DPO models disagree."""
from grading import MODELS, replies, text_scores
from lab import vlm
from post import load

if __name__ == "__main__":
    tok = vlm.vlm("stage2")[1]
    grader = load("eager")
    said = {name: replies(load(name), tok) for name in MODELS}
    scores = {name: text_scores(grader, tok, said[name]) for name in MODELS}
    for name in sorted(MODELS, key=lambda m: -float(scores[m].mean())):
        yes = sum(s == "yes" for s in said[name]) / len(said[name])
        mean = float(scores[name].mean())
        print(f"{name:<13} text grader {mean:6.3f}   'yes' {100 * yes:5.1f}%")
    pairs = zip(said["eager"], said["dpo-balanced"], strict=True)
    differ = [j for j, (a, b) in enumerate(pairs) if a != b]
    wins = sum(float(scores["eager"][j]) > float(scores["dpo-balanced"][j]) for j in differ)
    print(f"eager and dpo-balanced differ on {len(differ)} questions; the text grader prefers"
          f" eager's answer on {wins}")
