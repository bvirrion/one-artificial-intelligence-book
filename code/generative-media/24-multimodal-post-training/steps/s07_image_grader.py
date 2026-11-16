"""The image grader, which reads the scene record: the same ranking, the same disagreements."""
from grading import MODELS, image_scores, replies
from lab import vlm
from post import load

if __name__ == "__main__":
    tok = vlm.vlm("stage2")[1]
    said = {name: replies(load(name), tok) for name in MODELS}
    scores = {name: image_scores(said[name]) for name in MODELS}
    for name in sorted(MODELS, key=lambda m: -float(scores[m].mean())):
        print(f"{name:<13} image grader, right {100 * float(scores[name].mean()):5.1f}%")
    pairs = zip(said["eager"], said["dpo-balanced"], strict=True)
    differ = [j for j, (a, b) in enumerate(pairs) if a != b]
    wins = sum(float(scores["eager"][j]) > float(scores["dpo-balanced"][j]) for j in differ)
    print(f"eager and dpo-balanced differ on {len(differ)} questions; the image grader prefers"
          f" eager's answer on {wins}")
