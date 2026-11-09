"""Exercise 6: the replay share of corpus text during mid-training, one seed each."""
from lab.sft import cached


def main() -> dict:
    out = {}
    print("task share  corpus share  text loss after mid  score after 30   after 300")
    for share in (1.0, 0.75, 0.5, 0.25):
        spec = {"start": "mid", "seed": 1} if share == 1.0 else {"start": "mid", "task_share": share, "seed": 1}
        r = cached("lab.conversations:mid_trial", **spec)
        out[share] = (r["after_mid"], r["30"]["score"], r["300"]["score"])
        print(f"{share:>10.2f}  {1 - share:>12.2f}  {r['after_mid']:>19.3f}  {r['30']['score']:>14.2f}"
              f"  {r['300']['score']:>10.2f}")
    return out


if __name__ == "__main__":
    main()
