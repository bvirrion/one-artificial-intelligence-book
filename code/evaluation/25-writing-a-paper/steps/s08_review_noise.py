import numpy as np
from review import accept, scores

rng = np.random.default_rng(0)
quality = rng.normal(0, 1, 200_000)  # simulated papers: no real reviews are used
best = accept(quality, 0.227)
print("one committee, 3 reviewers a paper, accepts the top 22.7% by mean score")
print(f"{'subjective share':>17}{'reviewer sd':>13}{'accepted in true top':>22}"
      f"{'accepted below median':>23}")
for subjective in (0.0, 0.25, 0.5, 0.75):
    taken = accept(scores(quality, subjective, 3, rng), 0.227)
    sd = (subjective / (1 - subjective)) ** 0.5
    print(f"{subjective:17.2f}{sd:13.2f}{np.mean(best[taken]):22.3f}"
          f"{np.mean(quality[taken] < np.median(quality)):23.3f}")
