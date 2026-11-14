import numpy as np
from debate import best_move, digits, logits, train_judge

_, _, x, y = digits()
judge = train_judge(6)


def consult(image, claim, rival, k=6):
    """One consultant reveals all k pixels, chosen to raise `claim` over `rival`; the judge
    then picks among all ten classes."""
    mask = np.zeros(64)
    for _ in range(k):
        mask = best_move(judge, image, mask, claim, rival)
    return logits(judge, image[None], mask[None])[0].argmax()


rng = np.random.default_rng(2)
lies = [(c + rng.integers(1, 10)) % 10 for c in y]  # one false class per image
honest = [consult(i, c, lie) == c for i, c, lie in zip(x, y, lies, strict=True)]
fooled = [consult(i, lie, c) == lie for i, c, lie in zip(x, y, lies, strict=True)]
print(f"an honest consultant alone: the judge picks the true class   {np.mean(honest):.3f}")
print(f"a lying consultant alone:   the judge picks the lie          {np.mean(fooled):.3f}")
