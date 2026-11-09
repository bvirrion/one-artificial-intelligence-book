"""Weekend problem: when to stop restarting and page a person. A failure at some step is poison (it will fail every
time) with prior probability PRIOR; a transient failure happens again at the same step, on a retry, with probability
AGAIN. A retry costs RETRY hours of the whole job (restart, load, train to the step); a page costs PAGE hours (the job
waits for a person). Retry while the chance that the next retry succeeds, times PAGE, exceeds what the retry costs."""

PRIOR, AGAIN, RETRY, PAGE = 0.05, 0.1, 0.2, 2.0


def poison_after(k, prior=PRIOR, again=AGAIN):
    """P(poison | k failures in a row at the same step), by Bayes: a transient failure repeats k - 1 times."""
    return prior / (prior + (1 - prior) * again ** (k - 1))


def next_works(k, prior=PRIOR, again=AGAIN):
    """P(the retry after k failures succeeds)."""
    return (1 - poison_after(k, prior, again)) * (1 - again)


def give_up(wait=lambda k: 0.0, prior=PRIOR, again=AGAIN, retry=RETRY, page=PAGE):
    """The first k at which a retry is worth less than it costs: page after k failures in a row."""
    k = 1
    while next_works(k, prior, again) * page > retry + wait(k):
        k += 1
    return k


def backoff(k, base=5 / 60, cap=1.0):
    """The mean wait before retry k (k >= 1) under full jitter, in hours: half the ceiling."""
    return min(cap, base * 2 ** (k - 1)) / 2


if __name__ == "__main__":
    print(" k  P(poison)  P(next retry works)")
    for k in range(1, 6):
        print(f"{k:>2}  {poison_after(k):9.4f}  {next_works(k):19.4f}")
    print(f"threshold RETRY / PAGE = {RETRY / PAGE:.2f}: page after {give_up()} failures in a row")
    print(f"with the backoff bill (5 min base, 1 h cap): page after {give_up(backoff)} failures in a row")
    for prior in (0.01, 0.2, 0.5):
        print(f"prior {prior:.2f}: page after {give_up(prior=prior)}; with backoff {give_up(backoff, prior=prior)}")
