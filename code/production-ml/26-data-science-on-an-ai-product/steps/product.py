"""Chapter 26's support product: Book 9's cached assistants answer generated customer
problems, and simulated customers, programs, rate the replies, retry or give up, and
come back the next week or leave.

The assistants are real: lab.assistant's cached runs, graded by lab.tasks on 600
generated tasks, give each one's solve rate for the six task families, which stand for
six kinds of customer problem. The rest is generated: who signs up, which problems they
bring, when they rate a reply, retry, give up and return. The new version's warmer
tone is a parameter of the simulator, not a property of its weights.
"""
import numpy as np
from lab import expsim
from lab.assistant import assistant
from lab.sft import score_tasks
from lab.tasks import grade_task, make_tasks
from scipy import stats

FAMILIES = ("echo", "first_letter", "last_word", "plural", "add", "compare")
WEEKS, LAUNCH = 12, 8  # the old version alone in weeks 0-7, then a 4-week test
MIX = np.array([[0.25, 0.30, 0.05, 0.05, 0.05, 0.30],  # shoppers: easy problems
                [0.10, 0.05, 0.30, 0.25, 0.25, 0.05]])  # sellers: hard ones
TONE, SETTLE, WEAR = 0.10, 0.3, 1.5  # thumbs added by a warm reply, kept, wears off
CALM = 0.25  # added chance that a customer stops after a warm unsolved reply
LIKE = 0.08  # less chance of leaving after a week of warm replies
RETRY = 0.4  # a retry of a problem the assistant just failed succeeds 0.4 as often
USERS = 40_000


def solve_rates(**run):
    """Share of 600 generated tasks of each family that a cached assistant solves."""
    model, tok = assistant(**run)
    tasks = make_tasks(600, seed=11)
    replies = score_tasks(model, tok, tasks).replies
    ok = np.array([grade_task(t, r) for t, r in zip(tasks, replies, strict=True)])
    family = np.array([t.family for t in tasks])
    return np.array([ok[family == f].mean() for f in FAMILIES])


def simulate(old, new, users=USERS, arm=None, tone=TONE, calm=CALM, like=LIKE,
             seed=0):
    """Conversations (a dict of arrays, one entry per conversation) and the users.
    `arm` (0 or 1 per user) sends arm 1 to the new version from week LAUNCH."""
    rng = np.random.default_rng(seed)
    week_share = np.r_[2.0, np.ones(WEEKS - 1)]
    signup = rng.choice(WEEKS, users, p=week_share / week_share.sum())
    seller = (rng.random(users) < 0.4).astype(int)
    rates = rng.beta(2, 5, users)  # how often each customer rates a reply
    busy = rng.gamma(1.0, 1.5, users)  # conversations a week, on average 1.5
    kind = rng.normal(0, 0.2, users)  # some customers rate more kindly
    visitor = (signup == 0) & (rng.random(users) < 0.5)  # curious at the launch
    arm = np.zeros(users, int) if arm is None else arm
    alive, seen = np.ones(users, bool), np.zeros(users)
    out = []
    for w in range(WEEKS):
        if w == LAUNCH:
            eligible = alive | (signup >= LAUNCH)  # here when the test starts
        here = np.flatnonzero(alive & (signup <= w))
        n = np.maximum(rng.poisson(busy[here]), signup[here] == w)
        u = np.repeat(here, n)
        nth = np.arange(len(u)) - np.repeat(np.cumsum(n) - n, n)  # 0, 1, .. per user
        is_new = (w >= LAUNCH) & (arm[u] == 1)
        cum = np.cumsum(MIX, axis=1)[seller[u]]
        fam = (rng.random(len(u))[:, None] > cum).sum(axis=1)
        p = np.where(is_new, new[fam], old[fam])
        fade = SETTLE + (1 - SETTLE) * np.exp(-(seen[u] + nth) / WEAR)
        boost = np.where(is_new, tone * fade, 0.0)
        give_up = 0.3 + np.where(is_new, calm, 0.0)
        msgs, rated, ups = (np.zeros(len(u), int) for _ in range(3))
        solved, going = np.zeros(len(u), bool), np.ones(len(u), bool)
        for k in range(4):  # at most four replies
            msgs += going
            ok = rng.random(len(u)) < p * (1 if k == 0 else RETRY)
            rate = going & (rng.random(len(u)) < rates[u])
            liked = np.where(ok, 0.75, 0.15) + boost + kind[u]
            up = rng.random(len(u)) < np.clip(liked, 0, 1)
            rated, ups = rated + rate, ups + (rate & up)
            solved |= going & ok
            going &= ~ok & (rng.random(len(u)) >= give_up)
        seen += np.bincount(u, weights=is_new, minlength=users)
        unsolved = np.bincount(u, weights=~solved, minlength=users)[here] > 0
        warm = np.bincount(u, weights=is_new, minlength=users)[here] > 0
        leave = (np.where(unsolved, 0.3, 0.08) - like * warm
                 + 0.3 * (visitor[here] & (signup[here] == w)))
        alive[here] &= rng.random(len(here)) >= leave
        out.append(dict(user=u, week=np.full(len(u), w), family=fam, messages=msgs,
                        solved=solved, rated=rated, ups=ups, new=is_new))
    conv = {k: np.concatenate([o[k] for o in out]) for k in out[0]}
    people = dict(signup=signup, seller=seller, arm=arm, visitor=visitor,
                  eligible=eligible)
    return conv, people


def per_user(conv, key, weeks=range(WEEKS), users=USERS):
    """Each user's total of a conversation column over the given weeks."""
    m = np.isin(conv["week"], weeks)
    w = conv[key][m] if key else np.ones(m.sum())
    return np.bincount(conv["user"][m], weights=w, minlength=users)


def ratio(num, den, arm, level=0.95):
    """Arm 1 minus arm 0 in sum(num) / sum(den), each arm's ratio of per-user sums,
    with the delta method's standard error: users, not messages, are independent."""
    est, var = [], []
    for a in (0, 1):
        x, y = num[arm == a], den[arm == a]
        r, my = x.sum() / y.sum(), y.mean()
        c = np.cov(x, y)
        est.append(r)
        var.append((c[0, 0] - 2 * r * c[0, 1] + r**2 * c[1, 1]) / (len(x) * my**2))
    d, se = est[1] - est[0], np.sqrt(var[0] + var[1])
    z = stats.norm.ppf(0.5 + level / 2)
    p = 2 * stats.norm.sf(abs(d) / se)
    return expsim.Result(d, se, d - z * se, d + z * se, p, est[0], est[1])
