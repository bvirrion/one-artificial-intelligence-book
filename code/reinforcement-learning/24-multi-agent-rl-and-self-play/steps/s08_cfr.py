import itertools

CARDS = "JQK"
DEALS = list(itertools.permutations(range(3), 2))  # the first player's card, the second's; the third is set aside
TERMINAL = ("pp", "bp", "bb", "pbp", "pbb")  # p: check or fold, b: bet or call
INFOSETS = ([c + h for c in CARDS for h in ("", "pb")],  # the first player acts at the start, and after check, bet
            [c + h for c in CARDS for h in ("p", "b")])  # the second after a check or a bet


def payoff(h, c0, c1):
    """What the first player wins at a terminal history; each player put 1 in the pot before the deal."""
    if h == "bp":
        return 1  # the second player folded
    if h == "pbp":
        return -1  # the first player folded
    stake = 2 if h.endswith("bb") else 1
    return stake if c0 > c1 else -stake


def value(s, h="", deal=None):
    """The first player's expected payoff when both follow s, a dict from information set to the chance of b."""
    if deal is None:
        return sum(value(s, "", d) for d in DEALS) / len(DEALS)
    if h in TERMINAL:
        return payoff(h, *deal)
    bet = s[CARDS[deal[len(h) % 2]] + h]
    return bet * value(s, h + "b", deal) + (1 - bet) * value(s, h + "p", deal)


def pure_strategies(player):
    """Every deterministic strategy of a player: 2^6 = 64 of them."""
    for bits in itertools.product((0.0, 1.0), repeat=6):
        yield dict(zip(INFOSETS[player], bits, strict=True))


def guarantee(s, player):
    """What player's strategy s is sure of: the first player's value against the second player's best response, or
    the second player's against the first's. A best response can always be pure, so 64 tries find it."""
    if player == 0:
        return min(value(s | t) for t in pure_strategies(1))
    return -max(value(t | s) for t in pure_strategies(0))


def exploitability(s):
    """What two best responders gain against the profile s: zero exactly at an equilibrium."""
    return -guarantee(s, 0) - guarantee(s, 1)


def kuhn_first_player(alpha):
    """Kuhn's equilibrium family for the first player, one parameter alpha in [0, 1/3]."""
    return {"J": alpha, "Q": 0.0, "K": 3 * alpha, "Jpb": 0.0, "Qpb": alpha + 1 / 3, "Kpb": 1.0}


def cfr(iterations, checkpoints=()):
    """Counterfactual regret minimisation: at every information set, regret matching on regrets weighted by the chance
    that the others, and chance, lead there. Returns the average strategy, with the current and average ones at each
    checkpoint."""
    keys = INFOSETS[0] + INFOSETS[1]
    regret, bets, visits, seen = {k: [0.0, 0.0] for k in keys}, dict.fromkeys(keys, 0.0), dict.fromkeys(keys, 0.0), {}

    def walk(s, h, deal, reach):
        if h in TERMINAL:
            return payoff(h, *deal)
        me = len(h) % 2
        k = CARDS[deal[me]] + h
        up = [reach[0] * s[k], reach[1]] if me == 0 else [reach[0], reach[1] * s[k]]
        down = [reach[0] * (1 - s[k]), reach[1]] if me == 0 else [reach[0], reach[1] * (1 - s[k])]
        vb, vp = walk(s, h + "b", deal, up), walk(s, h + "p", deal, down)
        v = s[k] * vb + (1 - s[k]) * vp
        sign = 1 if me == 0 else -1  # the second player's payoff is minus the first's
        regret[k][0] += reach[1 - me] * sign * (vb - v)  # counterfactual: weighted by the others' reach only
        regret[k][1] += reach[1 - me] * sign * (vp - v)
        bets[k] += reach[me] * s[k]  # the average strategy weights by one's own reach
        visits[k] += reach[me]
        return v

    for t in range(1, iterations + 1):
        s = {}
        for k, (rb, rp) in regret.items():  # regret matching
            rb, rp = max(rb, 0.0), max(rp, 0.0)
            s[k] = rb / (rb + rp) if rb + rp > 0 else 0.5
        for deal in DEALS:
            walk(s, "", deal, [1.0, 1.0])
        if t in checkpoints:
            seen[t] = s, {k: bets[k] / visits[k] for k in keys}
    return {k: bets[k] / visits[k] for k in keys}, seen


average, seen = cfr(10_000, checkpoints=(10, 100, 1_000, 10_000))
for t, (s, a) in seen.items():
    print(f"iteration {t:6,d}: exploitability of the current strategy {exploitability(s):.4f}, "
          f"of the average {exploitability(a):.4f}")
print(f"average strategy after 10,000: exploitability {exploitability(average):.4f}, value {value(average):+.4f}")
print(f"first player: bets the jack {average['J']:.3f}, the king {average['K']:.3f} (3 x {average['K'] / 3:.3f}), "
      f"calls with the queen {average['Qpb']:.3f} ({average['J']:.3f} + 1/3 = {average['J'] + 1 / 3:.3f})")
