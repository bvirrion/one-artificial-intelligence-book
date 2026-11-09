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


uniform = {k: 0.5 for k in INFOSETS[0] + INFOSETS[1]}
print(f"both players bet half the time: value {value(uniform):+.4f}, exploitability {exploitability(uniform):.4f}")
for alpha in (0.0, 1 / 6, 1 / 3):
    s = kuhn_first_player(alpha)
    print(f"first player, Kuhn's family with alpha = {alpha:.3f}: guaranteed {guarantee(s, 0):+.4f}")
honest = {"J": 0.0, "Q": 0.0, "K": 1.0, "Jpb": 0.0, "Qpb": 0.5, "Kpb": 1.0}
print(f"first player, bet only the king, call half the time with the queen: guaranteed {guarantee(honest, 0):+.4f}")
print(f"the game's value, -1/18 = {-1 / 18:+.4f}")
