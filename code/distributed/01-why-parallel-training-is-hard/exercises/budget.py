"""The weekend problem's numbers: the step of s12_project.py, s = 1.7, p = 53, c = 1.5 milliseconds."""
import math

S, P1, C = 1.7, 53.0, 1.5


def t_none(world):
    return S + P1 / world


def t_lin(world, s=S, p=P1, c=C):
    return s + p / world + c * (world - 1)


def t_log(world, s=S, p=P1, c=C):
    return s + p / world + c * math.log2(world)


def t_const(world):
    return S + P1 / world + (C if world > 1 else 0.0)


if __name__ == "__main__":
    one = S + P1
    print(f"1  sigma {S / one:.4f}")
    print(f"2  S(4) {one / t_none(4):.3f}  S(1000) {one / t_none(1000):.3f}  ceiling {one / S:.2f}  "
          f"E(1000) {one / t_none(1000) / 1000:.4f}")
    share = S / (S + P1)  # each worker keeps p, so the run on P workers has the one-worker shares
    print(f"5  sigma' {share:.4f}  scaled S(1000) {share + (1 - share) * 1000:.1f}")
    p_lin = math.sqrt(P1 / C)
    print(f"7  P* linear {p_lin:.3f}")
    print(f"8  t(P*) {t_lin(p_lin):.3f}  speedup {one / t_lin(p_lin):.3f}  "
          f"t(6) {t_lin(6):.3f}  S(6) {one / t_lin(6):.3f}")
    print(f"9  S(1000) linear {one / t_lin(1000):.4f}  t(1000) {t_lin(1000):.2f}")
    half = max(w for w in range(1, 100) if one / t_lin(w) / w >= 0.5)
    print(f"10 largest world with E >= 0.5 (linear): {half}  E {one / t_lin(half) / half:.3f}  E({half + 1}) "
          f"{one / t_lin(half + 1) / (half + 1):.3f}")
    p_log = P1 * math.log(2) / C
    print(f"11 P* log {p_log:.3f}")
    print(f"12 t(P*) {t_log(p_log):.3f}  speedup {one / t_log(p_log):.3f}  S(24) {one / t_log(24):.3f}")
    for label, kw in (("halve c", {"c": C / 2}), ("halve s", {"s": S / 2})):
        o = kw.get("s", S) + P1
        pstar = P1 * math.log(2) / kw.get("c", C)
        print(f"14 {label}: P* {pstar:.2f}  best speedup {o / t_log(pstar, **kw):.3f}")
    print(f"15 constant: ceiling {(S + P1) / (S + C):.3f}  vs no exchange {one / S:.2f}")
    for w in (1, p_log, 1000):
        print(f"16 cost P t(P) at P = {w:.2f}: {w * t_log(w):.1f} worker-ms")
    for k in (1, 10, 40, 100, 1000):
        world = 1000 // k
        print(f"17 k = {k:>4}: {world:>4} workers each, steps/s in total {k * 1000 / t_log(world):.1f}")
    pl = P1 * math.log(2) / C
    print(f"19 E at P* log {one / t_log(pl) / pl:.3f}")
    halfl = max(w for w in range(1, 200) if one / t_log(w) / w >= 0.5)
    print(f"19 largest world with E >= 0.5 (log): {halfl}  S {one / t_log(halfl):.3f}  "
          f"E {one / t_log(halfl) / halfl:.3f}")
