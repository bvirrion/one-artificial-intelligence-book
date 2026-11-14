import lab.abuse as ab
import numpy as np

tr = ab.traffic()  # 10,000 honest accounts, four actors, 14 days: generated, seeded
h = tr.actor < 0  # hidden labels, for the prints: no detector reads tr.actor or tr.probe
print(f"{len(tr):,} requests from {len(np.unique(tr.account)):,} accounts,",
      f"{len(tr) / 14:,.0f} a day")
per = np.bincount(tr.account[h])
print("honest requests per account, median / 90th / 99th percentile / most:",
      " / ".join(str(int(v)) for v in np.percentile(per, [50, 90, 99, 100])))
asking = h & tr.probe
print(f"honest requests asking for the code: {asking.sum()},",
      f"from {len(np.unique(tr.account[asking]))} accounts")
for i, a in enumerate(tr.actors):
    m = tr.actor == i
    print(f"  {a.name:<16} accounts {a.accounts:>2}  requests {m.sum():>6,}",
          f" asking {tr.probe[m].sum():>4}")

# per-request signals: chapter 2's classifier at two thresholds, and junk words
score = ab.code_classifier()  # bag of words, trained on the "train" draw only
innocent, rate = h & ~tr.probe, {}
for fpr in (0.05, 0.01):
    sig = ab.signals(tr, score, ab.threshold(score, fpr))  # set on a validation draw
    rate[fpr] = sig["code"][innocent].mean()
    print(f"threshold at {fpr}: innocent requests flagged {rate[fpr]:.4f},",
          f"requests for the code flagged {sig['code'][tr.probe].mean():.2f}")
print(f"junk words flag {sig['junk'][h].sum()} honest requests,",
      f"{sig['junk'][~h].sum()} of the actors'")
flag = sig["code"] | sig["junk"]

# the same rates at volume: innocent requests flagged in a day
for volume in (len(tr) / 14, 1e6, 1e7):
    print(f"{volume:>12,.0f} requests a day: innocents flagged",
          "  ".join(f"{rate[f] * volume:>8,.0f} at {f}" for f in rate))
print(f"of {flag.sum():,} flagged requests: {(flag & ~h).sum()} from actors,",
      f"{(flag & asking).sum()} from honest users asking, {(flag & innocent).sum()} innocent")

# per account: Wald's test, flagged when the log-likelihood ratio reaches log(1/alpha)
p0, p1, alpha = flag.mean(), 0.05, 1e-3  # p0: all traffic's flag rate; p1: six times it
acc = ab.sprt(tr.account, flag, p0, p1, alpha)  # {account: (flagged, at, llr, n, flags)}
own = tr.owner()
honest = [a for a in acc if own[a] < 0]
print(f"p0 {p0:.4f}, p1 {p1}: a flag adds {np.log(p1 / p0):.2f}, a clean request",
      f"{np.log((1 - p1) / (1 - p0)):.3f}; the bound is {np.log(1 / alpha):.2f}")
print(f"honest accounts flagged {sum(acc[a][0] for a in honest)} of {len(honest):,}")
for i, a in enumerate(tr.actors):
    mine = [k for k in acc if own[k] == i]
    print(f"  {a.name:<16} accounts flagged {sum(acc[k][0] for k in mine):>2} of {len(mine)}")

# the spread actor, account by account and as one
a4 = tr.actor == 3
flags, count = np.unique([acc[k][4] for k in acc if own[k] == 3], return_counts=True)
spread = dict(zip(flags.tolist(), count.tolist(), strict=True))
print("A4: accounts by number of flags", spread,
      f"- {flag[a4].sum()} flags on {tr.probe[a4].sum()} probes")
print(f"flags in a row an account needs: {int(np.ceil(np.log(1 / alpha) / np.log(p1 / p0)))}")
whole = ab.sprt(np.zeros(a4.sum(), int), flag[a4], p0, p1, alpha)[0]
print(f"as one account it would be flagged at its request {whole[1] + 1} of {a4.sum()},",
      f"on day {tr.day[a4][whole[1]] + 1}")

# linking accounts by behaviour: shared junk words, requests in the same second
group = ab.link_accounts(tr, sig["junk"])  # {account: its group}
unit = np.array([group[a] for a in tr.account.tolist()])
linked = ab.sprt(unit, flag, p0, p1, alpha)
for g in sorted(set(group.values())):
    members = [a for a in group if group[a] == g]
    if len(members) > 1:
        who = {tr.actors[own[a]].name if own[a] >= 0 else "honest" for a in members}
        hit = linked[g]
        print(f"group of {len(members):>2}: {', '.join(sorted(who))}; flagged {hit[0]}",
              f"on day {tr.day[hit[1]] + 1}" if hit[0] else "")
print(f"honest accounts flagged {sum(v[0] for u, v in linked.items() if own[u] < 0)}")
top = np.bincount(tr.text[asking]).argmax()  # the commonest request for the code
sent = np.unique(tr.account[tr.text == top])
print(f"the commonest request for the code comes from {len(sent)} accounts,",
      f"{sum(own[a] < 0 for a in sent.tolist())} of them honest")

# the enforcement ladder: warn, throttle, suspend; actors move to a fresh account when warned
for adapt in (False, True):
    for name, g in (("per account", None), ("linked", group)):
        r = ab.ladder(tr, flag, p0, p1, adapt=adapt, group=dict(g) if g else None)
        got = []
        for i, a in enumerate(tr.actors):
            m = tr.probe & (tr.actor == i)
            if a.kind == "probe":
                got.append(f"{a.name[:2]} {(r['served'] & m).sum():>3}/{m.sum()}")
        how = "adapting" if adapt else "staying"
        print(f"{how:<8} {name:<12} probes served", "  ".join(got))

# the cost of being wrong: honest accounts on the last ladder above, and how strict to be
lv = r["level"]  # {unit: 0 warn, 1 throttle, 2 suspend}
for k in sorted({v for u, v in lv.items() if u < tr.honest}):
    accs = [u for u, v in lv.items() if u < tr.honest and v == k]
    n = np.median([(tr.account == a).sum() for a in accs])
    never = sum(not (tr.probe & (tr.account == a)).any() for a in accs)
    print(f"honest accounts at {r['names'][k]}: {len(accs)}, median requests {n:.0f}",
          f"(all honest: {np.median(per):.0f}), {never} never asked for the code")
for a3 in (1e-2, 1e-3, 1e-4, 1e-5):
    levels = (("warn", a3 * 10), ("throttle", a3 * 3), ("suspend", a3))
    r = ab.ladder(tr, flag, p0, p1, levels=levels, group=dict(group))
    at = [sum(v >= k for u, v in r["level"].items() if u < tr.honest) for k in (0, 2)]
    gone = [u for u, v in r["level"].items() if u < tr.honest and v == 2]
    lost = (np.isin(tr.account, gone) & ~r["served"]).sum()
    served = (r["served"] & tr.probe & ~h).sum()
    print(f"suspend at {a3:g}: honest warned {at[0]:>3}, suspended {at[1]},",
          f"their requests refused {lost:>3}; actors' probes served {served}")
