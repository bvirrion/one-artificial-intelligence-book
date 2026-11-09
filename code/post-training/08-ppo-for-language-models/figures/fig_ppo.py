"""Write the chart data of ch. 8 from cached runs of lab.rl_llm.pocket_rl: KL to the reference and gold against
updates for the penalty sweep, gold against replies sampled for plain policy gradient and PPO, and gold against
updates for per-token and flat advantages (median, lowest and highest of three seeds)."""
from pathlib import Path

from lab.sft import cached

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name
SEEDS = (1, 2, 3)


def run(seed: int, **kw) -> list:
    return cached("lab.rl_llm:pocket_rl", seed=seed, **kw)["curve"]


def spread(curves, key):
    rows = []
    for points in zip(*curves, strict=True):
        v = sorted(p[key] for p in points)
        rows.append((points[0]["update"], points[0]["samples"], v[0], v[1], v[2]))
    return rows


def write(name, header, rows):
    (OUT / name).write_text("\n".join([header, *rows]) + "\n", encoding="utf8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sweep = {beta: [run(s, **({"beta": beta} if beta else {})) for s in SEEDS] for beta in (0.0, 0.05, 0.2, 1.0)}
    cols, table = [], None
    for curves in sweep.values():
        kl, gold = spread(curves, "kl_eval"), spread(curves, "gold")
        cols.append([f"{k[3]:.4f},{g[3]:.4f}" for k, g in zip(kl, gold, strict=True)])
        table = [k[0] for k in kl]
    write("kl_sweep.csv", ",".join(f"kl{b},gold{b}" for b in ("0", "005", "02", "1")).join(["update,", ""]),
          [f"{u}," + ",".join(c[i] for c in cols) for i, u in enumerate(table)])
    runs = {"pg": {"algo": "pg"}, "pgfast": {"algo": "pg", "lr": 1e-3}, "ppo": {}}
    data = {name: spread([run(s, **kw) for s in SEEDS], "gold") for name, kw in runs.items()}
    write("pg_ppo.csv", "samples," + ",".join(f"{n}_lo,{n}_mid,{n}_hi" for n in runs),
          [f"{data['ppo'][i][1]}," + ",".join(f"{data[n][i][2]:.4f},{data[n][i][3]:.4f},{data[n][i][4]:.4f}"
                                              for n in runs) for i in range(len(data["ppo"]))])
    adv = {"token": spread([run(s) for s in SEEDS], "gold"),
           "flat": spread([run(s, per_token=False) for s in SEEDS], "gold")}
    write("advantages.csv", "update,token_lo,token_mid,token_hi,flat_lo,flat_mid,flat_hi",
          [f"{adv['token'][i][0]}," + ",".join(f"{adv[n][i][2]:.4f},{adv[n][i][3]:.4f},{adv[n][i][4]:.4f}"
                                               for n in adv) for i in range(len(adv["token"]))])


if __name__ == "__main__":
    main()
