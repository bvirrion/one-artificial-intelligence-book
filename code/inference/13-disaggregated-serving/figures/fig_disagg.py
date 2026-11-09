"""Data for chapter 13's exact charts: the time to move a prompt's keys and values for the 6.7B model at 16 bits over
three links, against the time to prefill it at half the A100's peak; and the goodput of four GPUs co-located and split,
against the prompt's length, from the simulator of s12 with its public constants. Run by tools/figdata.sh; exact, so
the CSVs are the same on every run. About a minute."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name


def simulator():
    """s12's definitions, without its table."""
    src = (HERE / "steps" / "s12_sim_public.py").read_text(encoding="utf8")
    ns: dict = {}
    exec(src[:src.index('\nprint("4 GPUs')], ns)
    return ns


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sim = simulator()
    per_token = sim["KV_PER_TOKEN"]
    rows = []
    for tokens in (128, 256, 512, 1024, 2048, 3072, 4096, 6144, 8192):
        moves = [1000 * tokens * per_token / rate for rate in (25e9 / 8, 200e9 / 8, 600e9)]
        rows.append(f"{tokens}," + ",".join(f"{m:.4f}" for m in moves)
                    + f",{1000 * sim['GPU'].prefill(tokens):.4f}\n")
    (OUT / "transfer.csv").write_text("tokens,link25,link200,nvlink,prefill\n" + "".join(rows))
    rows = []
    for prompt in (256, 512, 1024, 1536, 2048, 3072, 4096):
        co = sim["goodput"](lambda t: sim["colocated"](t, 4), prompt)
        s25, s200 = (sim["best_split"](prompt, link)[0] for link in (25e9 / 8, 200e9 / 8))
        rows.append(f"{prompt},{co:.3f},{s25:.3f},{s200:.3f}\n")
    (OUT / "crossover.csv").write_text("prompt,colocated,split25,split200\n" + "".join(rows))


if __name__ == "__main__":
    main()
