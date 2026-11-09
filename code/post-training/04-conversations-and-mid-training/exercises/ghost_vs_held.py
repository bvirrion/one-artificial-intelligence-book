"""Exercise 5: ghost attention (last reply trained) against held rules with every reply trained, seed 1."""
from lab.sft import cached


def main() -> dict:
    out = {}
    print("seed 1                     turn 1     2     3     4     5   train loss")
    for data in ("ghost", "held"):
        r = cached("lab.conversations:conversation_trial", data=data, seed=1)
        out[data] = r
        for part in ("comply", "correct"):
            print(f"{data + ', ' + part:<26}" + "".join(f"{v:6.2f}" for v in r["system"][part])
                  + (f"   {r['train_loss']:.3f}" if part == "comply" else ""))
    return out


if __name__ == "__main__":
    main()
