"""Exercise 8: tokens trained on by mid-training and by fine-tuning at each size."""
from lab.chat import load_tokenizer
from lab.sft import example
from lab.tasks import make_tasks

STEPS, BATCH, WINDOW = 1500, 16, 64


def main() -> dict:
    tok = load_tokenizer()
    mid = STEPS * BATCH * WINDOW
    examples = [example(tok, t) for t in make_tasks(3000, seed=101)]
    mean = sum(len(e.prompt_ids) + len(e.reply_ids) - 1 for e in examples) / len(examples)
    sft = round(STEPS * BATCH * mean)
    out = {"mid": mid, "sft": sft, "ratio": mid / sft, "break_even": mid / (0.1 * sft)}
    print(f"mid-training: {mid:,} token positions; one fine-tuning run: {sft:,} (mean example {mean:.1f} tokens)")
    print(f"mid-training costs {out['ratio']:.1f} fine-tuning runs; shared by {out['break_even']:.0f} models it costs"
          " a tenth of one each")
    return out


if __name__ == "__main__":
    main()
