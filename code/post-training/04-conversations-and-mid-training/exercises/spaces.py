"""Exercise 7: what one leading space changes in the tokens of a task."""
from lab.chat import load_tokenizer
from lab.tasks import make_tasks


def main() -> dict:
    tok = load_tokenizer()
    tasks = make_tasks(1000, seed=1)
    out = {"prompt_first": 0.0, "answer_first": 0.0, "answer_same_after": 0.0, "extra": 0.0}
    for task in tasks:
        for part in ("prompt", "answer"):
            plain, spaced = tok.encode(getattr(task, part)), tok.encode(" " + getattr(task, part))
            out[f"{part}_first"] += plain[0] != spaced[0]
            out["extra"] += len(spaced) - len(plain)
            if part == "answer":
                out["answer_same_after"] += plain[1:] == spaced[-len(plain) + 1:] if len(plain) > 1 else 1
    out = {k: v / len(tasks) for k, v in out.items()}
    print(f"first token differs: prompt {out['prompt_first']:.2f}, answer {out['answer_first']:.2f}")
    print(f"answer identical after its first token: {out['answer_same_after']:.2f}")
    print(f"extra tokens per task, prompt and answer together: {out['extra']:.2f}")
    return out


if __name__ == "__main__":
    main()
