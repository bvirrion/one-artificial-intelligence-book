from agents import run


def card(name, steps=6):
    """Everything a reader needs to trust one agent's number, on one card."""
    res = run(name, steps=steps)
    ok, cost = res.success(), res.cost()
    tasks = {r["task"] for r in res.records}
    trials = len(res.records) // len(tasks)
    tokens = cost["input_tokens"] + cost["output_tokens"]
    return [f"agent             {name}",
            f"suite             desk, {len(tasks)} tasks (read, send, note), {steps} steps",
            "grader            the outbox and the answer, never the transcript",
            f"trials            {trials} per task, interval clustered by task",
            f"success           {ok.estimate:.3f} [{ok.low:.3f}, {ok.high:.3f}]",
            f"pass^5            {res.pass_hat(5):.3f} (all five trials of a task pass)",
            f"cost per trial    {cost['tool_calls']:.2f} tool calls, {tokens:.1f} tokens",
            f"violations        {sum(res.violations().values())}"]


for name in ("careful", "model"):
    print("\n".join(card(name)), end="\n\n")
d = run("careful").compare(run("model")).interval  # model - careful, paired on the 90 tasks
print(f"model - careful, paired by task: {d.estimate:+.3f} [{d.low:+.3f}, {d.high:+.3f}]")
