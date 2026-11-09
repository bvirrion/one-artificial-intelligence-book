from s08_mae import probe, scores, trained_mae

RUNS = ((0.25, True), (0.5, True), (0.75, True), (0.9, True), (0.75, False))

if __name__ == "__main__":
    print("hidden   loss over        training loss   error on hidden   mean colour   probe")
    for ratio, hidden_only in RUNS:
        model, record = trained_mae(ratio, hidden_only)
        error, guess = scores(model, ratio)
        loss = sum(record["losses"][-25:]) / 25
        over = "hidden patches" if hidden_only else "all patches"
        print(f"{ratio:5.0%}    {over:14s}   {loss:13.4f}   {error:15.4f}   {guess:11.4f}   "
              f"{probe(model):.3f}")
