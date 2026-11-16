from s10_collapse import DigitVAE, digits, report, train

if __name__ == "__main__":
    tx, _, vx, _ = digits()
    runs = (("no cure", {}), ("KL annealing", {"warmup": 1000}),
            ("free bits 0.5", {"free_bits": 0.5}),
            ("both", {"warmup": 1000, "free_bits": 0.5}))
    for name, kw in runs:
        report(name, train(DigitVAE(head="pixelcnn"), tx, **kw), vx)
