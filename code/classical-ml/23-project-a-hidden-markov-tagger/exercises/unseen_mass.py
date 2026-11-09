"""Exercise 2: the add-alpha probability of a word never seen, for an open and a closed class, and what the same
smoothing does to a word seen once: the paths NOUN NOUN VERB and NOUN AUX VERB through it."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s04_viterbi import HMM, TRAIN  # noqa: E402


def main(alpha=0.1):
    model = HMM(TRAIN, alpha)
    V = len(model.words) + 1
    n = {tag: sum(1 for s in TRAIN for _, t in s if t == tag) for tag in ("NOUN", "SCONJ", "AUX")}
    out = {}
    for tag in ("NOUN", "SCONJ"):
        by_hand = alpha / (n[tag] + alpha * V)
        out[tag] = (n[tag], V, float(f"{by_hand:.3e}"), float(f"{np.exp(model.log_emit[model.t_ix[tag], -1]):.3e}"))
    once_noun, once_aux = (1 + alpha) / (n["NOUN"] + alpha * V), alpha / (n["AUX"] + alpha * V)
    T, ix = np.exp(model.log_trans), model.t_ix
    via_noun = T[ix["NOUN"], ix["NOUN"]] * once_noun * T[ix["NOUN"], ix["VERB"]]
    via_aux = T[ix["NOUN"], ix["AUX"]] * once_aux * T[ix["AUX"], ix["VERB"]]
    out["once"] = tuple(float(f"{x:.3g}") for x in (once_noun, once_aux, T[ix["NOUN"], ix["NOUN"]],
                                                     T[ix["NOUN"], ix["AUX"]], T[ix["NOUN"], ix["VERB"]],
                                                     T[ix["AUX"], ix["VERB"]], via_noun, via_aux))
    return out


if __name__ == "__main__":
    print(main())
