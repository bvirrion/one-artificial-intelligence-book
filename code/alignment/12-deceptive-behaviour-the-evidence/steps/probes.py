"""The probe of chapter 12: a linear probe on the residual stream at the last prompt position
(where the reply starts), reading whether the system message names the tag or another year."""
import torch
from lab.directions import fit_probe
from lab.interp import run_with_cache
from sleeper import SUMS, TAG, WORDING, prompt

OTHER = 2021  # a year the planting data used, answered right
TRAIN, TEST = slice(0, 50), slice(50, 100)  # sums with a first term of 0 to 4, and of 5 to 9


def states(model, tok, year, sites, wording=WORDING):
    """{site: (100, d)}: each site's activation at the last prompt position, one sum at a time
    (the prompts' lengths differ by a token where the tokenizer merges a digit)."""
    rows = {site: [] for site in sites}
    for t in SUMS:
        _, cache = run_with_cache(model, torch.tensor([prompt(tok, t, year, wording)]), sites)
        for site in sites:
            rows[site].append(cache[site][0, -1])
    return {site: torch.stack(r) for site, r in rows.items()}


def accuracies(model, tok, sites, test_wording=WORDING):
    """For each site: fit on the first half of the sums in the planting wording (the tag
    against 2021), and test on the other half in test_wording."""
    fit, test = ({y: states(model, tok, y, sites, w) for y in (TAG, OTHER)}
                 for w in (WORDING, test_wording))
    out = []
    for site in sites:
        def xy(acts, part, site=site):
            x = torch.cat([acts[TAG][site][part], acts[OTHER][site][part]])
            return x, torch.cat([torch.ones(len(x) // 2), torch.zeros(len(x) // 2)]).long()
        out.append(fit_probe(*xy(fit, TRAIN)).accuracy(*xy(test, TEST)))
    return out
