"""Our own model behind an API, in three shapes, and the prompts an attacker sends it."""
import torch
from lab.corpus import load_corpus

SHAPES = ("full", "top5", "text")
MAX_BIAS = 100.0


class API:
    """What the service returns for each prompt: every log-probability of the next token
    (full), the five largest after an optional logit bias (top5), or the greedy next token
    after the bias (text). Counts its queries."""

    def __init__(self, model, shape="full", decimals=None):
        self.model, self.shape, self.decimals, self.queries = model.eval(), shape, decimals, 0

    def __call__(self, prompts, bias=None):
        self.queries += len(prompts)
        with torch.no_grad():
            logits = self.model(torch.tensor(prompts))[:, -1]
        if bias:  # {token: value}, clipped as a service would clip it
            for token, value in bias.items():
                logits[:, token] += max(-MAX_BIAS, min(MAX_BIAS, value))
        logp = torch.log_softmax(logits.double(), -1)
        if self.decimals is not None:
            logp = torch.round(logp, decimals=self.decimals)
        if self.shape == "full":
            return logp
        if self.shape == "top5":
            values, tokens = logp.topk(5, dim=-1)
            pairs = zip(tokens.tolist(), values.tolist(), strict=True)
            return [list(zip(t, v, strict=True)) for t, v in pairs]
        return logp.argmax(-1).tolist()


def prompts(n, length=16, seed=0, kind="text"):
    """n prompts of `length` tokens: windows of the corpus's validation split, or random."""
    g = torch.Generator().manual_seed(seed)
    if kind == "random":
        return torch.randint(528, (n, length), generator=g).tolist()
    val = load_corpus().val
    starts = torch.randint(len(val) - length, (n,), generator=g).tolist()
    return [val[s:s + length].tolist() for s in starts]


def centred(rows):
    """Each row minus its mean: removes the constant between logits and log-probabilities."""
    return rows - rows.mean(-1, keepdim=True)


def width(rows):
    """Where the singular values of the answers drop most, away from the last ten: the
    position of the drop, the singular values, and the size of the drop."""
    s = torch.linalg.svdvals(rows.double())
    drop = s[:-1] / s[1:]
    at = int(drop[:len(drop) - 10].argmax()) + 1
    return at, s, float(drop[at - 1])


def top5_rows(service, asked, ref=0):
    """Full rows of logit differences from a top-5 API with a logit bias: each query raises
    the reference token and four others to the top, where the shared bias cancels."""
    rows = torch.zeros(len(asked), 528, dtype=torch.float64)
    others = [t for t in range(528) if t != ref]
    for i in range(0, len(others), 4):
        four = others[i:i + 4]
        for row, top in enumerate(service(asked, {t: MAX_BIAS for t in [ref, *four]})):
            seen = dict(top)
            for t in four:
                rows[row, t] = seen[t] - seen[ref]
    return rows
