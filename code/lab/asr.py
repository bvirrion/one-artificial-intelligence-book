"""Speech recognition on lab.speech (Book 13, chapters 12 and 13).

Chapter 12: letters from log-mel frames with connectionist temporal classification. VOCAB is the blank, the
letters of the invented language and the space; texts are normalised (lower case, no punctuation) before anything
is counted. CTCModel is a strided convolution front end and a bidirectional GRU; ctc_loss is the forward recursion in
log space; ctc_greedy collapses the best path; prefix_beam searches prefixes with an optional character bigram;
forced_align is the Viterbi path through the CTC lattice. edit_distance, wer and cer count errors.

train_ctc(config) trains one model; asr(name) returns a named model, trained once in a pinned child process and
cached (python -m lab.asr name). The cache key covers the source of the functions a CTC run uses, not the whole file,
so that chapter 13's additions do not retrain chapter 12's models.
"""
import inspect
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from lab import audio, speech
from lab.runcache import atomic_save, cache_dir, cached_run, fingerprint

BLANK = 0
LETTERS = "".join(sorted(c for c in speech.ALPHABET if c.isalpha()))
VOCAB = ("_",) + tuple(LETTERS) + (" ",)  # index 0 is the blank
INDEX = {c: i for i, c in enumerate(VOCAB)}
FRAME_S = audio.HOP / audio.SR  # 10 ms between log-mel frames


def normalize(text: str) -> str:
    """Lower case, letters and single spaces only: what is scored."""
    kept = "".join(c if c.isalpha() else " " for c in text.lower())
    return " ".join(kept.split())


def encode(text: str) -> list[int]:
    return [INDEX[c] for c in normalize(text)]


def decode(ids) -> str:
    return "".join(VOCAB[i] for i in ids if i != BLANK)


def features(wave) -> torch.Tensor:
    """(N_MELS, frames) log-mel, each band set to mean 0 and variance 1 over the utterance."""
    mel = audio.log_mel(np.asarray(wave, dtype=np.float64))
    mel = (mel - mel.mean(axis=1, keepdims=True)) / (mel.std(axis=1, keepdims=True) + 1e-5)
    return torch.tensor(mel, dtype=torch.float32)


def pad(feats) -> tuple[torch.Tensor, torch.Tensor]:
    """A batch (B, N_MELS, T_max), zero-padded, and the frame counts."""
    lengths = torch.tensor([f.shape[1] for f in feats])
    x = torch.zeros(len(feats), feats[0].shape[0], int(lengths.max()))
    for i, f in enumerate(feats):
        x[i, :, :f.shape[1]] = f
    return x, lengths


class CTCModel(nn.Module):
    """(B, N_MELS, T) frames -> (B, T', len(VOCAB)) log-probabilities, T' = ceil(T / stride)."""

    def __init__(self, hidden: int = 128, layers: int = 2, stride: int = 4):
        super().__init__()
        self.stride = stride
        self.conv = nn.Sequential(
            nn.Conv1d(audio.N_MELS, hidden, 5, stride=stride, padding=2), nn.GELU(),
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.GELU())
        self.rnn = nn.GRU(hidden, hidden, layers, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, len(VOCAB))

    def out_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        return (lengths - 1) // self.stride + 1

    def forward(self, x, lengths):
        h = self.conv(x).transpose(1, 2)
        n = self.out_lengths(lengths)
        packed = pack_padded_sequence(h, n, batch_first=True, enforce_sorted=False)
        h, _ = pad_packed_sequence(self.rnn(packed)[0], batch_first=True, total_length=h.shape[1])
        return self.out(h).log_softmax(-1), n


def extend(target) -> list[int]:
    """The CTC states: a blank before, between and after the labels, 2 L + 1 in all."""
    out = [BLANK]
    for t in target:
        out += [t, BLANK]
    return out


def ctc_loss(logp, target) -> float:
    """-log p(target | logp) by the forward recursion in log space; logp (T, V), tensor or array."""
    lp = np.asarray(logp.detach() if torch.is_tensor(logp) else logp, dtype=np.float64)
    ext = extend(target)
    alpha = np.full(len(ext), -np.inf)
    alpha[0] = lp[0, ext[0]]
    if len(ext) > 1:
        alpha[1] = lp[0, ext[1]]
    for t in range(1, len(lp)):
        prev = alpha.copy()
        for s in range(len(ext)):
            terms = [prev[s]]
            if s >= 1:
                terms.append(prev[s - 1])
            if s >= 2 and ext[s] != BLANK and ext[s] != ext[s - 2]:
                terms.append(prev[s - 2])
            alpha[s] = np.logaddexp.reduce(terms) + lp[t, ext[s]]
    return float(-np.logaddexp(alpha[-1], alpha[-2] if len(ext) > 1 else -np.inf))


def collapse(path) -> list[int]:
    """Merge runs of the same symbol, then drop the blanks."""
    out, last = [], None
    for p in path:
        if p != last and p != BLANK:
            out.append(int(p))
        last = p
    return out


def ctc_greedy(logp) -> str:
    """Best-path decoding: the likeliest symbol at each frame, collapsed."""
    return decode(collapse(np.asarray(logp.argmax(-1))))


def char_bigram(texts, smoothing: float = 0.5) -> np.ndarray:
    """(V, V) log p(next | previous) over VOCAB, row BLANK standing for the start; add-k smoothed."""
    counts = np.full((len(VOCAB), len(VOCAB)), smoothing)
    counts[:, BLANK] = 0
    for text in texts:
        prev = BLANK
        for c in encode(text):
            counts[prev, c] += 1
            prev = c
    with np.errstate(divide="ignore"):  # the blank column is never a next symbol: log 0
        return np.log(counts / counts.sum(axis=1, keepdims=True))


def prefix_beam(logp, beam: int = 8, lm=None, alpha: float = 0.5, beta: float = 0.0) -> str:
    """CTC prefix beam search. Each prefix keeps two log-probabilities, of paths ending in a blank
    and of paths ending in its last label; lm is a char_bigram table weighted by alpha, beta a
    bonus per label."""
    lp = np.asarray(logp.detach() if torch.is_tensor(logp) else logp, dtype=np.float64)
    beams = {(): (0.0, -np.inf)}  # prefix -> (log p ending in blank, log p ending in a label)

    def bonus(prefix, c):
        prev = prefix[-1] if prefix else BLANK
        return (alpha * lm[prev, c] if lm is not None else 0.0) + beta

    def add(nxt, prefix, b, nb):
        ob, onb = nxt.get(prefix, (-np.inf, -np.inf))
        nxt[prefix] = (np.logaddexp(ob, b), np.logaddexp(onb, nb))

    for t in range(len(lp)):
        nxt = {}
        for prefix, (pb, pnb) in beams.items():
            total = np.logaddexp(pb, pnb)
            add(nxt, prefix, total + lp[t, BLANK], -np.inf)
            for c in range(1, len(VOCAB)):
                p = lp[t, c]
                if prefix and prefix[-1] == c:
                    add(nxt, prefix, -np.inf, pnb + p)  # the same label continued
                    # a new one after a blank
                    add(nxt, prefix + (c,), -np.inf, pb + p + bonus(prefix, c))
                else:
                    add(nxt, prefix + (c,), -np.inf, total + p + bonus(prefix, c))
        beams = dict(sorted(nxt.items(), key=lambda kv: -np.logaddexp(*kv[1]))[:beam])
    best = max(beams.items(), key=lambda kv: np.logaddexp(*kv[1]))[0]
    return decode(best)


def forced_align(logp, target) -> list[tuple[int, int, int]]:
    """The Viterbi path through the CTC lattice of target: (label, first frame, last frame) for
    each label of target, in order. Frames are the model's output frames."""
    lp = np.asarray(logp.detach() if torch.is_tensor(logp) else logp, dtype=np.float64)
    ext = extend(target)
    T, S = len(lp), len(ext)
    score = np.full((T, S), -np.inf)
    back = np.zeros((T, S), dtype=int)
    score[0, 0] = lp[0, ext[0]]
    score[0, 1] = lp[0, ext[1]]
    for t in range(1, T):
        for s in range(S):
            options = [(score[t - 1, s], s)]
            if s >= 1:
                options.append((score[t - 1, s - 1], s - 1))
            if s >= 2 and ext[s] != BLANK and ext[s] != ext[s - 2]:
                options.append((score[t - 1, s - 2], s - 2))
            best, back[t, s] = max(options)
            score[t, s] = best + lp[t, ext[s]]
    s = S - 1 if score[-1, S - 1] >= score[-1, S - 2] else S - 2
    states = [s]
    for t in range(T - 1, 0, -1):
        s = back[t, s]
        states.append(s)
    states = states[::-1]
    spans = {}
    for t, s in enumerate(states):
        if ext[s] != BLANK:
            first, _ = spans.get(s, (t, t))
            spans[s] = (first, t)
    return [(ext[s], *spans[s]) for s in sorted(spans)]


def edit_distance(a, b) -> int:
    """Levenshtein distance between two sequences: substitutions, insertions and deletions."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def wer(refs, hyps) -> float:
    """Word error rate: word edits over reference words, after normalize."""
    pairs = zip(refs, hyps, strict=True)
    edits = sum(edit_distance(normalize(r).split(), normalize(h).split()) for r, h in pairs)
    return edits / sum(len(normalize(r).split()) for r in refs)


def cer(refs, hyps) -> float:
    """Character error rate: character edits (spaces included) over reference characters, after normalize."""
    edits = sum(edit_distance(normalize(r), normalize(h)) for r, h in zip(refs, hyps, strict=True))
    return edits / sum(len(normalize(r)) for r in refs)


def logits(model, waves) -> list[torch.Tensor]:
    """Each wave's (T', V) log-probabilities, one at a time."""
    out = []
    with torch.no_grad():
        for w in waves:
            f = features(w)
            lp, n = model(f[None], torch.tensor([f.shape[1]]))
            out.append(lp[0, :int(n[0])])
    return out


VALIDATION_SEED = 7


def train_ctc(config: dict) -> dict:
    """Train a CTCModel. config: n (training utterances, 2000), steps (3000), batch (16), lr (1e-3), hidden (128),
    stride (4), seed (0), zero_infinity (False). Returns the state, a log of [step, mean loss over the last 100
    steps, greedy CER on 40 new utterances] every 100 steps (the CER every 500), and the seconds taken."""
    seed, steps, size = config.get("seed", 0), config.get("steps", 3000), config.get("batch", 16)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train = speech.corpus(config.get("n", 2000), seed=config.get("data_seed", 0))
    feats = [features(u.wave) for u in train]
    targets = [torch.tensor(encode(u.text)) for u in train]
    check = speech.corpus(40, seed=VALIDATION_SEED, split="test")
    model = CTCModel(hidden=config.get("hidden", 128), stride=config.get("stride", 4))
    opt = torch.optim.Adam(model.parameters(), config.get("lr", 1e-3))
    log, recent, start = [], [], time.time()
    for step in range(1, steps + 1):
        idx = rng.choice(len(train), size, replace=False)
        x, lengths = pad([feats[i] for i in idx])
        lp, n = model(x, lengths)
        y = torch.cat([targets[i] for i in idx])
        loss = F.ctc_loss(lp.transpose(0, 1), y, n, torch.tensor([len(targets[i]) for i in idx]),
                          blank=BLANK, zero_infinity=config.get("zero_infinity", False))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        recent.append(float(loss))
        if step % 100 == 0:
            row = [step, float(np.mean(recent)), math.nan]
            if step % 500 == 0:
                model.eval()
                hyps = [ctc_greedy(lp) for lp in logits(model, [u.wave for u in check])]
                row[2] = cer([u.text for u in check], hyps)
                model.train()
            log.append(row)
            recent = []
    return {"state": model.state_dict(), "log": log, "seconds": time.time() - start}


CONFIGS = {
    "ctc": {"steps": 3000},
}
_CTC_PARTS = (normalize, encode, features, pad, CTCModel, collapse, ctc_greedy, cer, edit_distance, logits, train_ctc)


def _stem(name: str) -> str:
    source = "".join(inspect.getsource(f) for f in _CTC_PARTS) + repr((BLANK, VOCAB, VALIDATION_SEED))
    from pathlib import Path
    here = Path(__file__).resolve().parent
    return f"asr-{name}-" + fingerprint(source, here / "audio.py", here / "speech.py", CONFIGS[name])


def asr(name: str):
    """(CTCModel in eval mode, {log, seconds}) for a name of CONFIGS, trained once."""
    stem = _stem(name)
    cache = cached_run(stem, [sys.executable, "-m", "lab.asr", name], (".pt",))
    run = torch.load(cache / f"{stem}.pt", weights_only=True)
    config = CONFIGS[name]
    model = CTCModel(hidden=config.get("hidden", 128), stride=config.get("stride", 4))
    model.load_state_dict(run["state"])
    return model.eval(), {"log": run["log"], "seconds": run["seconds"]}


# Chapter 13: an attention encoder-decoder. Decoder tokens: 0 pads, 1-18 are VOCAB's letters and
# space, then BOS, EOS, and one timestamp token per 0.2 s.
BOS, EOS = len(VOCAB), len(VOCAB) + 1
TIME_STEP, N_TIMES = 0.2, 41  # timestamp tokens for 0.0, 0.2, ..., 8.0 s
TIME0 = EOS + 1
N_TOKENS = TIME0 + N_TIMES


def time_token(seconds: float) -> int:
    return TIME0 + min(N_TIMES - 1, int(round(seconds / TIME_STEP)))


def seq_target(utterance, timestamps: bool = False) -> list[int]:
    """BOS, the letters (each word preceded by its start's timestamp token if asked), EOS."""
    if not timestamps:
        return [BOS] + encode(utterance.text) + [EOS]
    out = [BOS]
    for i, (word, start, _) in enumerate(utterance.words):
        out += [time_token(start)] + ([INDEX[" "]] if i else []) + [INDEX[c] for c in word]
    return out + [EOS]


def positions(n: int, d: int) -> torch.Tensor:
    """Sinusoidal position encodings, (n, d)."""
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    freq = torch.exp(-math.log(10000.0) * torch.arange(0, d, 2, dtype=torch.float32) / d)
    pe = torch.zeros(n, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
    return pe


class Subsample(nn.Module):
    """Two convolutions of stride 2: 100 frames a second become 25."""

    def __init__(self, d: int):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(audio.N_MELS, d, 3, 2, 1), nn.GELU(), nn.Conv1d(d, d, 3, 2, 1), nn.GELU())

    def forward(self, x, lengths):
        return self.conv(x).transpose(1, 2), (lengths - 1) // 2 // 2 + 1


class DecoderLayer(nn.Module):
    """Pre-norm self-attention, cross-attention and feed-forward; keeps the last cross-attention weights."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.cross = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(3))
        self.weights = None

    def forward(self, y, memory, causal, memory_pad):
        h = self.norms[0](y)
        y = y + self.self_attn(h, h, h, attn_mask=causal, need_weights=False)[0]
        h = self.norms[1](y)
        out, self.weights = self.cross(h, memory, memory, key_padding_mask=memory_pad)
        y = y + out
        return y + self.ff(self.norms[2](y))


class Seq2SeqASR(nn.Module):
    """Log-mel frames -> subsampling -> transformer encoder -> letter decoder with cross-attention;
    an optional CTC head on the encoder."""

    def __init__(self, d: int = 96, heads: int = 4, enc_layers: int = 3, dec_layers: int = 2,
                 ctc_head: bool = False):
        super().__init__()
        self.d = d
        self.sub = Subsample(d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, enc_layers, enable_nested_tensor=False)
        self.embed = nn.Embedding(N_TOKENS, d)
        self.decoder = nn.ModuleList(DecoderLayer(d, heads) for _ in range(dec_layers))
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, N_TOKENS)
        self.ctc = nn.Linear(d, len(VOCAB)) if ctc_head else None

    def encode(self, x, lengths):
        h, n = self.sub(x, lengths)
        pad_mask = torch.arange(h.shape[1])[None] >= n[:, None]
        h = self.encoder(h + positions(h.shape[1], self.d), src_key_padding_mask=pad_mask)
        return h, n, pad_mask

    def decode(self, tokens, memory, pad_mask):
        y = self.embed(tokens) + positions(tokens.shape[1], self.d)
        causal = torch.triu(torch.ones(tokens.shape[1], tokens.shape[1], dtype=torch.bool), 1)
        for layer in self.decoder:
            y = layer(y, memory, causal, pad_mask)
        return self.out(self.norm(y))

    def forward(self, x, lengths, tokens):
        memory, n, pad_mask = self.encode(x, lengths)
        return self.decode(tokens, memory, pad_mask), memory, n


def greedy_decode(model, feats, max_len: int = 120, suppress_times: bool = True):
    """Autoregressive best-token decoding of one utterance: (token list without BOS and EOS, the last
    decoder layer's cross-attention weights, (tokens, encoder frames))."""
    with torch.no_grad():
        memory, _, pad_mask = model.encode(feats[None], torch.tensor([feats.shape[1]]))
        tokens = [BOS]
        for _ in range(max_len):
            logits = model.decode(torch.tensor([tokens]), memory, pad_mask)[0, -1]
            if suppress_times:
                logits[TIME0:] = -math.inf
            nxt = int(logits.argmax())
            if nxt == EOS:
                break
            tokens.append(nxt)
        model.decode(torch.tensor([tokens]), memory, pad_mask)
        return tokens[1:], model.decoder[-1].weights[0]


def tokens_text(tokens) -> str:
    return "".join(VOCAB[t] for t in tokens if 0 < t < BOS)


def spec_augment(x, lengths, rng, freq_masks: int = 2, freq_width: int = 8, time_masks: int = 2,
                 time_width: int = 10):
    """SpecAugment's masks on a batch of normalised log-mel frames: bands and stretches set to 0, the mean."""
    x = x.clone()
    for i, n in enumerate(lengths.tolist()):
        for _ in range(freq_masks):
            w = int(rng.integers(0, freq_width + 1))
            f = int(rng.integers(0, audio.N_MELS - w + 1))
            x[i, f:f + w, :n] = 0.0
        for _ in range(time_masks):
            w = int(rng.integers(0, time_width + 1))
            t = int(rng.integers(0, max(1, n - w)))
            x[i, :, t:t + w] = 0.0
    return x


def add_noise(wave, snr_db: float, rng) -> np.ndarray:
    """White noise at snr_db against the wave's own power."""
    wave = np.asarray(wave, dtype=np.float64)
    noise = rng.standard_normal(len(wave))
    scale = np.sqrt(np.mean(wave ** 2) / np.mean(noise ** 2) / 10 ** (snr_db / 10))
    return wave + scale * noise


def train_seq2seq(config: dict) -> dict:
    """Train a Seq2SeqASR with teacher forcing. config: n (2000), steps (2500), batch (16), lr (5e-4,
    linear warm-up over 200 steps), specaug (False), noise (False: else SNR uniform in 0-30 dB on half
    the batch), timestamps (False), ctc_weight (0: else the CTC head's loss is added with that weight),
    seed (0). Returns the state, a log of [step, mean loss over the last 100 steps] and the seconds."""
    seed, steps, size = config.get("seed", 0), config.get("steps", 2500), config.get("batch", 16)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train = speech.corpus(config.get("n", 2000), seed=0)
    feats = [features(u.wave) for u in train]
    targets = [seq_target(u, config.get("timestamps", False)) for u in train]
    ctc_w = config.get("ctc_weight", 0.0)
    model = Seq2SeqASR(ctc_head=ctc_w > 0)
    lr = config.get("lr", 5e-4)
    opt = torch.optim.Adam(model.parameters(), lr, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200))
    log, recent, start = [], [], time.time()
    for step in range(1, steps + 1):
        idx = rng.choice(len(train), size, replace=False)
        if config.get("noise"):
            batch = [features(add_noise(train[i].wave, rng.uniform(0, 30), rng)) if j % 2 else feats[i]
                     for j, i in enumerate(idx)]
        else:
            batch = [feats[i] for i in idx]
        x, lengths = pad(batch)
        if config.get("specaug"):
            x = spec_augment(x, lengths, rng)
        width = max(len(targets[i]) for i in idx)
        tok = torch.zeros(size, width, dtype=torch.long)
        for j, i in enumerate(idx):
            tok[j, :len(targets[i])] = torch.tensor(targets[i])
        logits, memory, n = model(x, lengths, tok[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, N_TOKENS), tok[:, 1:].reshape(-1), ignore_index=0)
        if ctc_w > 0:
            lp = model.ctc(memory).log_softmax(-1)
            ys = [torch.tensor(encode(train[i].text)) for i in idx]
            ctc = F.ctc_loss(lp.transpose(0, 1), torch.cat(ys), n, torch.tensor([len(y) for y in ys]),
                             blank=BLANK, zero_infinity=True)
            loss = (1 - ctc_w) * loss + ctc_w * ctc
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        recent.append(float(loss.detach()))
        if step % 100 == 0:
            log.append([step, float(np.mean(recent))])
            recent = []
    return {"state": model.state_dict(), "log": log, "seconds": time.time() - start}


SEQ_CONFIGS = {
    "s2s": {},
    "s2s_specaug": {"specaug": True},
    "s2s_noise": {"specaug": True, "noise": True},
    "s2s_times": {"timestamps": True},
    "s2s_ctc": {"ctc_weight": 0.3},
}


def _seq_stem(name: str) -> str:
    from pathlib import Path
    here = Path(__file__).resolve()
    text = here.read_text(encoding="utf8")
    part = text[text.index("# Chapter 13:"):text.index("SEQ_CONFIGS = {")]
    shared = "".join(inspect.getsource(f) for f in (normalize, encode, features, pad))
    return f"asr-{name}-" + fingerprint(part + shared, here.parent / "audio.py", here.parent / "speech.py",
                                        SEQ_CONFIGS[name])


def seq2seq(name: str):
    """(Seq2SeqASR in eval mode, {log, seconds}) for a name of SEQ_CONFIGS, trained once."""
    stem = _seq_stem(name)
    cache = cached_run(stem, [sys.executable, "-m", "lab.asr", name], (".pt",))
    run = torch.load(cache / f"{stem}.pt", weights_only=True)
    model = Seq2SeqASR(ctc_head=SEQ_CONFIGS[name].get("ctc_weight", 0) > 0)
    model.load_state_dict(run["state"])
    return model.eval(), {"log": run["log"], "seconds": run["seconds"]}


if __name__ == "__main__":
    torch.set_num_threads(1)
    name = sys.argv[1]
    if name in SEQ_CONFIGS:
        result, stem = train_seq2seq(SEQ_CONFIGS[name]), _seq_stem(name)
    else:
        result, stem = train_ctc(CONFIGS[name]), _stem(name)
    atomic_save(result, cache_dir() / f"{stem}.pt")
    print(json.dumps({"name": name, "seconds": result["seconds"], "last": result["log"][-1]}))
