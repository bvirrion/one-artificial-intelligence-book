"""Text to speech for Book 13, chapters 14, 15 and 19: from written text in the lab.speech language to
log-mel frames (lab.audio's, 40 bands, 100 a second), which lab.vocoder turns into sound.

Chapter 14: g2p, the token set, durations from lab.speech's alignment, an attention-based model
(AttentionTTS, Tacotron 2's shape at a small size) and a duration-based one (DurationTTS, FastSpeech's,
with FastSpeech 2's pitch and energy as an option), train_tts (cached in a child process) and tts(name).
One speaker, S1. Frozen at chapter 15's end.
"""
from __future__ import annotations

import json
import math
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from lab import audio, speech
from lab.runcache import atomic_save, cache_dir, cached_run, fingerprint

# Chapter 14:
TOKENS = ("_",) + speech.PHONEMES + ("|", "<s>", ".", "?")  # 0 pads; "<s>" holds the leading silence
INDEX = {t: i for i, t in enumerate(TOKENS)}
SPEAKER = speech.SPEAKERS[0]  # S1
R = 3  # frames the attention decoder writes per step (Tacotron's reduction factor)


def g2p(text: str) -> list[str]:
    """Written text -> phonemes with "|" between words: lab.speech's two spelling rules, inverted."""
    return speech.read(text)


def tokens(text: str) -> list[int]:
    end = "?" if text.rstrip().endswith("?") else "."
    return [INDEX["<s>"]] + [INDEX[p] for p in g2p(text)] + [INDEX[end]]


def durations(u, n_frames: int) -> list[int]:
    """Frames per token of tokens(u.text): the leading silence on "<s>", 0 on each "|", the trailing
    silence on the final mark; rounded on the cumulative times so they sum to n_frames."""
    ends = [a[2] for a in u.alignment]
    edges = [0.0, u.alignment[0][1]]
    k = 0
    for p in g2p(u.text):
        if p != "|":
            edges.append(ends[k])
            k += 1
        else:
            edges.append(edges[-1])
    frames = np.round(np.array(edges) * 100).astype(int)
    frames[-1] = min(frames[-1], n_frames)
    d = list(np.diff(frames)) + [n_frames - frames[-1]]
    return [int(x) for x in d]


def corpus(n: int, seed: int, n_words=(2, 5)):
    return speech.corpus(n, seed=seed, speakers=(SPEAKER,), n_words=n_words)


@lru_cache(maxsize=1)
def mel_stats() -> tuple[np.ndarray, np.ndarray]:
    """Per-band mean and standard deviation of lab.audio's log-mel over 50 S1 utterances."""
    m = np.concatenate([audio.log_mel(u.wave) for u in corpus(50, seed=99)], axis=1)
    return m.mean(axis=1), m.std(axis=1)


def normalise(logmel) -> torch.Tensor:
    mean, std = mel_stats()
    return torch.tensor(((logmel.T - mean) / std), dtype=torch.float32)  # (T, 40)


def denormalise(x) -> np.ndarray:
    mean, std = mel_stats()
    return (np.asarray(x, dtype=np.float64) * std + mean).T  # (40, T) log-mel


def pitch_track(wave, sr=audio.SR) -> np.ndarray:
    """f0 in Hz every 10 ms (0 where unvoiced): the autocorrelation peak at lags of 2.5 to 12.5 ms
    over 40 ms, each lag divided by its overlap, voiced where the peak is above 0.5."""
    x = np.asarray(wave, dtype=np.float64)
    pad = np.pad(x, (320, 320))
    lags, out = np.arange(40, 200), []
    for start in range(0, len(x) // 160 * 160 + 1, 160):
        f = pad[start:start + 640] - pad[start:start + 640].mean()
        a = np.correlate(f, f, "full")[639:]
        if a[0] <= 1e-6:
            out.append(0.0)
            continue
        r = a[lags] / (640 - lags) / (a[0] / 640)
        out.append(sr / lags[r.argmax()] if r.max() > 0.5 else 0.0)
    return np.array(out)


def example(u) -> dict:
    """One training example: tokens, normalised frames (T, 40), durations, and per-token log-f0 and
    energy (0 where unvoiced or empty)."""
    logmel = audio.log_mel(u.wave)
    toks, frames = tokens(u.text), normalise(logmel)
    dur = durations(u, frames.shape[0])
    f0 = pitch_track(u.wave)[:frames.shape[0]]
    energy = frames.mean(axis=1).numpy()
    pitch, level, k = [], [], 0
    for d in dur:
        seg_f0, seg_e = f0[k:k + d], energy[k:k + d]
        voiced = seg_f0[seg_f0 > 0]
        pitch.append(float(np.log(voiced).mean()) if len(voiced) else 0.0)
        level.append(float(seg_e.mean()) if d else 0.0)
        k += d
    return {"tokens": torch.tensor(toks), "mel": frames, "dur": torch.tensor(dur),
            "pitch": torch.tensor(pitch, dtype=torch.float32), "energy": torch.tensor(level, dtype=torch.float32)}


def collate(examples):
    """Pad a list of examples: tokens (B, N), mel (B, T, 40), dur, pitch, energy (B, N), lengths."""
    n = max(len(e["tokens"]) for e in examples)
    t = max(e["mel"].shape[0] for e in examples)
    t = (t + R - 1) // R * R
    out = {"tokens": torch.zeros(len(examples), n, dtype=torch.long), "mel": torch.zeros(len(examples), t, 40),
           "dur": torch.zeros(len(examples), n, dtype=torch.long), "pitch": torch.zeros(len(examples), n),
           "energy": torch.zeros(len(examples), n), "n_tok": torch.tensor([len(e["tokens"]) for e in examples]),
           "n_mel": torch.tensor([e["mel"].shape[0] for e in examples])}
    for i, e in enumerate(examples):
        k, m = len(e["tokens"]), e["mel"].shape[0]
        out["tokens"][i, :k], out["mel"][i, :m] = e["tokens"], e["mel"]
        out["dur"][i, :k], out["pitch"][i, :k], out["energy"][i, :k] = e["dur"], e["pitch"], e["energy"]
    return out


class TextEncoder(nn.Module):
    """Token embeddings, two convolutions of width 5 and a bidirectional GRU (Tacotron 2's shape)."""

    def __init__(self, d: int = 64):
        super().__init__()
        self.embed = nn.Embedding(len(TOKENS), d, padding_idx=0)
        self.convs = nn.Sequential(nn.Conv1d(d, d, 5, padding=2), nn.ReLU(), nn.Conv1d(d, d, 5, padding=2), nn.ReLU())
        self.gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)

    def forward(self, toks):
        h = self.convs(self.embed(toks).transpose(1, 2)).transpose(1, 2)
        return self.gru(h)[0]


class Attention(nn.Module):
    """Additive attention over the encoder outputs; with location=True, Tacotron 2's location-sensitive
    form, whose energies also see a convolution of the cumulative attention weights."""

    def __init__(self, query: int, d: int = 64, location: bool = True):
        super().__init__()
        self.q, self.k, self.v = nn.Linear(query, d), nn.Linear(d, d), nn.Linear(d, 1)
        self.location = location
        if location:
            self.conv, self.loc = nn.Conv1d(1, 8, 15, padding=7, bias=False), nn.Linear(8, d, bias=False)

    def forward(self, query, keys, cumulative, mask):
        e = self.q(query)[:, None] + self.k(keys)
        if self.location:
            e = e + self.loc(self.conv(cumulative[:, None]).transpose(1, 2))
        e = self.v(torch.tanh(e))[..., 0].masked_fill(~mask, -math.inf)
        w = e.softmax(-1)
        return (w[:, :, None] * keys).sum(1), w


class AttentionTTS(nn.Module):
    """Tacotron 2's shape, small: encoder, a pre-net with dropout, an attention GRU, a decoder GRU, R
    frames and a stop logit per step. The previous frame is the true one in training (teacher forcing)."""

    def __init__(self, d: int = 64, hidden: int = 128, location: bool = True, prenet_dropout: float = 0.5):
        super().__init__()
        self.encoder = TextEncoder(d)
        self.prenet = nn.Sequential(nn.Linear(40, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.p = prenet_dropout
        self.attn_rnn = nn.GRUCell(d + d, hidden)
        self.attention = Attention(hidden, d, location)
        self.dec_rnn = nn.GRUCell(hidden + d, hidden)
        self.frames = nn.Linear(hidden + d, R * 40)
        self.stop = nn.Linear(hidden + d, 1)
        self.hidden = hidden

    def _pre(self, frame):
        h = frame
        for layer in self.prenet:
            h = layer(h)
            if isinstance(layer, nn.ReLU) and self.p > 0:
                h = F.dropout(h, self.p, training=True)  # on at synthesis too, as in Tacotron 2
        return h

    def step(self, frame, state, keys, mask):
        a_h, d_h, context, cum = state
        a_h = self.attn_rnn(torch.cat([self._pre(frame), context], -1), a_h)
        context, w = self.attention(a_h, keys, cum, mask)
        d_h = self.dec_rnn(torch.cat([a_h, context], -1), d_h)
        out = torch.cat([d_h, context], -1)
        return self.frames(out).view(-1, R, 40), self.stop(out)[:, 0], (a_h, d_h, context, cum + w), w

    def start(self, keys):
        b = keys.shape[0]
        z = keys.new_zeros
        return z(b, self.hidden), z(b, self.hidden), z(b, keys.shape[2]), z(b, keys.shape[1])

    def forward(self, toks, n_tok, mel):
        """Teacher-forced: (frames (B, T, 40), stop logits (B, T / R), weights (B, T / R, N))."""
        keys = self.encoder(toks)
        mask = torch.arange(toks.shape[1])[None] < n_tok[:, None]
        state, frame = self.start(keys), mel.new_zeros(mel.shape[0], 40)
        outs, stops, ws = [], [], []
        for t in range(mel.shape[1] // R):
            out, stop, state, w = self.step(frame, state, keys, mask)
            outs.append(out)
            stops.append(stop)
            ws.append(w)
            frame = mel[:, t * R + R - 1]
        return torch.cat(outs, 1), torch.stack(stops, 1), torch.stack(ws, 1)

    @torch.no_grad()
    def synthesize(self, toks, max_steps: int = 200):
        """Free-running, one utterance: (frames (T, 40), weights (steps, N), stopped)."""
        toks = torch.as_tensor(toks)[None]
        keys = self.encoder(toks)
        mask = torch.ones(1, toks.shape[1], dtype=torch.bool)
        state, frame = self.start(keys), keys.new_zeros(1, 40)
        outs, ws = [], []
        for _ in range(max_steps):
            out, stop, state, w = self.step(frame, state, keys, mask)
            outs.append(out[0])
            ws.append(w[0])
            frame = out[:, -1]
            if torch.sigmoid(stop[0]) > 0.5:
                return torch.cat(outs), torch.stack(ws), True
        return torch.cat(outs), torch.stack(ws), False


def length_regulate(h, dur):
    """Repeat each token's vector dur times: (B, N, d), (B, N) -> (B, T, d), T the longest total."""
    rows = [torch.repeat_interleave(h[i], dur[i].clamp(min=0), dim=0) for i in range(h.shape[0])]
    t = max(1, max(r.shape[0] for r in rows))
    return torch.stack([F.pad(r, (0, 0, 0, t - r.shape[0])) for r in rows])


def positions(n: int, d: int) -> torch.Tensor:
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    freq = torch.exp(-math.log(10000.0) * torch.arange(0, d, 2, dtype=torch.float32) / d)
    pe = torch.zeros(n, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
    return pe


class Predictor(nn.Module):
    """FastSpeech's variance predictor: two convolutions of width 3, one number per token."""

    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(d, d, 3, padding=1), nn.ReLU(), nn.Conv1d(d, d, 3, padding=1), nn.ReLU())
        self.out = nn.Linear(d, 1)

    def forward(self, h):
        return self.out(self.net(h.transpose(1, 2)).transpose(1, 2))[..., 0]


class DurationTTS(nn.Module):
    """FastSpeech's shape, small: transformer blocks over tokens, a duration predictor, the length
    regulator, transformer blocks over frames, all frames at once. variance=True adds FastSpeech 2's
    pitch and energy predictors, whose values (true ones in training) are embedded and added."""

    def __init__(self, d: int = 96, heads: int = 2, layers: int = 2, variance: bool = False):
        super().__init__()
        self.d, self.variance = d, variance
        self.embed = nn.Embedding(len(TOKENS), d, padding_idx=0)
        block = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.text = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.frames_net = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.duration = Predictor(d)
        if variance:
            self.pitch, self.energy = Predictor(d), Predictor(d)
            self.pitch_embed, self.energy_embed = nn.Linear(1, d), nn.Linear(1, d)
        self.out = nn.Linear(d, 40)

    def encode(self, toks, n_tok):
        mask = torch.arange(toks.shape[1])[None] >= n_tok[:, None]
        h = self.text(self.embed(toks) + positions(toks.shape[1], self.d), src_key_padding_mask=mask)
        return h, mask

    def decode(self, h, dur):
        """Frames from token vectors and durations; the padding frames of a batch are masked, so
        that a frame never attends to them in training, where they exist, and not at synthesis."""
        x = length_regulate(h, dur)
        pad = torch.arange(x.shape[1])[None] >= dur.clamp(min=0).sum(1)[:, None]
        return self.out(self.frames_net(x + positions(x.shape[1], self.d), src_key_padding_mask=pad))

    def forward(self, toks, n_tok, dur, pitch=None, energy=None):
        """Training: (frames (B, T, 40), log-duration predictions, pitch and energy predictions or None)."""
        h, _ = self.encode(toks, n_tok)
        log_dur = self.duration(h)
        p = e = None
        if self.variance:
            p, e = self.pitch(h), self.energy(h)
            h = h + self.pitch_embed(pitch[..., None]) + self.energy_embed(energy[..., None])
        return self.decode(h, dur), log_dur, p, e

    @torch.no_grad()
    def synthesize(self, toks, speed: float = 1.0, pitch_shift: float = 0.0):
        """One utterance: (frames (T, 40), predicted durations). speed divides every duration;
        pitch_shift (in log-f0, so 0.1 is about 10 %) is added to the predicted pitch of voiced tokens."""
        toks = torch.as_tensor(toks)[None]
        h, _ = self.encode(toks, torch.tensor([toks.shape[1]]))
        dur = torch.clamp(torch.round(torch.expm1(self.duration(h)) / speed), min=0).long()
        dur[0, 0] = max(int(dur[0, 0]), 1)
        if self.variance:
            p = self.pitch(h)
            p = torch.where(p > 1.0, p + pitch_shift, p)
            h = h + self.pitch_embed(p[..., None]) + self.energy_embed(self.energy(h)[..., None])
        return self.decode(h, dur)[0], dur[0]


CONFIGS = {
    "unguided": {"kind": "attention", "steps": 1200},
    "attention": {"kind": "attention", "steps": 1200, "guided": 1.0},
    "content_only": {"kind": "attention", "steps": 1200, "guided": 1.0, "location": False},
    "duration": {"kind": "duration"},
    "variance": {"kind": "duration", "variance": True},
}


def guide(n_steps: int, n_tok, n_frames_steps, g: float = 0.2) -> torch.Tensor:
    """Tachibana et al.'s guided-attention penalty, (B, steps, tokens): 1 - exp(-(n/N - t/T)^2 / 2g^2),
    near 0 on the diagonal of each utterance's own lengths and near 1 far from it."""
    t = torch.arange(n_steps, dtype=torch.float32)[None, :, None] / n_frames_steps[:, None, None]
    n = torch.arange(int(n_tok.max()), dtype=torch.float32)[None, None, :] / n_tok[:, None, None]
    return 1 - torch.exp(-((n - t) ** 2) / (2 * g * g))


def build(config: dict) -> nn.Module:
    if config["kind"] == "attention":
        return AttentionTTS(location=config.get("location", True), prenet_dropout=config.get("prenet_dropout", 0.5))
    return DurationTTS(variance=config.get("variance", False))


def train_tts(config: dict) -> dict:
    """Train one model of CONFIGS on 1,500 S1 utterances. config: steps (1,500), batch (16), lr
    (1e-3), guided (weight of the guided-attention penalty, 0). Returns the state, a log of
    [step, mean loss over the last 100 steps] and the seconds
    taken; attention runs also keep the weights of one validation utterance at steps 50 and every 250."""
    attention = config["kind"] == "attention"
    steps, size = config.get("steps", 1500), config.get("batch", 16)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    data = [example(u) for u in corpus(1500, seed=0)]
    probe = collate([example(corpus(1, seed=7)[0])])
    model = build(config)
    opt = torch.optim.Adam(model.parameters(), config.get("lr", 1e-3))
    log, recent, snapshots, start = [], [], {}, time.time()
    for step in range(1, steps + 1):
        b = collate([data[i] for i in rng.integers(0, len(data), size)])
        frame_mask = (torch.arange(b["mel"].shape[1])[None] < b["n_mel"][:, None]).float()[..., None]
        if attention:
            out, stop, weights = model(b["tokens"], b["n_tok"], b["mel"])
            loss = ((out - b["mel"]).abs() * frame_mask).sum() / (frame_mask.sum() * 40)
            target = (torch.arange(stop.shape[1])[None] * R + R >= b["n_mel"][:, None]).float()
            loss = loss + F.binary_cross_entropy_with_logits(stop, target)
            if config.get("guided"):
                n_steps = (b["n_mel"] + R - 1) // R
                valid = (torch.arange(stop.shape[1])[None] < n_steps[:, None]).float()[..., None]
                penalty = (weights * guide(stop.shape[1], b["n_tok"], n_steps) * valid).sum()
                loss = loss + config["guided"] * penalty / valid.sum()
        else:
            tok_mask = (torch.arange(b["tokens"].shape[1])[None] < b["n_tok"][:, None]).float()
            out, log_dur, p, e = model(b["tokens"], b["n_tok"], b["dur"], b["pitch"], b["energy"])
            t = min(out.shape[1], b["mel"].shape[1])
            loss = ((out[:, :t] - b["mel"][:, :t]) ** 2 * frame_mask[:, :t]).sum() / (frame_mask.sum() * 40)
            loss = loss + ((log_dur - torch.log1p(b["dur"].float())) ** 2 * tok_mask).sum() / tok_mask.sum()
            if p is not None:
                loss = loss + (((p - b["pitch"]) ** 2 + (e - b["energy"]) ** 2) * tok_mask).sum() / tok_mask.sum()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        recent.append(float(loss.detach()))
        if step % 100 == 0:
            log.append([step, float(np.mean(recent))])
            recent = []
        if attention and (step % 250 == 0 or step == 50):
            with torch.no_grad():
                snapshots[step] = model(probe["tokens"], probe["n_tok"], probe["mel"])[2][0].numpy().tolist()
    return {"state": model.state_dict(), "log": log, "seconds": time.time() - start, "snapshots": snapshots}


def _stem(name: str) -> str:
    here = Path(__file__).resolve()
    text = here.read_text(encoding="utf8")
    part = text[text.index("# Chapter 14:"):text.index("def _stem(")]
    return f"tts-{name}-" + fingerprint(part, here.parent / "audio.py", here.parent / "speech.py", CONFIGS[name])


def tts(name: str):
    """(model in eval mode, {log, seconds, snapshots}) for a name of CONFIGS, trained once."""
    stem = _stem(name)
    cache = cached_run(stem, [sys.executable, "-m", "lab.tts", name], (".pt",))
    run = torch.load(cache / f"{stem}.pt", weights_only=True)
    model = build(CONFIGS[name])
    model.load_state_dict(run["state"])
    return model.eval(), {k: run[k] for k in ("log", "seconds", "snapshots")}




# Chapter 15: generating instead of averaging. A diffusion (or flow-matching) decoder of mels
# conditioned on the duration model's frames, monotonic alignment search, and a small VITS-like
# model in mel space. Each run has its own stem, over the text from this line to _stem15.
class MelDenoiser(nn.Module):
    """A 1-D convolutional denoiser over frames: x_t and the condition (B, T, 40) side by
    side, gated dilated convolutions (WaveNet's and DiffWave's), the time t in [0, 1] added to
    each."""

    def __init__(self, width: int = 96, dilations=(1, 2, 4, 8, 1, 2, 4, 8)):
        super().__init__()
        from lab.denoisers import time_embedding

        self.embed_t = time_embedding
        self.inp = nn.Conv1d(80, width, 3, padding=1)
        self.time = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))
        self.convs = nn.ModuleList(
            nn.Conv1d(width, 2 * width, 3, padding=d, dilation=d) for d in dilations
        )
        self.projs = nn.ModuleList(nn.Conv1d(width, width, 1) for _ in dilations)
        self.out = nn.Conv1d(width, 40, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, t, cond):
        h = self.inp(torch.cat([x, cond], -1).transpose(1, 2))
        e = self.time(self.embed_t(torch.as_tensor(t).reshape(-1).expand(len(x)), 64))[
            :, :, None
        ]
        for conv, proj in zip(self.convs, self.projs, strict=True):
            a, b = conv(h + e).chunk(2, 1)
            h = h + proj(torch.tanh(a) * torch.sigmoid(b))
        return self.out(h).transpose(1, 2)


@lru_cache(maxsize=1)
def conditions(n: int = 1500):
    """(normalised real frames, the duration model's frames from the TRUE durations) for the n
    training sentences: pairs aligned frame by frame, the condition the decoder learns from."""
    model = tts("duration")[0]
    data = [example(u) for u in corpus(n, seed=0)]
    out = []
    with torch.no_grad():
        for e in data:
            toks = e["tokens"][None]
            h, _ = model.encode(toks, torch.tensor([toks.shape[1]]))
            out.append((e["mel"], model.decode(h, e["dur"][None])[0]))
    return out


def mas(logp: np.ndarray) -> np.ndarray:
    """Monotonic alignment search (Glow-TTS): for a (tokens N, frames T) matrix of
    log-likelihoods, the token of each frame on the monotonic path, starting at token 0 and
    ending at token N - 1, each token holding at least one frame, that maximises the summed
    log-likelihood."""
    n, t = logp.shape
    q = np.full((n, t), -np.inf)
    q[0, 0] = logp[0, 0]
    for j in range(1, t):
        stay = q[:, j - 1]
        move = np.concatenate([[-np.inf], q[:-1, j - 1]])
        q[:, j] = np.maximum(stay, move) + logp[:, j]
    path, i = np.zeros(t, dtype=int), n - 1
    for j in range(t - 1, -1, -1):
        path[j] = i
        if j > 0 and i > 0 and q[i - 1, j - 1] > q[i, j - 1]:
            i -= 1
    return path


class SmallVITS(nn.Module):
    """VITS's training scheme in mel space, small: a text encoder gives each token a prior
    N(mu, sigma) over a latent of 16 numbers; a posterior encoder reads the real frames into
    q(z | x); MAS aligns the frames' latents to the tokens; a decoder turns z back into
    frames; a duration predictor learns the durations MAS found. No flow and no waveform
    decoder: chapter 11's vocoder makes the sound."""

    def __init__(self, d: int = 96, z: int = 16):
        super().__init__()
        self.d, self.z = d, z
        self.embed = nn.Embedding(len(TOKENS), d, padding_idx=0)
        block = nn.TransformerEncoderLayer(
            d, 2, 4 * d, dropout=0.1, batch_first=True, norm_first=True
        )
        self.text = nn.TransformerEncoder(block, 2, enable_nested_tensor=False)
        self.prior = nn.Linear(d, 2 * z)
        self.duration = Predictor(d)
        def conv(a, b):
            return nn.Sequential(nn.Conv1d(a, b, 5, padding=2), nn.ReLU())

        self.post = nn.Sequential(conv(40, d), conv(d, d), nn.Conv1d(d, 2 * z, 1))
        self.dec = nn.Sequential(
            conv(z, d), conv(d, d), conv(d, d), nn.Conv1d(d, 40, 5, padding=2)
        )

    def encode_text(self, toks, n_tok):
        mask = torch.arange(toks.shape[1])[None] >= n_tok[:, None]
        h = self.text(
            self.embed(toks) + positions(toks.shape[1], self.d), src_key_padding_mask=mask
        )
        mu, logs = self.prior(h).chunk(2, -1)
        return h, mu, logs

    def decode(self, z):
        return self.dec(z.transpose(1, 2)).transpose(1, 2)

    @torch.no_grad()
    def synthesize(self, toks, temperature: float = 0.667, seed: int = 0):
        """One utterance: (frames (T, 40), durations). The prior is sampled at the
        temperature."""
        toks = torch.as_tensor(toks)[None]
        h, mu, logs = self.encode_text(toks, torch.tensor([toks.shape[1]]))
        dur = torch.clamp(torch.round(torch.expm1(self.duration(h))), min=0).long()
        dur[0, 0] = max(int(dur[0, 0]), 1)
        m, s = length_regulate(mu, dur), length_regulate(logs.exp(), dur)
        g = torch.Generator().manual_seed(seed)
        z = m + temperature * s * torch.randn(m.shape, generator=g)
        return self.decode(z)[0], dur[0]


def vits_loss(model, b, kl_weight: float):
    """(loss, recon, kl, duration loss) for a batch: posterior sample, MAS against the priors
    (no gradient through the search), the prior expanded along the path, L1 on the frames."""
    h, mu, logs = model.encode_text(b["tokens"], b["n_tok"])
    stats = model.post(b["mel"].transpose(1, 2)).transpose(1, 2)
    m_q, logs_q = stats.chunk(2, -1)
    z = m_q + torch.randn_like(m_q) * logs_q.exp()
    durs, kls, recons = [], [], []
    for i in range(len(z)):
        n, t = int(b["n_tok"][i]), int(b["n_mel"][i])
        zi, mi, si = z[i, :t], mu[i, :n], logs[i, :n]
        with torch.no_grad():
            ll = (
                -0.5 * (((zi[None] - mi[:, None]) / si.exp()[:, None]) ** 2).sum(-1)
                - si.sum(-1)[:, None]
            )
            path = torch.as_tensor(mas(ll.numpy()))
        durs.append(torch.bincount(path, minlength=n))
        mp, sp = mi[path], si[path]
        kl = (
            sp
            - logs_q[i, :t]
            + (logs_q[i, :t].exp() ** 2 + (m_q[i, :t] - mp) ** 2) / (2 * (2 * sp).exp())
            - 0.5
        )
        kls.append(kl.sum(-1).mean())
        recons.append((model.decode(zi[None])[0] - b["mel"][i, :t]).abs().mean())
    dur = torch.zeros_like(b["dur"])
    for i, d in enumerate(durs):
        dur[i, : len(d)] = d
    tok_mask = (torch.arange(b["tokens"].shape[1])[None] < b["n_tok"][:, None]).float()
    dl = (
        (model.duration(h.detach()) - torch.log1p(dur.float())) ** 2 * tok_mask
    ).sum() / tok_mask.sum()
    recon, kl = torch.stack(recons).mean(), torch.stack(kls).mean()
    return recon + kl_weight * kl / model.z + dl, recon, kl, dl


CONFIGS15 = {
    "diffusion": {"kind": "diffusion", "steps": 4000},
    "flow": {"kind": "flow", "steps": 4000},
    "vits": {"kind": "vits", "steps": 2500, "kl": 1.0},
    "vits_heavy_kl": {"kind": "vits", "steps": 2500, "kl": 100.0},
}
CROP = 96  # frames per training crop of the mel decoders


def build15(config: dict) -> nn.Module:
    return SmallVITS() if config["kind"] == "vits" else MelDenoiser()


def train15(config: dict) -> dict:
    """Train one model of CONFIGS15 on the 1,500 S1 sentences of chapter 14; log [step, mean
    loss over the last 100 steps] (for vits also the reconstruction and KL terms)."""
    from lab import diffusion, flowmatch

    torch.manual_seed(0)
    rng, g = np.random.default_rng(0), torch.Generator().manual_seed(0)
    model, kind = build15(config), config["kind"]
    opt = torch.optim.Adam(
        model.parameters(), config.get("lr", 1e-3 if kind == "vits" else 2e-4)
    )
    if kind == "vits":
        data = [example(u) for u in corpus(1500, seed=0)]
    else:
        pairs, schedule = conditions(), diffusion.linear_schedule()
    log, recent, start = [], [], time.time()
    for step in range(1, config["steps"] + 1):
        if kind == "vits":
            b = collate([data[i] for i in rng.integers(0, len(data), 16)])
            loss, recon, kl, dl = vits_loss(model, b, config["kl"])
            parts = [float(loss), float(recon), float(kl), float(dl)]
        else:
            xs, cs = [], []
            for i in rng.integers(0, len(pairs), 16):
                x, c = pairs[i]
                s = int(rng.integers(0, max(1, x.shape[0] - CROP) + 1))
                x, c = x[s : s + CROP], c[s : s + CROP]
                pad = CROP - x.shape[0]
                xs.append(F.pad(x, (0, 0, 0, pad)))
                cs.append(F.pad(c, (0, 0, 0, pad)))
            x0, cond = torch.stack(xs), torch.stack(cs)
            if kind == "diffusion":
                loss = diffusion.diffusion_loss(model, schedule, x0, g, cond=cond)
            else:
                loss = flowmatch.fm_loss(model, x0, g, cond=cond)
            parts = [float(loss)]
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        recent.append(parts)
        if step % 100 == 0:
            log.append([step] + [float(v) for v in np.mean(recent, axis=0)])
            recent = []
    return {"state": model.state_dict(), "log": log, "seconds": time.time() - start}


def _stem15(name: str) -> str:
    here = Path(__file__).resolve()
    text = here.read_text(encoding="utf8")
    part = text[text.index("# Chapter 15:") : text.index("def _stem15(")]
    return f"tts15-{name}-" + fingerprint(part, _stem("duration"), CONFIGS15[name])


def tts15(name: str):
    """(model in eval mode, {log, seconds}) for a name of CONFIGS15, trained once."""
    stem = _stem15(name)
    cache = cached_run(stem, [sys.executable, "-m", "lab.tts", name], (".pt",))
    run = torch.load(cache / f"{stem}.pt", weights_only=True)
    model = build15(CONFIGS15[name])
    model.load_state_dict(run["state"])
    return model.eval(), {k: run[k] for k in ("log", "seconds")}
if __name__ == "__main__":
    torch.set_num_threads(1)
    name = sys.argv[1]
    if name in CONFIGS:
        result, stem = train_tts(CONFIGS[name]), _stem(name)
    else:
        result, stem = train15(CONFIGS15[name]), _stem15(name)
    atomic_save(result, cache_dir() / f"{stem}.pt")
    print(json.dumps({"name": name, "seconds": result["seconds"], "last": result["log"][-1]}))
