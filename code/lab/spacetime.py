"""Spacetime patches and video latents (Book 13, ch. 3): tubelets, a transformer denoiser with
joint or factorised attention over them, a 3D convolutional video VAE, and packed sequences.

Clips are (B, F, C, H, W) in [-1, 1]; models are called model(x, t, cond=None) like Book 12's,
with t a float tensor (B,) in [0, 1] (t = 0 data, t = 1 noise).
"""
import torch
import torch.nn.functional as F
from torch import nn

from lab.attention import MultiHeadAttention
from lab.denoisers import Conditioning, DiTBlock, _seeded, modulate
from lab.vae import _Likelihood


def tubelets(x, t, p):
    """(B, F, C, H, W) -> (B, F/t * H/p * W/p, C*t*p*p): tubelets in time-major order."""
    B, Fr, C, H, W = x.shape
    x = x.view(B, Fr // t, t, C, H // p, p, W // p, p).permute(0, 1, 4, 6, 3, 2, 5, 7)
    return x.reshape(B, (Fr // t) * (H // p) * (W // p), C * t * p * p)


def untubelets(tokens, t, p, shape):
    """The inverse of tubelets; shape is (F, C, H, W)."""
    Fr, C, H, W = shape
    B = len(tokens)
    x = tokens.view(B, Fr // t, H // p, W // p, C, t, p, p).permute(0, 1, 5, 4, 2, 6, 3, 7)
    return x.reshape(B, Fr, C, H, W)


class TubeletEmbed(nn.Module):
    """A linear map of each (t, p, p) tubelet to d numbers: a Conv3d with stride = kernel."""

    def __init__(self, channels, d, t, p):
        super().__init__()
        self.t, self.p = t, p
        self.proj = nn.Conv3d(channels, d, (t, p, p), stride=(t, p, p))

    def forward(self, x):
        h = self.proj(x.transpose(1, 2))  # (B, d, F/t, H/p, W/p)
        return h.flatten(2).transpose(1, 2)  # (B, tokens, d), time-major


class SpacetimeDenoiser(nn.Module):
    """A transformer denoiser on tubelet tokens of a clip (B, F, C, H, W).

    attention="joint": every block attends over all T*N tokens of the clip. "factorised":
    blocks alternate between spatial attention (the N tokens of one time step) and temporal
    attention (the T tokens of one position), so the same number of blocks has the same
    parameters. Learned positions, adaLN-zero blocks (Book 12's DiTBlock), a zero output layer.
    """

    def __init__(self, channels=3, frames=8, size=16, t=2, p=2, d=64, heads=4, layers=4,
                 attention="joint", seed=0):
        super().__init__()
        if attention not in ("joint", "factorised"):
            raise ValueError("attention must be 'joint' or 'factorised'")
        self.shape, self.t, self.p = (frames, channels, size, size), t, p
        self.attention = attention
        self.T, self.N = frames // t, (size // p) ** 2

        def build():
            self.embed = TubeletEmbed(channels, d, t, p)
            self.pos = nn.Parameter(0.02 * torch.randn(1, self.T * self.N, d))
            self.cond = Conditioning(d, 64)
            self.blocks = nn.ModuleList(DiTBlock(d, heads, d) for _ in range(layers))
            self.final_norm = nn.LayerNorm(d, elementwise_affine=False)
            self.final_ada = nn.Linear(d, 2 * d)
            self.out = nn.Linear(d, channels * t * p * p)
            for layer in (self.final_ada, self.out):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        _seeded(seed, build)

    def null_cond(self, n):
        return None

    def forward(self, x, t, cond=None):
        B, T, N = len(x), self.T, self.N
        h = self.embed(x) + self.pos  # (B, T*N, d), time-major
        c = self.cond(t)
        d = h.shape[-1]
        for i, block in enumerate(self.blocks):
            if self.attention == "joint":
                h = block(h, c)
            elif i % 2 == 0:  # spatial: the N tokens of each time step
                h = block(h.reshape(B * T, N, d), c.repeat_interleave(T, 0))
                h = h.reshape(B, T * N, d)
            else:  # temporal: the T tokens of each position
                s = h.view(B, T, N, d).transpose(1, 2).reshape(B * N, T, d)
                s = block(s, c.repeat_interleave(N, 0))
                h = s.view(B, N, T, d).transpose(1, 2).reshape(B, T * N, d)
        shift, scale = self.final_ada(F.silu(c)).chunk(2, dim=1)
        out = self.out(modulate(self.final_norm(h), shift, scale))
        return untubelets(out, self.t, self.p, self.shape)


class VideoVAE(_Likelihood):
    """Clips (B, F, C, H, W) -> latents (B, F / 2^a, latent, H / 2^b, W / 2^b), where
    a = time_halvings and b = space_halvings.

    3D convolutions; each downsampling layer halves time while time halvings remain and space
    while space halvings remain. Widths double up to 4 * width. The decoder mirrors it with
    nearest-neighbour upsampling. Book 12's VAE interface: encode -> (mean, logvar),
    decode, nll, and so lab.vae.train_vae and elbo_terms (beta=0 is a plain autoencoder).
    """

    def __init__(self, channels=3, latent_channels=4, width=16, time_halvings=1,
                 space_halvings=2, likelihood="gaussian", seed=0):
        super().__init__()
        self.time_halvings, self.space_halvings = time_halvings, space_halvings
        self.latent_channels = latent_channels
        self._init_likelihood(likelihood)
        steps = max(time_halvings, space_halvings)
        factors = [(2 if i < time_halvings else 1, 2 if i < space_halvings else 1)
                   for i in range(steps)]

        def build():
            enc, c = [nn.Conv3d(channels, width, 3, padding=1), nn.SiLU()], width
            for ft, fs in factors:
                c2 = min(2 * c, 4 * width)
                enc += [nn.Conv3d(c, c2, 3, stride=(ft, fs, fs), padding=1), nn.SiLU()]
                c = c2
            enc += [nn.Conv3d(c, c, 3, padding=1), nn.SiLU()]
            enc += [nn.Conv3d(c, 2 * latent_channels, 1)]
            self.encoder = nn.Sequential(*enc)
            dec = [nn.Conv3d(latent_channels, c, 3, padding=1), nn.SiLU()]
            widths = [width] + [min(width * 2 ** (i + 1), 4 * width) for i in range(steps)]
            for i, (ft, fs) in reversed(list(enumerate(factors))):
                dec += [nn.Upsample(scale_factor=(ft, fs, fs), mode="nearest"),
                        nn.Conv3d(widths[i + 1], widths[i], 3, padding=1), nn.SiLU()]
            dec += [nn.Conv3d(width, channels, 3, padding=1)]
            self.decoder = nn.Sequential(*dec)
        _seeded(seed, build)

    def latent_shape(self, shape):
        Fr, _, H, W = shape
        return (Fr >> self.time_halvings, self.latent_channels, H >> self.space_halvings,
                W >> self.space_halvings)

    def encode(self, x):
        mean, logvar = self.encoder(x.transpose(1, 2)).chunk(2, dim=1)
        return mean.transpose(1, 2), logvar.transpose(1, 2)  # (B, F', latent, H', W')

    def decode(self, z):
        return self.decoder(z.transpose(1, 2)).transpose(1, 2)


def pack(token_sets):
    """Concatenate token sets [(L_i, d)] into one sequence (1, sum L_i, d) and return it with
    the block-diagonal mask (sum L_i, sum L_i), True where two tokens belong to one set."""
    ids = torch.cat([torch.full((len(s),), i) for i, s in enumerate(token_sets)])
    return torch.cat(token_sets)[None], ids[:, None] == ids[None, :]


class PackedAttention(nn.Module):
    """One residual self-attention layer over a packed sequence, with or without its mask."""

    def __init__(self, d, heads, seed=0):
        super().__init__()
        _seeded(seed, lambda: setattr(self, "attn", MultiHeadAttention(d, heads)))
        self.norm = nn.LayerNorm(d)

    def forward(self, h, mask=None):
        q = self.norm(h)
        return h + self.attn(q, q, q, mask)[0]


def track_curve(model, every_log):
    """A log(step, loss) callback that samples 32 clips and records [step, median track error,
    share of square frames] into every_log."""
    from lab import videogen

    def log(step, loss):
        model.eval()
        clips = videogen.sample(model, 32, seed=2)
        err = videogen.track_error(clips).nan_to_num(float("inf")).median()
        square = videogen.square_frames(clips).float().mean()
        every_log.append([step, float(err), float(square)])
        model.train()
    return log


DENOISERS = {"narrow": {"attention": "joint", "p": 4},  # tubelets of 96 numbers, tokens of 64
             "joint": {"attention": "joint"}, "factorised": {"attention": "factorised"}}


def denoiser(name):
    """An untrained SpacetimeDenoiser of one of the chapter's kinds."""
    return SpacetimeDenoiser(**DENOISERS[name])


def train_denoiser(name, steps=1500):
    """A SpacetimeDenoiser on moving_squares(2048, 0), Book 12's flow matching, batch 16."""
    from lab import videogen
    from lab.gentrain import flow_objective, train_steps
    video, _ = videogen.moving_squares(2048, seed=0)
    model = denoiser(name)
    curve = []
    log = track_curve(model, curve)
    log(0, None)
    run = train_steps(model, flow_objective(), video, steps, batch=16, lr=1e-3, warmup=100,
                      log=log, log_every=250)
    return {"state": model.state_dict(), "losses": run["losses"], "curve": curve}


def train_autoencoder(time_halvings, beta=0.0, steps=1500):
    """A VideoVAE on moving_squares(2048, 0), trained by lab.vae.train_vae; beta=0: plain."""
    from lab import videogen
    from lab.vae import train_vae
    video, _ = videogen.moving_squares(2048, seed=0)
    model = VideoVAE(time_halvings=time_halvings)
    hist = train_vae(model, video, steps, batch=16, lr=1e-3, beta=beta)
    return {"state": model.state_dict(), "rec": hist["rec"], "kl": hist["kl"]}


def train_latent(latents, steps=5000):
    """A SpacetimeDenoiser on latent clips (n, F', 4, 4, 4): one token per latent position."""
    from lab.gentrain import flow_objective, train_steps
    _, Fl, C, H, _ = latents.shape
    model = latent_denoiser(Fl, C, H)
    run = train_steps(model, flow_objective(), latents, steps, batch=16, lr=1e-3, warmup=100)
    return {"state": model.state_dict(), "losses": run["losses"]}


def latent_denoiser(frames=4, channels=4, size=4):
    return SpacetimeDenoiser(channels=channels, frames=frames, size=size, t=1, p=1)


# time halvings and beta
AUTOENCODERS = {"ae2": (1, 0.0), "ae4": (2, 0.0), "ae8": (3, 0.0), "vae2": (1, 1.0)}
# source autoencoder, and the factor on its latents: None scales them to unit std; 10
# stands for an equally good autoencoder whose encoder output is 10 times larger (and
# whose decoder divides by 10)
LATENTS = {"latent_vae": ("vae2", None), "latent_ae": ("ae2", None),
           "latent_x10": ("ae2", 10.0)}


def video_vae(name):
    """An untrained VideoVAE of one of the chapter's kinds."""
    return VideoVAE(time_halvings=AUTOENCODERS[name][0])


def encode_all(vae, video, batch=256):
    """The posterior means of every clip, in batches, without gradients."""
    with torch.no_grad():
        return torch.cat([vae.encode(video[i:i + batch])[0]
                          for i in range(0, len(video), batch)])


def train_kind(name, load):
    """Train one of the chapter's models; load(other) returns another kind's trained result."""
    from lab import videogen
    if name in DENOISERS:
        return train_denoiser(name)
    if name in AUTOENCODERS:
        halvings, beta = AUTOENCODERS[name]
        return train_autoencoder(halvings, beta)
    source, factor = LATENTS[name]
    vae = video_vae(source)
    vae.load_state_dict(load(source)["state"])
    z = encode_all(vae, videogen.moving_squares(2048, seed=0)[0])
    scale = float(1 / z.std()) if factor is None else factor
    return {**train_latent(z * scale), "scale": scale}
