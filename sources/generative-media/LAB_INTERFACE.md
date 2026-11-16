# Book 13's lab interface

Written by Book 13's lab stint for `code/lab/INTERFACES.md`. A module listed under a FROZEN heading stays
byte-identical from then on; additions go in a new module, and a defect goes to the main session.

None of the three modules downloads anything: every sound and every clip is made from a seed. Tests:
`code/lab/tests/test_audio.py`, `test_speech.py`, `test_clips.py` (22 tests, about 2 s, no cache needed:
the WAV test writes into a `tmp_path` through `LAB_CACHE`).

## FROZEN 2026-11-14 22:33: lab/audio.py

```python
SR, N_FFT, WIN, HOP, N_MELS, FLOOR = 16000, 512, 400, 160, 40, 1e-5
sound_path(chapter, name) -> Path          # $LAB_CACHE or .lab-cache / sounds/generative-media/<chapter>/<name>; folder made
write_wav(path, x, sr=SR) -> dict          # mono int16 PCM, x float in [-1, 1]; beyond is clipped and counted
                                           # {"path": ".lab-cache/...", "seconds", "rms_dbfs", "peak_dbfs", "clipped"}
describe(info) -> str                      # "wrote .lab-cache/.../x.wav: 1.00 s, RMS -20.0 dBFS, peak -6.1 dBFS, 0 clipped"
read_wav(path) -> (float32 array, sr)      # int16 / 32767
rms_dbfs(x), peak_dbfs(x) -> float         # 20 log10 against 1.0; full-scale sine: -3.01 RMS; -inf for silence
snr_db(reference, estimate) -> float       # 10 log10(sum ref^2 / sum (ref - est)^2)
resample(x, sr_in, sr_out) -> float64      # scipy resample_poly, its default Kaiser anti-aliasing filter
hann(win=WIN, n_fft=N_FFT)                 # periodic Hann of win samples, zero-padded centrally to n_fft (torch's)
stft(x, n_fft, win, hop) -> complex (n_fft//2+1, 1 + len(x)//hop)   # centred, reflect-padded by n_fft//2
istft(spec, n_fft, win, hop, length=None)  # windowed overlap-add / sum of squared windows; exact inverse of stft
hz_to_mel(f), mel_to_hz(m)                 # 2595 log10(1 + f/700)
mel_filterbank(sr, n_fft, n_mels, fmin=0, fmax=sr/2) -> (n_mels, bins)   # triangles of peak 1, even in mel
log_mel(x, sr, n_mels, n_fft, win, hop, floor) -> (n_mels, frames)       # ln(max(mel @ |STFT|, floor)): magnitude
torch_stft(x, ...) , torch_log_mel(x, ...) # the same in torch on (..., n), differentiable; match NumPy to 1e-9
spectral_convergence(ref_mag, est_mag) -> float   # ||ref - est||_F / ||ref||_F
griffin_lim(mag, n_iter=100, momentum=0.0, seed=0, length=None, n_fft, win, hop, log=None) -> float64 wave
                                           # random initial phase from seed; momentum 0.99 = fast Griffin-Lim;
                                           # log(i, spectral convergence) after each pass
```

Example:
```python
from lab import audio
mag = abs(audio.stft(x))                            # x: 16 kHz float wave
y = audio.griffin_lim(mag, n_iter=50, length=len(x))
print(audio.describe(audio.write_wav(audio.sound_path("09-phase", "gl50.wav"), y)))
```

## FROZEN 2026-11-14 22:33: lab/speech.py

The invented language: 16 phonemes, `VOWELS = a e i o u`, `CONSONANTS = m n l r v f s h p t k`, codas
`n s`. A 400-word `LEXICON` (tuples of phonemes, seed 13); `TEST_WORDS = LEXICON[::10]` never appear in a
training sentence, `TRAIN_WORDS` the other 360. Spelling: /k/ is "c" before a, o, u and "k" otherwise; /f/ is
"ph" word-initially and "f" elsewhere. `ALPHABET` = the 17 letters used, then space, ".", "?".

```python
Speaker(name, f0, formant_scale, tilt, jitter, rate, breath=0.01)   # frozen dataclass
SPEAKERS = S1..S6   (f0 115, 135, 205, 230, 165, 185 Hz); TRAIN_SPEAKERS = S1..S5; HELD_OUT_SPEAKER = S6
BY_NAME["S3"]; make_speaker(seed, name=None) -> Speaker            # more speakers, same ranges
spell(word_phonemes) -> str;  read(text) -> phonemes with "|" between words (inverse; punctuation dropped)
default_durations(phonemes, speaker, seed=0) -> seconds per phoneme ("|" = 0)
synthesize(phonemes, speaker=S1, seed=0, sr=16000, durations=None, question=False, silence=0.1)
    -> (float32 wave at RMS -20 dBFS, alignment [(phoneme, start_s, end_s)] without "|")
sentence(seed, n_words=(2, 6), split="train"|"test"|"all") -> (text, phonemes, question)   # 1 in 4 a question
utterance(seed, speaker=None|Speaker|"S2", n_words=(2, 6), split="train", sr=16000) -> Utterance
Utterance(text, phonemes, wave, sr, alignment, speaker, words)    # words: (written word, start_s, end_s); .seconds
corpus(n, seed, speakers=TRAIN_SPEAKERS, split="train", n_words=(2, 6)) -> list[Utterance]
    # utterance i: seed * 100003 + i, speaker i % len(speakers)
```

Text looks like `"rimala tau muha sorio polaa napoi?"`. Synthesis is a formant synthesiser (sawtooth source,
spectral tilt, three gliding resonators, band noise for fricatives and bursts), control rate 5 ms, about
0.007 s of compute per second of speech on one thread. A question rises 35 % over its last vowel; pitch
declines 16 % over a sentence.

Example:
```python
from lab import speech
u = speech.utterance(4)                       # u.text, u.wave (16 kHz), u.alignment, u.speaker
train = speech.corpus(2000, seed=0)           # five training speakers, training words
test = speech.corpus(200, seed=1, speakers=(speech.HELD_OUT_SPEAKER,), split="test")
```

## FROZEN 2026-11-14 22:38: lab/clips.py

(Refrozen before any use: the 22:33 version flagged a bounce one step after the last frame; `directions`
and `starts` were added.)

```python
COLOURS = red green blue yellow white (RGB);  DIRECTIONS = right left down up, and the four diagonals
OCCLUDER = (0.5, 0.5, 0.5)                      # a grey vertical bar 6 px wide, in front of every object
Clip(video (F, 3, H, W) float32 [0, 1], tracks (objects, F, 2) (x, y) centres in pixels,
     masks (objects, F, H, W) bool (whole shapes, also behind the bar), caption, shapes, bounced)
make_clip(seed, frames=16, size=32, objects=1, speed=(0.75, 1.75), radius=(3.0, 5.0), occluder=False,
          noise=0.0, shapes=lab.images.SHAPES, colours=tuple(COLOURS), directions=None, starts=None) -> Clip
    # directions: one DIRECTIONS name per object; starts: one (x, y) per object; both override the draws
shape_mask(shape, cx, cy, radius, size) -> (size, size) bool
caption(described, bounced=None) -> "a red disc moves left and a blue cross moves down and bounces"
make_clips(n, seed, **kw) -> (video tensor (n, F, 3, H, W), captions, tracks tensor (n, objects, F, 2))
    # clip i: seed * 100003 + i
```

Constant velocity (speed in px per frame), reflection at the walls, later objects drawn on top, black
background. 256 clips of 16 frames with two objects take about 0.3 s.

Example:
```python
from lab import clips
video, captions, tracks = clips.make_clips(512, seed=0, objects=1)   # (512, 16, 3, 32, 32)
c = clips.make_clip(7, occluder=True)                                # c.masks for object permanence
```

## FROZEN 2026-11-15: lab/stepruns.py

A step's long training, run once and cached. The fingerprint covers the step's text from `def train(` to the
line `# The training runs`, every lab module that text imports (recursively), the name and the arguments: an edit
to any imported lab module retrains every step that uses it, so the video modules below are frozen early.

```python
MARK = "\n# The training runs"
lab_modules(text) -> sorted [Path]             # lab files the text imports, and the ones they import
trained(step_file, name, *args) -> dict        # runs train(name, *args) from the text above MARK in a pinned
                                               # child (lab.runcache.cached_run); cache stem gii-<NN>-<name>-<fp>
```

## FROZEN 2026-11-15: lab/videogen.py

Moving squares and the factorised video denoiser of ch. 2, built on Book 12's U-Net (`lab.denoisers`) and flow
matching (`lab.flowmatch`, `lab.gentrain`). Clips (B, F, C, H, W) in [-1, 1].

```python
moving_squares(n, seed, frames=8, size=16, radius=(2.0, 2.5), speed=(0.75, 1.0), colours=...)
    -> (video, tracks (n, F, 2))               # one square at constant velocity, never touching a wall
MAX_FRAMES = 64; frame_position(frames, d)     # sinusoidal, base 100
TemporalBlock(d, heads, position=True, zero_init=True)   # forward(h, frames): (B*F, N, d) or (B*F, d, H, W)
frame_model(in_channels=3, base=16, seed=0)    # Book 12's UNet, 140,803 parameters
attention_sites(image) -> [AttnBlock]          # in call order
FactorisedDenoiser(image, temporal=True, position=True, zero_init=True, first_frame=False, size=16, seed=1)
    # one TemporalBlock after each U-Net attention site; first_frame: cond frame as 3 extra channels
inflate(image, **kw)                           # FactorisedDenoiser with the image model frozen
KINDS = frames, scratch, inflated, random_init, no_position, first_frame;  INFLATED = the three inflated kinds
build(kind, image_state=None); sample(model, n, seed, steps=20, cond=None, frames=8)
train_video(kind, image_state=None, steps=1500, every=250) -> {"state", "losses", "curve"}
    # curve rows [step, median track error, share of square frames] of 32 clips sampled at seed 2
centres(video, threshold=0.0) -> (B, F, 2)     # brightness centroids, nan for an empty frame
track_error(video) -> (B,)                     # RMS residual of a constant-velocity fit to the centres
square_frames(video, threshold=0.0, area=(9, 36)) -> (B, F) bool
```

Measures to pair: a clip of noise has a static centroid, so its track error (about 0.19) is as low as the data's;
always print the share of square frames with it.

## FROZEN 2026-11-15: lab/spacetime.py

Spacetime patches, a transformer denoiser over them, a 3D convolutional video autoencoder, and packing (ch. 3).
Built on Book 12's `DiTBlock`, `Conditioning`, `modulate` and `_seeded` (`lab.denoisers`), `lab.vae` and
`lab.gentrain`. Any edit retrains every ch. 3 model (about 45 min), since `lab.stepruns` fingerprints the module.

```python
tubelets(x, t, p) -> (B, (F/t)(H/p)(W/p), C*t*p*p)   # time-major; untubelets(tokens, t, p, shape) inverts it
TubeletEmbed(channels, d, t, p)                # Conv3d with stride = kernel; (B, F, C, H, W) -> (B, tokens, d)
SpacetimeDenoiser(channels=3, frames=8, size=16, t=2, p=2, d=64, heads=4, layers=4, attention="joint", seed=0)
    # model(x, t) -> velocity; attention "joint" or "factorised" (even blocks spatial, odd temporal)
VideoVAE(channels=3, latent_channels=4, width=16, time_halvings=1, space_halvings=2, ...)
    # Book 12's VAE interface: encode -> (mean, logvar) (B, F', 4, H', W'); decode(z); train with lab.vae.train_vae
pack(token_sets) -> (packed (1, sum L, d), mask (sum L, sum L) bool)
PackedAttention(d, heads, seed=0)              # forward(h, mask=None): residual self-attention
DENOISERS = narrow (p=4), joint, factorised;  AUTOENCODERS = ae2, ae4, ae8 (1-3 time halvings), vae2 (beta 1)
LATENTS = latent_vae, latent_ae (scaled to unit std), latent_x10 (ae2 latent times 10)
denoiser(name); video_vae(name); latent_denoiser(frames=4, channels=4, size=4)   # t = p = 1
train_kind(name, load) -> dict                 # load(other) returns another kind's trained result
    # denoisers: {"state", "losses", "curve"}; autoencoders: {"state", "rec", "kl"};
    # latents: {"state", "losses", "scale"} (5,000 steps on the 2,048 encoded training clips)
encode_all(vae, video, batch=256); track_curve(model, every_log)
```

## FROZEN 2026-11-15: lab/longvideo.py

Long clips (ch. 4): squares that bounce and may pass behind a grey bar, a window denoiser with some frames
given, extension and keyframes first, and the consistency measures. Built on `lab.clips`, `lab.videogen`
(`FactorisedDenoiser`, `frame_model`, `centres`) and Book 12's `lab.flowmatch.ode_sample` and `lab.gentrain`.
Any edit retrains every ch. 4 model (five kinds, 4 to 8 min each).

```python
WINDOW = 8; GREY = 0.5
bouncing_squares(n, seed, frames=64, size=16, radius=(2.0, 2.5), speed=(0.4, 0.6), bar=None,
                 directions=None, starts=None) -> (video (n, F, 3, H, W) in [-1, 1], tracks (n, F, 2), visible (n, F))
condition(frames, known) -> cond (B, F, 4, H, W)      # given frames where known, and a known channel
ContextDenoiser(context_noise=0.0, noise_level=0.0, seed=2)   # model(x, t, cond); null_cond(n) for guidance
KINDS = extend (4 given), extend_noisy (4 given, context noise up to 0.3), extend_long (6 given),
        keyframes (stride 7, 2 or 4 given), infill (frames 0 and 7 given)
known_pattern(given, n, generator); training_windows(kind, n=4096, seed=0); build(kind)
train_kind(kind, steps=2000) -> {"state", "losses"}  # flow matching, batch 16, p_uncond 0.1
complete(model, frames, known, seed, steps=20)        # given frames kept
extend(model, start, total, context=4, seed=0); keyframes_first(key_model, fill_model, start, total, stride=7, seed=0)
object_colour(video, threshold=0.15) -> (B, F, 3); flicker(video) -> (B,); drift(video) -> (B, F); speed(video) -> (B,)
occluded(width, n=32, left=4, frames=40) -> (video, tracks, visible)   # side 4, 0.5 px a frame, from the left wall
reappears(visible, given) -> (frame of return, hidden frames); object_centre(frame); came_back(video, tracks, frame, tol=1.5)
```

## FROZEN 2026-11-15: lab/videometrics.py

Measuring video models (ch. 5): two small feature networks trained on our own clips (stand-ins for the image
and video classifiers of published metrics), the Frechet distances over their features, a flow-speed motion
distance, a temporal consistency score and rule-based raters. Built on `lab.videogen`, `lab.spacetime`, Book 12's
`lab.genmetrics`, `lab.flowmatch.ode_sample` and `lab.gentrain`. Import it as `import lab.videometrics as vm`
(the stepruns fingerprint does not read `from lab import x as y`). Any edit retrains both encoders (about 1 min
each) and regenerates the five sets of 2,048 clips.

```python
D = 32; GENERATORS = ("real", "frozen", "per-frame", "video", "latent")
generate(name, load, n=2048, seed=5, chunk=256) -> float16 clips   # load(chapter, name): ch. 2 "frames"/"scratch",
                                                                   # ch. 3 "latent_ae"/"ae2"
frame_targets(video, tracks) -> (B, F, 6); clip_targets(video, tracks) -> (B, 8)
FrameEncoder(seed=0); ClipEncoder(seed=0)          # forward -> (B, D); .head predicts the targets
train_encoder(kind, steps=2000, seed=0) -> {"state", "losses"}    # "frame" or "clip"
features(encoder, video, batch=256); frechet(encoder, real, fake)
flow_speeds(video, window=5, blur=1.0) -> (B * (F - 1),); motion_distance(real, fake)   # W1 over 101 quantiles
consistency(encoder, video) -> float; moves_well(video, speed=(0.5, 1.5), straight=0.5) -> (B,) bool
rate(a, b, rule) -> (B,) in {0, 0.5, 1}            # rule "motion" or "sharp"
```

## FROZEN 2026-11-15: lab/vocoder.py

Neural vocoders (ch. 10, used again by ch. 11 and later TTS chapters): an upsampling generator from 40-band
log-mel frames to 16 kHz audio (strides 8 x 5 x 4, kernels twice the stride, 65,185 parameters at 64 channels),
HiFi-GAN-style period discriminators with far fewer channels, the multi-resolution STFT loss, feature matching,
and chapter 8's vowel rule as a measure. The fingerprint covers the whole file plus `lab/audio.py` and
`lab/speech.py`: any edit retrains every cached ch. 10 generator and every
ch. 11 run built on its parts. Note: `vocoder("gan")` is the run at HiFi-GAN's weights 1 and 2, which chapter 10
shows drifting; the book's GAN vocoder is ch. 10's `s09_discriminator.load_gan()`, weights 0.1 and 0.2.

```python
HOP = 160; N_MELS = 40; FRAMES = 64; RESOLUTIONS = ((512, 50, 240), (1024, 120, 600), (256, 25, 120))
LOG_FLOOR = 1e-3
features(wave) -> (40, frames) float32 tensor
Generator(channels=64, strides=(8, 5, 4), kernels=None)   # (B, 40, T) -> (B, 1, 160 T) in (-1, 1)
PeriodDiscriminator(period); MultiPeriodDiscriminator(periods=(2, 3, 5, 7, 11))   # -> (outputs, features)
stft_loss(fake, real, resolutions=RESOLUTIONS, floor=LOG_FLOOR); feature_matching(real_outputs, fake_outputs)
training_set(n=240, seed=21) -> (waves, mels); batch(waves, mels, generator, size=8, frames=FRAMES) -> (x, y)
synthesize(model, wave) -> numpy waveform; validate(model) -> spectral convergence on 4 fixed utterances
scores(rebuild, utterances=VALIDATION) -> {"sc", "mel", "high_db"}; VowelRule(n=60, seed=1).right(wave, alignment)
CONFIGS = {"stft": 3,000 steps, "gan": 2,000 from "stft"}; train_vocoder(config, init_state=None) -> {"state", "log", "seconds"}
vocoder(name) -> (Generator in eval mode, {"log", "seconds"})   # trained once in a pinned child, cached
```

## FROZEN 2026-11-15: lab/codec.py

A small neural audio codec (ch. 18; the codec of ch. 23 and later): four strided convolutions (strides 4, 4, 5, 5)
from 16 kHz to 40 frames a second of 32 numbers, residual vector quantisation with 4 codebooks of 64 codes
(straight-through gradient, codebook and commitment losses), a mirrored transposed-convolution decoder, 131,697
parameters; trained on L1 plus `lab.vocoder.stft_loss`, with 1 to 4 codebooks drawn per batch (quantiser dropout),
k-means initialisation and dead-code resets every 200 steps ("init"), or neither ("plain"). The training sound
comes from a data file passed by path that defines `training_waves(n, seed)`; the fingerprint covers this file,
`lab/vocoder.py` and the data file's text, so any edit retrains both runs (about 3.5 min each). Known defect,
printed in ch. 18: the decoder puts every partial on a multiple of 40 Hz (the frame rate), mean pitch error 0.93
semitones on ch. 18's tunes; models on its tokens inherit it.

```python
STRIDES = (4, 4, 5, 5); HOP = 400; DIM, CODEBOOKS, CODES = 32, 4, 64
CONFIGS = {"init": kmeans + reset, "plain": neither; 1500 steps, lr 1e-3, batch 8, crop 8000}
RVQ(q, k, d)(z (B, T, D), n_q=None) -> (quantised, codes (B, T, n_q), loss); Codec()(wave (B, N), n_q) -> (wave, codes, loss)
rvq_encode(model, wave) -> codes (T, Q) int64; rvq_decode(model, codes, n_q=None) -> numpy wave
train_codec(cfg, waves, seed=0, log_every=200) -> {"state", "log": [(step, loss, codes in use per book)], "seconds"}
codec(name, data_path) -> (Codec in eval mode, {"log", "seconds"})   # trained once in a child, cached
```

## New 2026-11-15: lab/vit.py, lab/scene_qa.py (ch. 20), lab/clip_small.py (ch. 21)

`lab.vit`: ViTConfig(size=32, patch=4, channels=3, d=64, heads=4, layers=4, positions=True), EncoderBlock(d, heads)
(pre-norm, full attention via `lab.attention.MultiHeadAttention`, keeps `.weights`), ViT(cfg).tokens(images) ->
(B, P, d), .features(images) -> (B, 1 + P, d) with the class token first, .attention_maps() -> (layers, B, heads,
1 + P, 1 + P). `lab.scene_qa`: LABELS (colour, shape, size, where, relation), labels(objects), label_table(list),
ordered(objects), qa(objects, rng, kinds) -> [(kind, question, answer)], answer_words(kind). Frozen at the end of
ch. 20 (vit) and ch. 21 (clip_small), whose cached runs they key.

## New 2026-11-15: lab/vlm.py (ch. 22; frozen at ch. 28's start)

Book 9's assistant (tier "base", d 128, block 128) reading 16 image vectors: ch. 21's CLIP image encoder (frozen), its
64 patch outputs average-pooled 2 x 2, a linear projector to 128. The slots are 16 copies of IMAGE =
SPECIALS["reserved_0"] (520) right after <|user|>; their embeddings are replaced by the projected vectors (positions
added). "cross" fusion keeps the text only and puts a gated cross-attention layer (tanh(gate), gate 0 at start) before
each block.

```python
IMAGE, N_IMAGE = 520, 16; image_tokens(patches (B, 64, d)) -> (B, 16, d); encode(images, encoder=None) -> (B, 16, 32)
vlm_prompt(tok, question, answer=None, slots=True) -> (ids, mask); batch(tok, items, slots) -> (ids, target, -1 off)
GatedCrossAttention(d, heads); VLM(gpt, d_image=32, fusion="tokens"|"cross")(ids, features) -> logits
make_data(n, seed, kind="qa"|"caption", objects=(1, 2)) -> (scenes, features, turns)
CONFIGS: stage1 (projector, captions, 400) -> stage2 (LoRA r 8 + projector, QA, 600); cold (stage2 without stage1);
full (all, QA, 600, lr 3e-4); cross (cross layers + LoRA + projector, QA, 600); TRAIN_SEED 22_000, BATCH 32, LR 2e-3
build(name, features_dim=32, start=None) -> (model, tok, params); train_vlm(name, features=None, seed=0, start=None)
answer(model, tok, features, questions, max_new=12) -> greedy replies; vlm(name="stage2") -> (VLM, tok, run)
```
