"""Phase A briefs of One Artificial Intelligence Book 13, Generative Models II: Video, Audio and Multimodal. Read by
tools/make_briefs.py.

What a step prints decides what the chapter says: every expected result below is a plan, never a number for print.
Facts are leads until a ledger row says otherwise. The arXiv ids named in "papers" are leads too: each paper file is
written only after the paper is fetched and read (arXiv API, pdftotext). Numbers marked "Phase A scratch" came from
throwaway timings on a loaded laptop (one thread, nice 19, four other writers running) and never go in print.

Notation is Book 5's (d, h, N, T, B, n_v, L in nats per token). For media: a clip is (B, F, C, H, W) with F frames
(T stays a token count); audio is a float waveform x[n] in [-1, 1] at sample rate f_s; a spectrogram is (bins, frames)
with hop R samples. Ports 36000-36999: steps of chapter N use 36000 + 10 N to + 9, tests 36500 + 10 N to + 9.

THE MODELS. No pretrained weights, no paid API, no external model: every model trains when its script runs, and the
long ones are cached under .lab-cache/ by a CLI run before capture (lab.runcache). Print names the tier of every output:
a real run of our model, a seeded STAND-IN (knobs printed), or a REPLAY of our own recording.
  BASE, SMALL   Book 5's language models (lab.base_model), loaded, never retrained. The language side of Part IV.
  ASSISTANT     Book 9's assistant (lab.assistant), the starting point of the vision-language model (ch. 22, 28).
  VIDEO-DM      Book 13's video denoiser (Part I): lab.videogen backbones (per-frame, factorised space-time, joint
                spacetime patches) trained with Book 12's frozen diffusion and flow-matching core. Phase A scratch: a
                4-block d=64 transformer on 128 tokens, batch 32, one Adam step in 0.21 s, so 3,000 steps in about 10 min.
  VOCODER       ch. 10-11 (lab.vocoder): a small transposed-convolution generator (about 66 thousand parameters in the
                scratch) with multi-resolution STFT and GAN losses. Phase A scratch: one step on 8 x 0.64 s in 0.11 s.
  ASR           ch. 12-13 (lab.asr): a CTC model, then an encoder-decoder, on generated speech.
  TTS           ch. 14-15, 19 (lab.tts): a duration-based acoustic model (and a Tacotron-style one) + VOCODER.
  CODEC         ch. 18, 23 (lab.codec): a small convolutional codec with residual vector quantisation.
  VIT, CLIP-S   ch. 20-21 (lab.vit, lab.clip_small) on generated scenes.
  VLM           ch. 22, 24, 28 (lab.vlm): VIT encoder + projector + ASSISTANT's lab.gpt decoder, image tokens behind a
                reserved special id.

Evidence tiers, named in every chapter: MEASURED HERE (our models on our generated media), MECHANISM ON A STAND-IN (a
planted effect in a toy whose size we chose), NOT REPRODUCED (frontier systems, from their papers, in dated boxes or
paper files). Raters and graders are programs, and print says so every time.

GENERATED MEDIA (seeded, said so in print, nothing downloaded):
  lab.clips     moving shapes: 1-3 objects (the four shapes of lab.images.SHAPES) on 16x16 or 32x32 canvases, 8-32
                frames, constant velocities with bounces, an optional occluding bar, ground-truth tracks and masks.
  lab.speech    formant speech of an invented language: about 16 phonemes (vowels as formant targets, nasals, voiceless
                fricatives as noise bands, plosives as closure + burst), CV-syllable words with a spelling a few rules
                away from their sounds, six synthetic speakers (pitch, formant scale, tilt, jitter, speed), prosody
                (declination, a question rise), and exact phoneme alignments. Phase A scratch: synthesis at about 0.003 s
                per second of audio. No voice of a real person, so consent is never in question for the defaults.
  lab.scenes    Book 12's generated scenes (coloured shapes, captions, layouts, boxes; frozen in its lab stint).
  lab.scene_qa  Book 13's addition on top of it (a new module, never an edit): question-answer pairs (colour, shape,
                count, position, relation, presence of absent objects) read from the layout, and small "form
                screens" with labelled buttons in a 3x5 bitmap font (Book 16 ch. 18's pointer). ASCII only, tokenised
                by the frozen lab.chat tokeniser.
  music         melodies from a seeded grammar of scales, motifs and cadences, as note events, rendered by additive
                synthesis (ch. 18). No recording, no score, no public-domain tune copied.
Real speech is used only if the user approves a dataset (see PROGRESS.md, "Data to approve"); every chapter is planned
and written on lab.speech first.

AUDIO DELIVERY (proposal for the sync): a step that makes a sound writes a mono 16-bit WAV with lab.audio.write_wav into
.lab-cache/sounds/generative-media/<NN-chapter>/<step>_<name>.wav (gitignored, made when run) and prints one line:
path, duration, RMS level in dBFS and peak. Print places \\omlisten{<step>}{<name>}{<what to listen for>} beside the
output: "Listen: run s07, then play <name>.wav". No URL or QR code yet. A short list of clips per chapter (at most
2 s each, 16 kHz, about 64 KB each) is named in PROGRESS.md for the HTML reader to embed later.

LAB (proposed at Phase A, frozen at the sync or at their chapter):
  Stint before chapter 1 (generators only, no training): lab/audio.py, lab/speech.py, lab/clips.py; lab/scene_qa.py
  as soon as Book 12's lab.scenes is frozen (at the latest before ch. 20).
  Written in their chapters, frozen there, called by later chapters of this book (and by Books 14 and 20 if they
  wish): lab/videogen.py (ch. 2-3), lab/vocoder.py (ch. 10-11), lab/asr.py (ch. 12-13), lab/tts.py (ch. 14, 19),
  lab/codec.py (ch. 18), lab/vit.py (ch. 20), lab/clip_small.py (ch. 21), lab/vlm.py (ch. 22, 28).
From Book 12 (frozen in its lab stint): lab.diffusion (schedules, q_sample, diffusion_loss, ddpm_sample, ddim_sample,
guided), lab.flowmatch (linear_path, fm_loss, ode_sample), lab.denoisers (time_embedding, patchify), lab.vae (the KL and
reparameterisation pieces), lab.genmetrics (frechet_distance), lab.scenes. They must accept any tensor shape: clips
(B, F, C, H, W) and mels (B, bins, frames). Needed from ch. 2 (video), ch. 15
(diffusion TTS) and ch. 3 (video latents). If late: write ch. 1, then Part II and III except ch. 15, then come back.
"""

SLUG = "generative-media"
PFX = "gii"
HEAD = "One Artificial Intelligence Book 13 --- Generative Models II: Video, Audio and Multimodal"

CLIPS = "lab.clips: generated clips of moving shapes, seeded, said so in print; no download"
SPEECH = ("lab.speech: generated formant speech of an invented language, six synthetic speakers, 16 kHz, exact "
          "alignments, seeded; no download, no real voice")
SCENES = ("Book 12's lab.scenes (generated coloured shapes with captions and layouts) and lab.scene_qa (questions, "
          "forms), seeded; no download")
B12 = ("Book 12's frozen lab.diffusion, lab.flowmatch, lab.denoisers and lab.vae (its lab stint; fallback in "
       "PROGRESS.md)")


def ch(num, slug, title, kind, pages, hook, sections, defines, uses, arc, failures, problem, facts,
       papers=(), figures=(), lab=(), data=SPEECH):
    return dict(slug=f"{num:02d}-{slug}", title=title, kind=f"{kind}, {pages} pp", hook=hook, sections=list(sections),
                defines=list(defines), uses=list(uses), arc=list(arc), failures=list(failures), problem=problem,
                facts=list(facts), papers=list(papers), figures=list(figures), lab=list(lab), data=data)


PART_VIDEO = [
    ch(1, "video-as-data", "Video as Data", "lesson", 15,
       "A clip of one square sliding across a 32x32 canvas for 16 frames holds 16 times the pixels of one image, yet "
       "storing the first frame and one motion vector per block rebuilds it almost exactly. Shuffle the frames and "
       "every per-frame statistic is unchanged while the clip is nonsense: what makes video video lives between frames.",
       ["A clip is a tensor", "How much changes between frames", "Motion as a field", "Coding a frame from the last one",
        "Sampling in time", "What a generator must get right"],
       ["frame rate", "video clip", "temporal redundancy", "intra-coded frame", "predicted frame",
        "motion vector", "block matching", "motion compensation", "optical flow", "brightness constancy"],
       ["tensor, shape, broadcasting (B1 ch. 4, 8)", "convolution (B3 ch. 16)", "einsum (B1 ch. 8)",
        "entropy, bit (B1 ch. 23)", "low-rank approximation (B1 ch. 7)", "data augmentation (B3 ch. 13)"],
       ["s01_clip: lab.clips makes one 16-frame clip of a sliding square: its shape (F, C, H, W) and bytes",
        "s02_difference: frame-to-frame differences: the share of pixels that change between consecutive frames",
        "s03_shuffle: shuffle the frames: per-frame mean, variance and histogram unchanged; difference energy jumps",
        "s04_entropy: bits per pixel of a frame alone against a frame given the previous one (empirical entropy)",
        "s05_block_match: block matching with 4x4 blocks and a +-3 search: one motion vector per block",
        "s06_compensate: predict each frame from the last by moving its blocks; the prediction error",
        "s07_gop: a group of pictures: one intra-coded frame, then predicted frames; bytes against the raw clip",
        "s08_drift: predict every frame from predictions only: the error grows frame by frame",
        "s09_flow: dense optical flow by brightness constancy (Lucas-Kanade on 5x5 windows) against the true velocity",
        "s10_aperture: a long edge moving along itself: flow is undetermined there (the aperture problem, measured)",
        "s11_wagon_wheel: a rotating cross sampled at three frame rates: at the slowest it seems to turn backwards",
        "s12_occlusion: a disc passes behind a bar: block matching loses it, the true track does not",
        "s13_budget: tokens per clip at three patchings, against BASE's context: why video models compress first"],
       ["wrong: shuffled frames pass every per-frame statistic: a test of a video generator must look across frames",
        "wrong: open-loop prediction from predictions drifts away (the reason codecs send intra-coded frames)",
        "wrong: too low a frame rate makes a wheel turn backwards (aliasing in time; chapter 7 names it)"],
       "The cost of a second of video: from bytes per frame, temporal redundancy and a group-of-pictures schedule to "
       "the named result, the compression factor of our toy codec as a function of motion speed, and the speed at "
       "which block matching stops paying. Interview angles: why not treat video as a batch of images; why codecs "
       "insert keyframes; what optical flow assumes.",
       ["dated: frame rates of common video formats (film 24, broadcast 25/30/50/60) from a standards body or "
        "encyclopaedic source",
        "Inter-frame coding and motion compensation in standard codecs (H.264/AVC overview paper, Wiegand et al. "
        "2003), stated as mechanism with a ledger row",
        "Lucas and Kanade 1981 (image registration): as the method's record",
        "Horn and Schunck 1981 (brightness constancy): as the method's record"],
       figures=["chart: share of changed pixels per frame, original against shuffled",
                "schematic: block matching, a block, its search window and its motion vector",
                "chart: prediction error per frame, closed loop (from true frames) against open loop (from predictions)",
                "chart: estimated flow against true velocity, with the aperture region marked"],
       lab=["lab/clips.py (stint): make_clip, make_clips, tracks; used throughout Part I"],
       data=CLIPS),

    ch(2, "temporal-attention", "Temporal Attention", "lesson", 15,
       "Book 12's image denoiser, run frame by frame, draws 16 perfect squares in 16 unrelated places: each frame is a "
       "fine image and the clip is noise. One attention layer across time, initialised to do nothing, turns the same "
       "model into one that moves the square.",
       ["Frames denoised alone", "Attention across time", "Factorising space and time", "Inflating an image model",
        "What temporal attention costs", "Conditioning on a first frame"],
       ["temporal attention", "spatial attention", "factorised space-time attention", "video diffusion model",
        "model inflation"],
       ["attention, multi-head attention, self-attention (B3 ch. 19)", "transformer, encoder layer (B3 ch. 20)",
        "positional embedding, sinusoidal position embedding (B5 ch. 9)", "residual connection (B3 ch. 17)",
        "denoising diffusion, forward and reverse process, noise schedule, DDPM and DDIM samplers (B12 ch. 12, 14)",
        "classifier-free guidance (B12 ch. 21)", "U-Net, diffusion transformer (B12 ch. 20)",
        "fine-tuning, freezing (B3 ch. 21)", "video clip, frame, optical flow (ch. 1)"],
       ["s01_frames_alone: train Book 12's small denoiser on single frames of lab.clips; sample 16 frames: per-frame "
        "fine, positions unrelated (track error of the sampled square)",
        "s02_track_metric: the clip test: fit one constant velocity to the sampled square's centres; residual in pixels",
        "s03_time_axis: reshape (B, F, C, H, W) to (B*H*W, F, C): every pixel's history is a sequence",
        "s04_temporal_layer: one temporal attention block over F, with frame position embeddings",
        "s05_train_joint: denoiser = spatial blocks + temporal blocks; train on clips: the square now moves",
        "s06_zero_init: initialise the temporal block's output projection to zero: at step 0 the model equals the "
        "image model exactly (max difference printed)",
        "s07_inflate: start from the image denoiser of s01, freeze it, train only the temporal blocks: steps to a "
        "given track error against training from scratch",
        "s08_no_position: drop the frame position embedding: the model cannot tell earlier from later frames",
        "s09_cost: attention cost of joint (F*H*W)^2 against factorised F*(HW)^2 + HW*F^2, counted and timed",
        "s10_first_frame: condition on a given first frame (replace its noise with the clean frame): continuation",
        "s11_guidance: classifier-free guidance on the first-frame condition: track error and diversity at 3 weights",
        "s12_longer: sample 32 frames from a model trained on 16: where it breaks"],
       ["wrong: per-frame denoising gives sharp frames and incoherent motion; per-frame quality metrics cannot see it",
        "wrong: no frame position embedding: motion direction is a coin toss (attention is permutation equivariant)",
        "nolearn: temporal block initialised at random on a frozen image model: the first samples are worse than the "
        "image model's and training starts from a broken model"],
       "The price of time: from the counted cost of joint and factorised attention to the named result, the clip "
       "length and resolution at which factorised attention is ten times cheaper, and what our measured track error "
       "says it loses. Interview angles: how to turn an image model into a video model; why zero-initialise the new "
       "layer; what factorised attention cannot represent.",
       ["Ho et al. 2022, Video Diffusion Models (factorised space-time attention in a 3D U-Net, joint image-video "
        "training)", "Singer et al. 2022, Make-A-Video (inflating an image model): as stated in their paper",
        "dated: two or three public video generators and what their reports say about architecture; not reproduced"],
       papers=["Ho et al. 2022, Video Diffusion Models (arXiv:2204.03458)"],
       figures=["schematic: one factorised block: spatial attention within each frame, temporal attention across frames",
                "image strip: 8 sampled frames, per-frame model against temporal model",
                "chart: track error against training steps, inflated against from scratch",
                "chart: attention cost against clip length, joint against factorised (counted, log axes)"],
       lab=["lab/videogen.py: FrameDenoiser, TemporalBlock, FactorisedDenoiser (frozen at ch. 3's end)"],
       data=CLIPS + "; " + B12),

    ch(3, "spacetime-patches", "Spacetime Patches", "lesson", 16,
       "A 16-frame 32x32 clip is 16,384 pixel positions; cut into 4x4x4 tubelets it is 64 tokens, the length of a "
       "sentence for our language model. Compress it first with a small video autoencoder and it is 16 latent "
       "tokens. Which cut keeps the motion?",
       ["Patches in time", "A video transformer", "Joint against factorised attention", "Compressing a clip",
        "Diffusion in a video latent", "Many sizes in one model"],
       ["spacetime patch", "tubelet embedding", "video latent", "temporal compression factor", "joint space-time attention",
        "patch packing"],
       ["patch embedding (B12 ch. 20)", "vision transformer (ch. 20, forward pointer in a sentence; B3 ch. 25's masked "
        "autoencoder already cut images into patches)", "autoencoder, latent code, reconstruction loss (B3 ch. 23)",
        "variational autoencoder, ELBO, KL term (B12 ch. 3; B2 ch. 21)", "latent diffusion (B12 ch. 19)",
        "flow matching (B12 ch. 15)", "factorised space-time attention, temporal attention (ch. 2)",
        "padding mask (B3 ch. 19)"],
       ["s01_tubelets: cut a clip into (t, p, p) tubelets; count tokens for five tubelet shapes",
        "s02_embed: a linear tubelet embedding (equivalently a strided 3D convolution: checked equal)",
        "s03_transformer: a joint space-time transformer denoiser on tubelet tokens (flow matching objective)",
        "s04_joint_vs_factorised: the same budget, joint against ch. 2's factorised model: track error and time",
        "s05_autoencoder: a small 3D convolutional autoencoder, compression 4 in time and 4x4 in space",
        "s06_reconstruct: reconstruction error per frame, and of motion (track error of the reconstruction)",
        "s07_kl: add the KL term (Book 12's VAE pieces): the latent's scale before and after",
        "s08_latent_diffusion: diffuse in the video latent: samples decoded; time per sample against pixel space",
        "s09_time_too_coarse: temporal compression 8 on a fast object: the decoder blurs it into a streak",
        "s10_packing: clips of different lengths and sizes packed into one sequence with a mask",
        "s11_pack_leak: packing without the mask: one clip's tokens attend to another's (measured leak)",
        "s12_scale_down: what we cannot test: tokens of a minute at 720p, counted, against what we trained"],
       ["wrong: temporal compression too strong: fast motion becomes a streak, reconstruction loss barely moves",
        "wrong: packed sequences without a block mask: samples depend on their neighbours in the pack",
        "nolearn: latent without the KL term or normalisation: latent scale far from 1, the diffusion schedule "
        "mismatched, samples collapse"],
       "A latent budget: from tubelet sizes, compression factors and attention cost to the named result, the largest "
       "clip our laptop can sample in a minute at each compression, and the speed of motion each compression still "
       "keeps. Interview angles: what a tubelet is; why compress before diffusion; why pack sequences and what to mask.",
       ["Arnab et al. 2021, ViViT (tubelet embedding, factorised variants)", "Blattmann et al. 2023, Align your "
        "Latents (video latent diffusion)", "dated: a public technical report describing spacetime patches and "
        "variable sizes in a video generator (e.g. the Sora report, 2024), as its authors describe it; not reproduced",
        "Dehghani et al. 2023, Patch n' Pack (NaViT): packing images of many sizes"],
       papers=["Arnab et al. 2021, ViViT (arXiv:2103.15691)", "Blattmann et al. 2023, Align your Latents "
               "(arXiv:2304.08818)"],
       figures=["schematic: a clip cut into tubelets, tokens in a row",
                "chart: track error and sampling time, joint against factorised, at three clip lengths",
                "image strip: reconstructions at temporal compression 2, 4 and 8 for a fast disc",
                "schematic: packed sequence with its block-diagonal mask"],
       lab=["lab/videogen.py: tubelets, TubeletEmbed, SpacetimeDenoiser, VideoAutoencoder; frozen at this chapter's end"],
       data=CLIPS + "; " + B12),

    ch(4, "consistency-over-time", "Consistency Over Time", "lesson", 15,
       "Our 16-frame model, asked for 64 frames by extending its own output 8 frames at a time, keeps the square "
       "sharp to the end; by frame 40 it is a disc, and when it passes behind the bar it does not come back.",
       ["Flicker", "Extending a clip", "Objects that must survive", "Memory across windows", "Long clips by hierarchy",
        "What consistency costs"],
       ["flicker", "autoregressive extension", "rollout drift", "object permanence (in generated video)",
        "context frames", "keyframe-first generation"],
       ["video diffusion model, temporal attention (ch. 2)", "spacetime patch, video latent (ch. 3)",
        "teacher forcing (B3 ch. 19)", "exposure bias (B12 ch. 2)", "classifier-free guidance (B12 ch. 21)",
        "sampling temperature (B5 ch. 11)", "DDIM (B12 ch. 14)"],
       ["s01_flicker_metric: flicker as mean change of static background pixels between frames; on real clips 0",
        "s02_per_frame_noise: sample with fresh noise per frame from ch. 2's per-frame model: high flicker",
        "s03_shared_noise: the same per-frame model with noise shared across frames: flicker falls, motion freezes",
        "s04_extend: autoregressive extension: condition on the last 4 frames, generate 4 more, repeat to 64",
        "s05_drift: shape and colour of the object over the 64 frames: drift measured by a fixed classifier",
        "s06_noise_augment: train with noise on the context frames: drift slower (measured)",
        "s07_occluder: clips where an object goes behind a bar for k frames: does it come back, by k",
        "s08_short_window: context shorter than the occlusion: the object is forgotten (measured return rate)",
        "s09_keyframes: generate every 8th frame first, then fill in between: return rate and drift",
        "s10_cost: frames generated per second of compute for each scheme",
        "s11_guidance_drift: higher guidance weight: sharper frames, faster colour drift?"],
       ["wrong: independent noise per frame: each frame plausible, the clip flickers",
        "wrong: an object occluded longer than the context window never returns: the model has no memory of it",
        "nolearn: extension trained only on clean context: errors in its own frames compound (rollout drift)"],
       "Object permanence on a budget: from the return rate of occluded objects against context length and occlusion "
       "length to the named result, the shortest context that brings an object back after k frames, for flat and "
       "keyframe-first generation. Interview angles: why long videos drift; how to keep identity; what flicker is.",
       ["Harvey et al. 2022, Flexible Diffusion Modeling of Long Videos (conditioning on chosen frames, long clips)",
        "dated: public claims about clip lengths of current generators, from their reports; not reproduced"],
       papers=["Harvey et al. 2022, Flexible Diffusion Modeling of Long Videos (arXiv:2205.11495)"],
       figures=["chart: flicker per frame for three noise schemes",
                "chart: return rate of an occluded object against occlusion length, three context lengths",
                "image strip: 64-frame rollout, every 8th frame, flat against keyframe-first",
                "chart: drift (shape-classifier confidence) against frame index"],
       lab=["none new: lab.videogen, lab.clips"],
       data=CLIPS + "; " + B12),

    ch(5, "measuring-video-models", "Measuring Video Models", "lesson", 15,
       "A generator that outputs a single perfect frame 16 times scores better on our per-frame Frechet distance than "
       "ch. 2's model, whose squares move. A distance that cannot see motion ranks a photograph above a video.",
       ["Per-frame metrics", "Distances between sets of clips", "Measuring motion", "When metrics disagree",
        "Raters that watch", "A metric card"],
       ["per-frame metric", "Frechet video distance", "motion statistic",
        "temporal consistency score"],
       ["Frechet inception distance, feature extractor (of a metric) (B12 ch. 24)", "multivariate Gaussian, covariance matrix "
        "(B1 ch. 18)", "benchmark, saturation (B11 ch. 4)", "pairwise grading, model grader, grader biases (B11 ch. 7)",
        "simulated rater (B9 ch. 6)", "confidence interval, bootstrap (B1 ch. 21)", "modality gap (B11 ch. 14)",
        "flicker, object permanence (ch. 4)", "optical flow (ch. 1)"],
       ["s01_frame_fid: per-frame Frechet distance (lab.genmetrics.frechet_distance) with our own feature network (a small encoder trained on frames; "
        "not Inception, said so)",
        "s02_frozen_clip: the 16-copies generator: best per-frame score, no motion",
        "s03_fvd: a Frechet distance on clip features from a small spacetime encoder trained on lab.clips (our FVD, "
        "not the paper's I3D features)",
        "s04_motion: motion statistics from optical flow: speed histogram against the data's",
        "s05_rank: rank five generators (real, frozen, per-frame, ch. 2, ch. 3) under four metrics",
        "s06_disagree: rank correlation between metrics; which pairs disagree and why",
        "s07_sample_size: FVD's bias and spread against the number of clips (64 to 2,048)",
        "s08_features_matter: the same FVD with an untrained feature extractor: the ranking it gives",
        "s09_rater: a programmatic two-alternative rater with a motion rule and a sharpness rule: agreement with each "
        "metric",
        "s10_rater_noise: rater noise and the number of comparisons needed to separate two models",
        "s11_card: the metric card: what each number sees and what it cannot"],
       ["wrong: per-frame distance ranks a frozen clip above a moving one",
        "wrong: FVD on 64 clips: the bias exceeds the gap between two models",
        "wrong: an untrained feature extractor reorders the models (the features decide what the distance sees)"],
       "A metric you can defend: from five generators and four metrics to the named result, the smallest number of "
       "clips and of rater comparisons that separates ch. 2's model from ch. 3's at a stated confidence, and which "
       "metric's verdict survives. Interview angles: what FVD measures; why per-frame metrics fail; how to run a "
       "human study you can trust.",
       ["Unterthiner et al. 2018, Towards Accurate Generative Models of Video (FVD): as its record (no paper file in "
        "the outline; ledger row)", "Heusel et al. 2017 (FID) recalled through Book 12", "dated: one public video "
        "benchmark or leaderboard and its human-preference protocol; not reproduced"],
       figures=["chart: per-frame distance and FVD for the five generators", "chart: FVD mean and band against number "
                "of clips", "chart: speed histogram, data against three generators", "table-like chart: rank by metric"],
       lab=["none new"],
       data=CLIPS),

    ch(6, "project-tiny-clips-of-moving-shapes", "Project: Tiny Clips of Moving Shapes", "project", 20,
       "Build, from an empty file, a model that writes 16-frame clips of two shapes that move, bounce and pass behind "
       "a bar, conditioned on a short caption (``red square right, blue disc up''), on a laptop in under an hour of "
       "training, and measure what it cannot do.",
       ["The task and its acceptance test", "Data and captions", "The model", "Training run",
        "Acceptance, metric by metric", "A planted bug", "What the model cannot do"],
       [],
       ["everything of ch. 1-5", "classifier-free guidance (B12 ch. 21)", "text conditioning (B12 ch. 21)",
        "acceptance suite (B9 ch. 5)", "checkpoint, reproducible run (B6 ch. 13, 17)", "run log (B6 ch. 14)"],
       ["s01_spec: the acceptance test written first: track error, caption agreement (a program reads direction and "
        "colour), FVD band, flicker, return rate",
        "s02_data: lab.clips with captions; held-out caption combinations",
        "s03_model: latent spacetime denoiser with caption tokens by cross-attention (lab.videogen parts)",
        "s04_train: the cached training run (CLI first, about 30-45 min, one thread), loss curve",
        "s05_sample: 64 clips per held-out caption; acceptance table",
        "s06_guidance: guidance weight sweep: caption agreement against diversity",
        "s07_bug: planted bug: captions shuffled within the batch at training time: loss fine, agreement at chance",
        "s08_bug_test: the test that catches it before training (caption-swap sensitivity on a tiny model)",
        "s09_held_out: held-out combinations (a colour never seen moving up): composition measured",
        "s10_limits: what it cannot do: three objects, rotation, 32 frames, unseen shapes (each measured)"],
       ["wrong: captions misaligned with clips in the batch: the denoising loss is unaffected, conditioning is lost",
        "wrong: guidance too strong: caption agreement rises, motion diversity collapses"],
       "The acceptance sheet: every criterion of s01 with its value and band, and the named result, the held-out "
       "caption agreement of the model against the in-distribution agreement. Interview angles: how you would scale "
       "this to real video; what you would measure first.",
       ["GPU tier is not needed; state the laptop time of the cached run from MEASURED.txt"],
       figures=["image grid: one clip per held-out caption", "chart: training loss and acceptance metrics against steps",
                "chart: caption agreement and diversity against guidance weight",
                "schematic: the whole model, from caption and noise to frames"],
       lab=["none new: lab.videogen, lab.clips"],
       data=CLIPS + "; " + B12),
]

PART_AUDIO = [
    ch(7, "sound-as-data", "Sound as Data", "lesson", 15,
       "Two files hold the same 440 Hz tone. One was sampled at 16 kHz; the other at 800 Hz, and played back it is "
       "a 360 Hz tone, a note that was never there. Sound is a list of numbers, and every way of getting those "
       "numbers wrong can be heard.",
       ["A waveform is an array", "Sampling and the Nyquist frequency", "Aliasing, seen and heard",
        "Bit depth and quantisation noise", "Level, loudness and clipping", "Writing and reading WAV files"],
       ["waveform", "sample rate", "pulse-code modulation", "bit depth", "Nyquist frequency", "aliasing",
        "sampling theorem", "anti-aliasing filter", "signal-to-noise ratio (of a signal)", "decibel", "dBFS",
        "clipping (of a signal)", "resampling (of a signal)"],
       ["floating-point number, rounding error, overflow (B1 ch. 1)", "dtype (B3 ch. 2)", "convolution (B3 ch. 16)",
        "variance, standard deviation (B1 ch. 17)", "frame rate (ch. 1)"],
       ["s01_tone: a 440 Hz sine at 16 kHz for one second; lab.audio.write_wav; the printed file line",
        "s02_read_back: read it back: dtype int16, scale to float, maximum error of the round trip",
        "s03_undersample: sample the same tone at 800 Hz: the frequency the samples fit (360 Hz), by least squares",
        "s04_alias_sweep: a chirp from 0 to 8 kHz sampled at 8 kHz: the heard frequency folds back (printed table)",
        "s05_naive_resample: downsample 16 kHz to 8 kHz by dropping every other sample: energy above 4 kHz folds in",
        "s06_filter_first: low-pass first (scipy.signal FIR), then decimate: the folded energy in dB",
        "s07_bit_depth: requantise to 16, 8 and 4 bits: measured SNR against 6.02 b + 1.76 dB",
        "s08_dither: quiet tone at 8 bits with and without dither: harmonics against noise floor",
        "s09_level: RMS level in dBFS of three signals; a sine at full scale is -3.01 dBFS",
        "s10_clip: gain of +12 dB on a speech-like signal from lab.speech: share of clipped samples, harmonics",
        "s11_int_overflow: adding two int16 waveforms in int16: wrap-around, heard as clicks",
        "s12_speech_first_look: one generated utterance: its length in samples, level, and the phoneme boundaries"],
       ["wrong: decimating without a low-pass filter folds high frequencies into the band; no error is raised",
        "wrong: int16 addition overflows and wraps: loud clicks where the sum exceeds 32,767",
        "wrong: a gain that clips: peak at full scale for many samples, new harmonics"],
       "The budget of a sound file: from sample rate, bit depth and level to the named result, the lowest sample rate "
       "and bit depth that keep our synthetic speech's phonemes apart for ch. 12's recogniser (measured later, "
       "predicted here from bandwidth and SNR). Interview angles: what aliasing is and how to avoid it; why 16 kHz for "
       "speech; what dBFS means.",
       ["Shannon 1949, Communication in the presence of noise (sampling theorem): as the theorem's record",
        "The WAV/RIFF PCM format: a specification page for the header fields",
        "dated: common sample rates (telephony 8 kHz, wideband speech 16 kHz, CD 44.1 kHz, 48 kHz video) with a source"],
       figures=["chart: a tone sampled at 16 kHz and at 800 Hz, with the alias curve through the samples",
                "chart: heard frequency against true frequency for a fixed sample rate (the folding saw-tooth)",
                "chart: measured SNR against bit depth with the 6.02 dB per bit line",
                "chart: spectrum of the naive and the filtered downsampling"],
       lab=["lab/audio.py (stint): write_wav, read_wav, rms_dbfs, peak, resample; lab/speech.py (stint)"]),

    ch(8, "spectrograms-and-the-mel-scale", "Spectrograms and the Mel Scale", "lesson", 15,
       "A one-second utterance is 16,000 numbers in which no vowel can be seen. Cut it into 25 ms windows, take each "
       "window's spectrum, and the vowels appear as bands that move: the picture every speech model reads.",
       ["Frequencies in a window", "The discrete Fourier transform", "Windows and leakage", "The short-time Fourier "
        "transform", "Time against frequency", "The mel scale and log compression"],
       ["discrete Fourier transform", "fast Fourier transform", "frequency bin", "spectral leakage", "window function",
        "short-time Fourier transform", "hop length", "spectrogram", "time-frequency trade-off", "mel scale",
        "mel filterbank", "log-mel spectrogram", "formant"],
       ["matrix product, complex numbers as pairs (B1 ch. 3-4)", "orthogonal (B1 ch. 2)", "convolution (B3 ch. 16)",
        "sample rate, Nyquist frequency, aliasing, decibel (ch. 7)", "feature (B2 ch. 5)"],
       ["s01_dft_matrix: the DFT as a matrix product; matches numpy.fft.fft to 1e-12",
        "s02_bins: a tone between two bins: where its energy lands; bin spacing f_s / n",
        "s03_fft_time: DFT by matrix against FFT for n = 256 to 8,192: counted operations and laptop time",
        "s04_leakage: a tone with a rectangular window against a Hann window: side-lobe levels in dB",
        "s05_stft: frames of 400 samples, hop 160, Hann window: the STFT of an utterance; its shape",
        "s06_spectrogram: magnitude in dB; the formants of each vowel against lab.speech's true formants",
        "s07_tradeoff: two clicks 5 ms apart and two tones 20 Hz apart, three window lengths: which pair is resolved",
        "s08_mel_scale: mel of frequency; the filterbank of 40 triangles; each filter's centre and width",
        "s09_mel_spec: log-mel spectrogram (40 bands): bytes against the waveform and the linear spectrogram",
        "s10_log_floor: log without a floor: -inf on silent frames, NaN in training (and the fix)",
        "s11_against_torch: our STFT against torch.stft (center, window, normalisation conventions); the max error",
        "s12_what_is_lost: invert the mel filterbank by least squares: what the mel spectrogram throws away"],
       ["crashes/nolearn: log of a zero magnitude gives -inf; a model fed it diverges",
        "wrong: a window and hop that do not match the model's training convention (center padding off by one): "
        "every frame shifted, features still look right",
        "wrong: a rectangular window smears a quiet tone under a loud one (leakage)"],
       "Seeing speech: from window length, hop and mel bands to the named result, the window that best separates "
       "lab.speech's vowels by a nearest-centroid rule on mel frames, with its time resolution. Interview angles: what "
       "an STFT is; why log-mel; the time-frequency trade-off.",
       ["Cooley and Tukey 1965 (FFT): as its record", "Stevens, Volkmann and Newman 1937 (mel scale): as its record; "
        "the formula 2595 log10(1 + f/700) from a source that uses it (O'Shaughnessy 1987 or a library's docs)",
        "Harris 1978 (windows): side-lobe level of the Hann window", "torch.stft documentation (center, normalized, "
        "window), version-specific: dated"],
       figures=["chart: the spectrum of one window, rectangular against Hann (dB)",
                "spectrogram image: one utterance, linear and log-mel, phoneme boundaries marked",
                "chart: the 40 mel filters over frequency",
                "chart: resolution of clicks and tones against window length"],
       lab=["lab/audio.py (stint): stft, istft, mel_filterbank, log_mel, hz_to_mel, mel_to_hz"]),

    ch(9, "phase", "Phase", "lesson", 15,
       "Take an utterance's spectrogram, keep every magnitude, and give each bin a random phase: the voice comes back "
       "rough and buzzing, with every formant in place. Half of what the STFT holds is phase, and a model that "
       "predicts magnitudes must find it again.",
       ["What phase is", "Throwing it away", "Overlap-add and perfect reconstruction", "Griffin--Lim",
        "Consistent spectrograms", "Why phase is hard to predict"],
       ["phase (of a frequency bin)", "magnitude spectrogram", "overlap-add", "perfect reconstruction",
        "phase reconstruction", "Griffin--Lim algorithm", "consistent spectrogram", "spectral convergence"],
       ["discrete Fourier transform, short-time Fourier transform, window function, hop length (ch. 8)",
        "projection (B1 ch. 5)", "signal-to-noise ratio (ch. 7)", "least squares (B1 ch. 5)"],
       ["s01_phase_of_tone: a tone's STFT bin: magnitude steady, phase advancing by 2 pi f R / f_s each frame",
        "s02_istft: overlap-add inversion: reconstruction error with Hann at hop 160 (below 1e-6)",
        "s03_bad_hop: Hann with a hop that breaks the overlap-add condition: amplitude ripple, measured",
        "s04_random_phase: magnitudes with random phase: SNR of the result, and the WAV for listening",
        "s05_zero_phase: magnitudes with zero phase: a click train at the frame rate",
        "s06_inconsistent: the STFT of the random-phase signal is not the spectrogram we gave it: distance printed",
        "s07_griffin_lim: Griffin-Lim, 100 iterations: spectral convergence per iteration",
        "s08_gl_listen: after 10, 50 and 200 iterations: SNR against the true waveform (low) and spectral convergence "
        "(good): why the waveform need not match",
        "s09_gl_sign: the global sign and time shift that leave magnitudes unchanged: why SNR is the wrong test",
        "s10_from_mel: Griffin-Lim from a log-mel spectrogram (pseudo-inverse first): the cost of the mel step",
        "s11_fast_gl: the momentum variant: iterations to a given spectral convergence",
        "s12_phase_regression: train a tiny network to predict phase from magnitude: why the loss does not fall "
        "(phase wraps, and many phases fit)"],
       ["wrong: random phase keeps every magnitude and ruins the voice (heard, and in the STFT distance)",
        "wrong: a hop that breaks the overlap-add condition gives an amplitude ripple at the frame rate",
        "nolearn: a network trained with squared error on raw phase angles does not learn (wrap-around at 2 pi)"],
       "How much phase is worth: from random phase, Griffin-Lim and the true phase to the named result, the "
       "spectral convergence and the vowel-classifier accuracy after Griffin-Lim against iterations, and the number "
       "of iterations at which more stop helping. Interview angles: why spectrogram inversion is ill-posed; how "
       "Griffin-Lim works; why vocoders exist.",
       ["Griffin and Lim 1984, Signal estimation from modified short-time Fourier transform (IEEE TASSP; may be "
        "paywalled: if no legitimate copy, 'not read', its record, agreeing secondary accounts and our reproduction)",
        "Perraudin, Balazs and Sondergaard 2013, A fast Griffin-Lim algorithm (open copy): the momentum variant",
        "Allen and Rabiner 1977 or a textbook record for the overlap-add condition"],
       papers=["Griffin and Lim 1984, Signal estimation from modified short-time Fourier transform"],
       figures=["chart: phase of one bin over frames, true against random",
                "chart: spectral convergence against Griffin-Lim iterations, plain and fast",
                "chart: sum of squared windows for hops that meet and break the overlap-add condition",
                "spectrogram image: true, random-phase and Griffin-Lim reconstructions"],
       lab=["lab/audio.py (stint): griffin_lim, spectral_convergence"]),

    ch(10, "neural-vocoders", "Neural Vocoders", "lesson", 16,
       "Griffin-Lim needs 100 passes and still buzzes. A network of 70 thousand parameters, trained for a few minutes "
       "on our generated speech, turns a mel spectrogram into a waveform in one pass, and the buzz is gone, unless "
       "its discriminator wins too early.",
       ["What a vocoder does", "Sample by sample: WaveNet", "Mu-law and a softmax over amplitudes",
        "All samples at once: upsampling generators", "Losses on spectra", "Adversarial vocoders"],
       ["vocoder", "neural vocoder", "autoregressive waveform model", "causal convolution", "mu-law companding",
        "upsampling generator", "multi-resolution STFT loss", "GAN vocoder", "multi-period discriminator"],
       ["dilation, receptive field, convolution (B3 ch. 16)", "residual block (B3 ch. 17)",
        "softmax, cross-entropy (B2 ch. 7; B1 ch. 23)", "generative adversarial network, discriminator, generator "
        "(B12 ch. 7)", "feature-matching loss (B12 ch. 8)", "Wasserstein loss, gradient penalty (B12 ch. 8, recalled only if used)",
        "autoregressive model (B5 ch. 23)", "transposed convolution (B12 ch. 7)",
        "log-mel spectrogram, STFT (ch. 8)", "Griffin--Lim algorithm, phase (ch. 9)"],
       ["s01_receptive: dilated causal convolutions 1, 2, 4, ..., 512: the receptive field counted (1,024 samples)",
        "s02_causal_check: the causality test of Book 5 ch. 7, applied to a convolution stack",
        "s03_mulaw: mu-law encoding to 256 levels: SNR against linear 8-bit (ch. 7)",
        "s04_tiny_wavenet: a small WaveNet conditioned on mel, trained 2,000 steps on lab.speech",
        "s05_ar_cost: generating one second sample by sample: laptop time (about a factor slower than real time)",
        "s06_upsampler: a transposed-convolution generator mel -> wave in one pass, L1 on the waveform: muffled",
        "s07_stft_loss: replace the waveform loss by the multi-resolution STFT loss: spectral convergence and listening",
        "s08_checkerboard: transposed convolutions with kernel not a multiple of the stride: a tone at the frame rate",
        "s09_discriminator: add a multi-period discriminator and feature matching: the buzz goes",
        "s10_d_wins: discriminator learning rate 10x: generator loss climbs, output collapses to noise",
        "s11_compare: Griffin-Lim, WaveNet, STFT-loss generator, GAN vocoder: spectral convergence, mel error, a "
        "vowel classifier on the output, real-time factor",
        "s12_unseen_speaker: the GAN vocoder on a speaker held out of training"],
       ["wrong: waveform L1 alone gives a muffled, phase-averaged output (the one-to-many problem in miniature)",
        "wrong: transposed-convolution checkerboard: a periodic artefact at the hop frequency",
        "nolearn: discriminator too strong: generator gradients vanish, output becomes noise"],
       "A vocoder's report card: from four vocoders and five measures to the named result, the real-time factor and "
       "mel error of each on our laptop, and which one a real-time voice system (ch. 17) can afford. Interview "
       "angles: why not predict raw samples with a softmax; why spectral losses; what a discriminator adds.",
       ["van den Oord et al. 2016, WaveNet", "Kumar et al. 2019, MelGAN", "Kong et al. 2020, HiFi-GAN",
        "Yamamoto et al. 2020, Parallel WaveGAN (multi-resolution STFT loss)", "ITU-T G.711 (mu-law) as the "
        "companding record", "Odena et al. 2016 (checkerboard artefacts, Distill)"],
       papers=["van den Oord et al. 2016, WaveNet (arXiv:1609.03499)", "Kumar et al. 2019, MelGAN (arXiv:1910.06711)",
               "Kong et al. 2020, HiFi-GAN (arXiv:2010.05646)"],
       figures=["schematic: a stack of dilated causal convolutions and its receptive field",
                "spectrogram image: target, WaveNet, STFT-loss generator, GAN vocoder",
                "chart: spectral convergence against training steps, three losses",
                "chart: real-time factor of the four vocoders (laptop, log axis)"],
       lab=["lab/vocoder.py: Generator, PeriodDiscriminator, stft_loss, feature_matching, train_vocoder (cached), "
            "vocoder(name) -> (model, report); frozen at ch. 11's end"]),

    ch(11, "project-a-small-vocoder", "Project: A Small Vocoder", "project", 20,
       "Train a GAN vocoder from an empty file on six synthetic speakers, reach an acceptance bar written before the "
       "run, and find out what it does on a seventh speaker, on a whisper and on a tone it never heard.",
       ["The acceptance bar", "Data and features", "Generator and discriminators", "The cached run", "Acceptance",
        "A planted bug", "What the vocoder cannot do", "The GPU tier"],
       [],
       ["everything of ch. 7-10", "acceptance suite (B9 ch. 5)", "checkpoint, reproducible run (B6 ch. 13, 17)",
        "real-time factor (B10 ch. 21)", "golden set (B11 ch. 9)"],
       ["s01_spec: acceptance bar: mel error, spectral convergence, vowel-classifier accuracy on outputs, real-time "
        "factor below 0.5 on one thread",
        "s02_data: lab.speech training set: six speakers, 30 minutes generated; held-out utterances and speaker",
        "s03_model: lab.vocoder parts assembled; parameter counts",
        "s04_run: the cached run (CLI first, about 20-40 min), losses logged every 100 steps",
        "s05_accept: acceptance table on held-out utterances",
        "s06_bug: planted bug: mel computed at training with one hop and at inference with another: every number "
        "fine on the training pipeline, output time-stretched at inference",
        "s07_bug_test: a round-trip test (wave -> mel -> vocoder -> mel) that catches it",
        "s08_ood: a held-out speaker, a whispered utterance (no voicing), a pure tone sweep: what breaks",
        "s09_real_row: if the user approves a single-speaker licensed dataset: the same run on 20 minutes of it, "
        "else the row says 'not run: no approved real speech' and a dated box cites the published HiFi-GAN results",
        "s10_gpu_tier: the GPU-tier version stated as configuration and estimated cost only (not run)"],
       ["wrong: train and inference feature conventions differ (hop, centre, log floor): the vocoder is fine, the "
        "pipeline is wrong",
        "wrong: a vocoder trained on voiced synthetic speech turns a whisper into buzz (it has learned the source)"],
       "The acceptance sheet and the named result, the held-out-speaker mel error as a ratio of the in-distribution "
       "error. Interview angles: what you would change for real speech; how you would test a vocoder in production.",
       ["dated: published quality and speed of HiFi-GAN variants (MOS, real-time factors on GPU), from the paper; "
        "not reproduced", "Licence and contents of the approved dataset, if any"],
       figures=["chart: generator and discriminator losses against steps", "spectrogram image: target and output for "
                "a held-out speaker", "chart: acceptance measures, in-distribution against out-of-distribution",
                "schematic: the pipeline from text-free mel to WAV, where the bug hides"],
       lab=["lab/vocoder.py frozen here; LAB_INTERFACE.md entry"]),
]

PART_SPEECH = [
    ch(12, "speech-recognition-with-ctc", "Speech Recognition with CTC", "lesson", 16,
       "We know where every phoneme of our generated speech starts and ends, but a real transcript gives only the "
       "words. A recogniser trained with a loss that sums over every alignment learns the boundaries by itself, and "
       "then prints the right letters at the right times in spikes, with blanks in between.",
       ["Frames and letters", "Every alignment at once", "The CTC loss by dynamic programming", "Decoding: greedy and "
        "beam", "Counting errors", "Where the spikes sit"],
       ["connectionist temporal classification", "blank symbol", "CTC alignment", "collapse function", "CTC loss",
        "best-path decoding", "prefix beam search", "edit distance", "word error rate", "character error rate",
        "forced alignment"],
       ["forward algorithm, forward-backward algorithm, Viterbi algorithm, hidden Markov model (B2 ch. 22)",
        "log-sum-exp (B1 ch. 22)", "gated recurrent unit (B3 ch. 18)", "convolution (B3 ch. 16)",
        "log-mel spectrogram (ch. 8)", "language model, n-gram (B5 ch. 1)", "token F1 (B11 ch. 3)"],
       ["s01_task: lab.speech utterances, their spellings, frames at 100 per second: frames per letter",
        "s02_alignments: count the CTC alignments of a short word onto 20 frames (printed with a few drawn)",
        "s03_forward: the CTC forward recursion in log space, our code against torch.nn.functional.ctc_loss",
        "s04_model: a small convolution + GRU acoustic model; train with CTC on 2,000 utterances",
        "s05_greedy: best-path decoding: transcripts and the collapse function at work",
        "s06_edit_distance: edit distance by dynamic programming; CER and WER on held-out utterances",
        "s07_spikes: posteriors over time: letters as spikes, blanks between; spike times against true boundaries",
        "s08_forced: forced alignment (Viterbi over CTC paths): boundary error in ms against lab.speech's truth",
        "s09_beam: prefix beam search with a character bigram model of the invented language: WER change",
        "s10_too_short: input shorter than its label after subsampling: loss inf (the zero_infinity trap)",
        "s11_no_blank_repeat: decoding that removes repeats after blanks are dropped: 'aa' becomes 'a' (wrong)",
        "s12_speakers: WER per synthetic speaker, held-out speaker included"],
       ["crashes/nolearn: an output sequence shorter than the target makes the CTC loss infinite; with "
        "zero_infinity it is silently zeroed and those utterances never train",
        "wrong: collapsing in the wrong order (drop blanks, then merge repeats) deletes real double letters",
        "wrong: WER computed without normalising case and spacing reports errors the model did not make"],
       "Errors you can count: from posteriors, greedy and beam decoding to the named result, the WER of our model on "
       "held-out speech by speaker, with an interval, and the forced-alignment boundary error. Interview angles: "
       "derive the CTC recursion; why the blank; what WER hides.",
       ["Graves et al. 2006, Connectionist temporal classification (author copy)", "Levenshtein 1966 (edit distance) "
        "as its record", "torch.nn.functional.ctc_loss documentation (blank index, zero_infinity, input lengths): dated",
        "Hannun 2017 'Sequence Modeling with CTC' (Distill) for prefix beam search: as an explanatory source"],
       papers=["Graves et al. 2006, Connectionist Temporal Classification"],
       figures=["schematic: the CTC lattice of a short word over frames, with two alignments drawn",
                "chart: letter posteriors over time for one utterance, true boundaries marked",
                "chart: WER by speaker with intervals", "chart: forced-alignment boundary error histogram"],
       lab=["lab/asr.py: CTCModel, ctc_greedy, prefix_beam, edit_distance, wer, cer, forced_align, train_ctc (cached), "
            "asr(name); frozen at ch. 13's end"]),

    ch(13, "transformer-speech-recognition", "Transformer Speech Recognition", "lesson", 15,
       "Our CTC model writes 'kasu' for 'kasi' when the last vowel is quiet: each frame decides alone. An "
       "encoder-decoder that writes one letter at a time, reading all the audio and everything it has written, fixes "
       "that, and then, on a clip of silence with noise, writes a fluent word that was never said.",
       ["Listen, attend and spell", "A transformer encoder for audio", "Subsampling the frames", "Augmenting "
        "spectrograms", "Noise and robustness", "Timestamps", "Hallucinated transcripts"],
       ["convolutional subsampling", "SpecAugment", "timestamp token", "noise augmentation", "voice activity detection"],
       ["encoder-decoder model, teacher forcing, cross-attention, attention (B3 ch. 19)", "transformer (B3 ch. 20)",
        "hallucination (B5 ch. 27, recalled for transcripts)", "prefix beam search (ch. 12)",
        "special token (B5 ch. 24)", "data augmentation (B3 ch. 13)", "CTC loss, WER, forced alignment (ch. 12)",
        "signal-to-noise ratio (ch. 7)", "encoder cache, real-time factor (B10 ch. 21)"],
       ["s01_frames_to_tokens: 100 frames per second against letters: convolutional subsampling by 4",
        "s02_encoder: a 4-block transformer encoder over subsampled log-mel frames",
        "s03_decoder: a letter decoder with cross-attention; teacher-forced training",
        "s04_greedy_ar: autoregressive decoding; WER against ch. 12's CTC model on the same test set",
        "s05_attention_map: cross-attention weights: a near-monotonic alignment, compared with forced alignment",
        "s06_specaugment: time and frequency masks: WER with and without, on held-out speakers",
        "s07_noise: test at SNR 20, 10, 0 dB: WER for clean-trained and noise-augmented models",
        "s08_silence: noise-only clips: the encoder-decoder writes words; the CTC model writes nothing",
        "s09_vad: an energy-based voice activity detector in front: hallucinations on noise-only clips",
        "s10_timestamps: timestamp tokens every 0.2 s in the target: predicted word times against truth",
        "s11_ctc_joint: an auxiliary CTC head on the encoder: WER and alignment",
        "s12_long_input: an utterance three times the training length: the decoder loses its place"],
       ["wrong: on silence or noise the attention decoder writes a fluent transcript of nothing",
        "wrong: inputs longer than training: attention drifts, words repeat or vanish",
        "wrong: SpecAugment masks applied at test time too: WER rises for no reason"],
       "Robust enough? From WER against SNR for four models to the named result, the SNR at which each model's WER "
       "doubles, and the hallucination rate on noise with and without the detector. Interview angles: CTC against "
       "attention; why augment spectrograms; how to stop a recogniser inventing words.",
       ["Chan et al. 2016, Listen, Attend and Spell", "Radford et al. 2022, Whisper (robustness, timestamps, "
        "hallucination as described)", "Park et al. 2019, SpecAugment", "Watanabe et al. 2017 (hybrid CTC/attention)",
        "dated: Whisper's model sizes and reported WER on a named benchmark; not reproduced"],
       papers=["Chan et al. 2016, Listen, Attend and Spell (arXiv:1508.01211)",
               "Radford et al. 2022, Robust Speech Recognition via Large-Scale Weak Supervision (arXiv:2212.04356)"],
       figures=["chart: WER against SNR for four models", "heatmap: cross-attention weights over one utterance with "
                "forced-alignment boundaries", "chart: hallucination rate on noise-only clips, with and without VAD",
                "schematic: encoder-decoder recogniser with CTC head"],
       lab=["lab/asr.py: Seq2SeqASR, train_seq2seq (cached); frozen at this chapter's end"]),

    ch(14, "text-to-speech-tacotron-and-fastspeech", "Text-to-Speech: Tacotron and FastSpeech", "lesson", 16,
       "An attention-based acoustic model reads 'kanimo' and says 'kanimonimonimo': it lost its place in the text and "
       "never found the end. A model told how long each sound lasts cannot lose its place, and its voice comes out "
       "flat and blurred instead.",
       ["From text to mel", "Spelling to sounds", "Attention-based acoustic models", "When attention fails",
        "Durations instead of attention", "Pitch and energy", "Why the output is blurred"],
       ["text-to-speech", "acoustic model", "grapheme-to-phoneme conversion", "location-sensitive attention",
        "stop flag", "duration predictor", "length regulator", "variance adaptor",
        "one-to-many problem", "oversmoothing"],
       ["encoder-decoder model, teacher forcing, attention, cross-attention (B3 ch. 19)", "transformer (B3 ch. 20)",
        "non-autoregressive decoder (B5 ch. 23)", "forced alignment (ch. 12)", "exposure bias (B12 ch. 2)",
        "log-mel spectrogram (ch. 8)", "vocoder (ch. 10)", "regression, mean squared error (B2 ch. 6)"],
       ["s01_spelling: lab.speech's spelling rules: a rule-based grapheme-to-phoneme converter; accuracy on words",
        "s02_learned_g2p: a tiny seq2seq G2P trained on the lexicon: errors on held-out words against the rules",
        "s03_tacotron: an encoder over phonemes, an autoregressive mel decoder with location-sensitive attention, "
        "a stop flag; teacher-forced training",
        "s04_alignment: attention weights during training: the diagonal appears at step N (or not)",
        "s05_free_running: synthesis without teacher forcing: stop errors, skipped and repeated phonemes counted by "
        "ch. 12's recogniser",
        "s06_no_location: content-only attention: failures counted on long sentences",
        "s07_durations: durations from forced alignment (ch. 12) against lab.speech's truth",
        "s08_fastspeech: phoneme encoder, duration predictor, length regulator, parallel mel decoder",
        "s09_no_failures: the same failure counts: zero skips by construction; WER of the recogniser on outputs",
        "s10_blur: per-band variance of predicted mels against real: oversmoothing measured",
        "s11_variance: pitch and energy predictors (variance adaptor): variance and the vocoder's output",
        "s12_speed: change durations by 0.8 and 1.25: speaking rate control; real-time factors of both models"],
       ["wrong: attention skips or repeats and the stop flag never fires: 'kanimonimonimo'",
        "wrong: L2 regression of mel frames averages the possible renderings: flat, blurred speech (one-to-many)",
        "nolearn: attention never becomes diagonal when the decoder sees the previous true frame (teacher forcing "
        "makes the decoder ignore the text)"],
       "Attention against durations: from failure counts, WER of the recogniser on synthesised speech and measured "
       "oversmoothing to the named result, the sentence length at which attention-based synthesis starts to fail on "
       "our data, against the duration model's oversmoothing at every length. Interview angles: why Tacotron "
       "fails on long inputs; what FastSpeech needs that Tacotron does not; why TTS outputs are blurred.",
       ["Wang et al. 2017, Tacotron; Shen et al. 2018, Tacotron 2 (location-sensitive attention, stop token)",
        "Chorowski et al. 2015 (location-sensitive attention)", "Ren et al. 2019, FastSpeech; Ren et al. 2020, "
        "FastSpeech 2 (variance adaptor)", "Bengio et al. 2015, scheduled sampling (exposure bias, if cited)"],
       papers=["Shen et al. 2018, Natural TTS synthesis by conditioning WaveNet on mel spectrogram predictions "
               "(Tacotron 2, arXiv:1712.05884)", "Ren et al. 2019, FastSpeech (arXiv:1905.09263)"],
       figures=["heatmap: attention alignment at three training steps", "chart: skip and repeat counts against "
                "sentence length, both models", "spectrogram image: real, Tacotron-style, FastSpeech-style outputs",
                "chart: per-band variance, predicted against real (oversmoothing)"],
       lab=["lab/tts.py: g2p, AttentionTTS, DurationTTS, length_regulate, train_tts (cached), tts(name); frozen at "
            "ch. 15's end (ch. 19 adds nothing to it but calls it)"]),

    ch(15, "text-to-speech-vits-and-diffusion", "Text-to-Speech: VITS and Diffusion", "lesson", 16,
       "The duration model's mels are blurred because it predicts the average of every way to say a sentence. Make "
       "the decoder a generative model, with diffusion in a mel space or with a VAE trained end to end through the "
       "vocoder, and the per-band variance comes back, at a price in steps or in stability.",
       ["Generating instead of averaging", "A diffusion decoder for mels", "Steps against quality",
        "End to end: one model from text to wave", "Learning alignment without a recogniser", "Choosing a design"],
       ["diffusion acoustic model", "end-to-end text-to-speech", "monotonic alignment search", "prior encoder "
        "(in VITS)"],
       ["denoising diffusion, DDPM, DDIM, noise schedule (B12 ch. 12, 14)", "flow matching (B12 ch. 15)",
        "variational autoencoder, ELBO, KL term, posterior collapse (B12 ch. 3; B2 ch. 21)",
        "normalising flow (B12 ch. 5)", "GAN vocoder, multi-period discriminator (ch. 10)", "one-to-many problem, "
        "oversmoothing, duration predictor (ch. 14)", "Viterbi algorithm (B2 ch. 22)", "forced alignment (ch. 12)"],
       ["s01_condition: the duration model's output as the condition of a mel denoiser (Book 12's core)",
        "s02_train: train the diffusion decoder (cached); loss curve",
        "s03_variance_back: per-band variance of generated mels against real and against ch. 14",
        "s04_steps: DDIM steps 4, 10, 25, 100: mel error, variance, WER of the recogniser, time",
        "s05_flow_matching: the same decoder trained by flow matching: steps for the same quality",
        "s06_temperature: prior noise scale 0, 0.5, 1: variety against intelligibility",
        "s07_mas: monotonic alignment search by dynamic programming on a toy cost matrix, against Viterbi",
        "s08_end_to_end: a small VITS-like model: text encoder, posterior encoder, MAS, decoder = ch. 10's GAN "
        "generator; training is cached",
        "s09_collapse: KL weight too high: the posterior ignores the audio, output collapses to one voice per phoneme",
        "s10_compare: ch. 14 + vocoder, diffusion + vocoder, end to end: WER, variance, real-time factor, training time"],
       ["wrong: zero sampling temperature returns the blur of ch. 14 (generation without noise is regression)",
        "nolearn: KL term too heavy: posterior collapse, the latent carries nothing",
        "wrong: four diffusion steps sound fine to the recogniser and lose all the variance gained"],
       "The design table: from four designs and five measures to the named result, the cheapest design (in real-time "
       "factor) that matches the real data's per-band variance within 10 percent with WER no worse than ch. 14's. "
       "Interview angles: why diffusion helps TTS; what MAS does; end-to-end against two-stage.",
       ["Kim et al. 2021, VITS", "Popov et al. 2021, Grad-TTS", "Kim et al. 2020, Glow-TTS (monotonic alignment "
        "search)", "dated: public claims about current TTS systems' architectures, from their reports; not reproduced"],
       papers=["Kim et al. 2021, VITS (arXiv:2106.06103)", "Popov et al. 2021, Grad-TTS (arXiv:2105.06337)"],
       figures=["chart: per-band variance, real against three models", "chart: mel error and WER against diffusion "
                "steps", "chart: MAS path on a cost matrix", "schematic: VITS-like model, training and inference paths"],
       lab=["lab/tts.py: DiffusionDecoder, mas, SmallVITS added before the freeze"],
       data=SPEECH + "; " + B12),

    ch(16, "voice-conversion", "Voice Conversion", "lesson", 15,
       "Speaker 2 says 'tamesu'; we want speaker 5 to say it, with speaker 2's timing. An autoencoder with a narrow "
       "enough bottleneck keeps what was said and drops who said it, and with a bottleneck too wide it simply copies "
       "speaker 2. Only synthetic, consenting voices are used here, and the chapter says why.",
       ["What changes and what stays", "Speaker embeddings", "Content without speaker", "The bottleneck decides",
        "Measuring a conversion", "Consent comes first"],
       ["voice conversion", "speaker embedding", "speaker verification", "equal error rate", "content "
        "representation", "speaker disentanglement"],
       ["autoencoder, bottleneck, latent code (B3 ch. 23)", "contrastive learning, InfoNCE (B3 ch. 24)",
        "cosine similarity (B1 ch. 2)", "ROC curve (B2 ch. 9)", "vocoder (ch. 10-11)", "CTC model, WER (ch. 12)",
        "linear probe (B3 ch. 24)", "consent record (ch. 27, forward pointer)"],
       ["s01_speakers: lab.speech's six synthetic speakers: pitch and formant scale, printed",
        "s02_embed: a speaker encoder trained contrastively on utterances: embeddings by speaker",
        "s03_verify: speaker verification by cosine score: EER on held-out utterances",
        "s04_autoencoder: content encoder with a bottleneck + speaker embedding -> mel decoder (AutoVC-style)",
        "s05_convert: convert 2 -> 5: speaker score against 5 and against 2, WER of the content",
        "s06_wide: bottleneck 4x wider: speaker leaks through (score against 2 stays high)",
        "s07_narrow: bottleneck 4x narrower: content lost (WER rises)",
        "s08_probe: a linear probe for speaker identity on the bottleneck: leakage measured directly",
        "s09_sweep: bottleneck width sweep: speaker similarity and WER, the trade-off curve",
        "s10_unseen: convert to a speaker seen only through 10 seconds (one embedding): how close",
        "s11_consent: the consent check every step runs: a registry of synthetic speakers, refusing an unregistered "
        "target"],
       ["wrong: a wide bottleneck converts nothing: the output is the source speaker with the target's pitch only",
        "wrong: a narrow bottleneck loses content: the right voice says the wrong word",
        "wrong: judging conversion by the speaker score alone rewards a model that ignores the content"],
       "The bottleneck curve: from widths, speaker similarity and WER to the named result, the width that maximises "
       "the product of target similarity and intelligibility, and its leakage by probe. Interview angles: how to "
       "disentangle speaker from content; how to evaluate VC; what consent means for a VC product.",
       ["Qian et al. 2019, AutoVC", "Wan et al. 2018, Generalized end-to-end loss for speaker verification",
        "dated: a public voice-cloning provider's consent or verification policy (as written, dated), and one "
        "regulator statement on voice cloning; facts only, no advice"],
       papers=["Qian et al. 2019, AutoVC (arXiv:1905.05879)"],
       figures=["chart: speaker embeddings projected to 2D (PCA), six speakers", "chart: speaker similarity and WER "
                "against bottleneck width", "chart: ROC of speaker verification", "schematic: content encoder, speaker "
                "encoder, decoder"],
       lab=["none new: lab.speech, lab.vocoder, lab.asr"]),

    ch(17, "real-time-voice", "Real-Time Voice", "lesson", 15,
       "Our recogniser, our assistant and our synthesiser chained in a loop answer a spoken question in 2.3 seconds, "
       "and the user has already started talking again. Streaming each stage, detecting the end of a turn and "
       "letting the user interrupt cut the delay below a second on the same laptop.",
       ["The latency budget of a turn", "Streaming each stage", "Knowing when the user has finished", "Interruption",
        "Full duplex", "What the budget allows"],
       ["latency budget (of a voice turn)", "end-of-turn detection", "barge-in", "half-duplex", "full-duplex",
        "streaming recognition", "streaming synthesis"],
       ["frame deadline, real-time factor, jitter buffer, encoder cache (B10 ch. 21)", "time to first token, "
        "inter-token latency (B10 ch. 1)", "tail latency (B8)", "voice activity detection (ch. 13)",
        "CTC model (ch. 12)", "duration-based TTS (ch. 14)", "vocoder (ch. 10)", "assistant (B9 ch. 5)",
        "SLO (B10)"],
       ["s01_cascade: ASR -> ASSISTANT -> TTS -> vocoder on one generated question: per-stage time (laptop)",
        "s02_budget: the budget table: end of speech to first audio, stage by stage",
        "s03_streaming_asr: CTC on chunks of 160 ms with left context: WER against full-utterance, latency",
        "s04_chunk_sweep: chunk 80 to 640 ms: WER and latency",
        "s05_endpoint: silence-based end-of-turn after 200, 500, 800 ms: early cut-offs and delay (generated turns "
        "with pauses)",
        "s06_streaming_tts: synthesise the first word while the assistant writes the rest: time to first audio",
        "s07_vocoder_chunks: vocoder on chunks with overlap: clicks at chunk joins without the overlap",
        "s08_barge_in: user speech detected while the system speaks: stop within one frame; measured stop latency",
        "s09_echo: the system hears itself: false barge-ins without echo removal (simulated room)",
        "s10_full_duplex: a two-stream simulator: user and system channels at once, overlap and back-channel counts",
        "s11_tail: 200 simulated turns: median and 95th percentile of response delay, cascade against streaming"],
       ["wrong: vocoder chunks without overlap: clicks at every joint",
        "wrong: an end-of-turn threshold tuned on fluent speech cuts off users who pause",
        "wrong: the system hears its own voice and interrupts itself (no echo handling)"],
       "A second or less: from the budget table, chunk sizes and endpointing to the named result, the 95th "
       "percentile response delay of the streaming pipeline and which stage dominates it. Interview angles: design a "
       "voice assistant's latency budget; how to handle interruption; cascade against full-duplex models.",
       ["Defossez et al. 2024, Moshi (full-duplex speech-text model): as its paper describes it",
        "dated: published conversational latency figures (human turn gaps, e.g. Stivers et al. 2009) and a voice "
        "product's stated latency; not reproduced", "ITU-T G.114 (one-way delay recommendation): as its record"],
       papers=["Defossez et al. 2024, Moshi (arXiv:2410.00037)"],
       figures=["schematic: the cascade with each stage's latency on a timeline, cascade against streaming",
                "chart: WER and latency against chunk size", "chart: response-delay distribution, two pipelines",
                "schematic: full-duplex channels with overlap and barge-in"],
       lab=["none new: lab.asr, lab.tts, lab.vocoder, lab.assistant"]),

    ch(18, "music-generation", "Music Generation", "lesson", 15,
       "A transformer trained on note events from a generated grammar of melodies writes tunes that stay in key and "
       "end on the tonic. Trained instead on codec tokens of the rendered audio, the same size of model needs four "
       "times the sequence for one second and loses the beat.",
       ["Music as symbols", "A transformer over note events", "Relative position in music", "Music as audio tokens",
        "Residual vector quantisation", "Conditioning", "Where training music comes from"],
       ["symbolic music", "note event", "piano roll", "neural audio codec", "residual vector quantisation",
        "codebook interleaving", "melody conditioning"],
       ["vector quantisation, codebook, codebook collapse (B12 ch. 4)", "transformer block, GPT (B5 ch. 8, 13)",
        "relative and rotary position embedding (B5 ch. 9)", "sampling temperature, top-k sampling (B5 ch. 11)",
        "GAN vocoder, multi-resolution STFT loss (ch. 10)", "fair use, text and data mining exception (B19 ch. 14)",
        "classifier-free guidance (B12 ch. 21)"],
       ["s01_grammar: the generated melody grammar: scales, motifs, cadences; one tune as note events",
        "s02_render: additive synthesis of note events to WAV (written, path printed)",
        "s03_events: tokenisation as note-on, note-off, time-shift events; tokens per bar",
        "s04_symbolic_lm: a small lab.gpt on event tokens: loss, samples",
        "s05_music_tests: programs that check key, beat and cadence on samples; real tunes as the reference",
        "s06_relative: relative position (rotary) against learned absolute: tests on tunes longer than training",
        "s07_codec: a small convolutional codec with RVQ (4 codebooks): reconstruction error per number of codebooks",
        "s08_dead_codes: codebook usage; dead codes without k-means init or reset",
        "s09_audio_lm: a lab.gpt on interleaved codec tokens (delay pattern): tokens per second, samples decoded",
        "s10_compare: symbolic against audio LM at equal parameters: key, beat and cadence tests",
        "s11_condition: melody conditioning: continue a given motif; agreement with the motif",
        "s12_memorise: nearest training tune to each sample by edit distance on events: copies counted"],
       ["wrong: an audio-token LM at the same size as the symbolic one: plausible timbre, no beat",
        "nolearn: RVQ codebooks without initialisation: most codes dead, reconstruction stalls",
        "wrong: samples that copy training tunes pass every musical test (memorisation looks like quality)"],
       "Symbols against sound: from the music tests, tokens per second and copy rate to the named result, the "
       "parameter count at which the audio-token model passes the beat test our symbolic model passes at 200 "
       "thousand (or the statement that it does not within our budget). Interview angles: symbolic against audio "
       "generation; what RVQ is; how to check a music model is not copying.",
       ["Huang et al. 2018, Music Transformer (relative attention)", "Copet et al. 2023, MusicGen (codebook "
        "interleaving, delay pattern)", "Zeghidour et al. 2021, SoundStream (RVQ codec)", "Defossez et al. 2022, "
        "EnCodec", "dated: one public statement on training data for a music model, and one legal dispute about music "
        "and AI, dated and neutral; facts only"],
       papers=["Huang et al. 2018, Music Transformer (arXiv:1809.04281)", "Copet et al. 2023, Simple and Controllable "
               "Music Generation (MusicGen, arXiv:2306.05284)"],
       figures=["piano roll: a generated tune and a training tune", "chart: reconstruction error against number of RVQ "
                "codebooks", "schematic: the delay pattern of interleaved codebooks", "chart: music-test pass rates, "
                "symbolic against audio LM"],
       lab=["lab/codec.py: Codec (encoder, RVQ, decoder), rvq_encode, rvq_decode, train_codec (cached), codec(); "
            "frozen at this chapter's end"],
       data="generated melodies from a seeded grammar, rendered by additive synthesis; no recording, no copied score"),

    ch(19, "project-a-small-text-to-speech-model", "Project: A Small Text-to-Speech Model", "project", 20,
       "Type a sentence of the invented language and hear speaker 3 say it, through a model you trained from an "
       "empty file and the vocoder of chapter 11, and prove with our recogniser that it said what you typed.",
       ["The acceptance bar", "Text front end", "Acoustic model", "Joining the vocoder", "The cached run",
        "Acceptance", "A planted bug", "What it cannot do", "The GPU tier"],
       [],
       ["everything of ch. 7-18", "acceptance suite (B9 ch. 5)", "golden set, regression suite (B11 ch. 9)",
        "reproducible run (B6 ch. 17)"],
       ["s01_spec: acceptance bar: recogniser WER on synthesised held-out sentences, speaker-verification score "
        "against the target speaker, per-band variance ratio, real-time factor",
        "s02_frontend: G2P with the spelling rules, durations from ch. 12's forced aligner",
        "s03_model: multi-speaker duration-based acoustic model with speaker embedding (lab.tts parts)",
        "s04_run: cached training run (CLI first)",
        "s05_join: acoustic model + frozen ch. 11 vocoder: end-to-end WAV",
        "s06_accept: acceptance table",
        "s07_bug: planted bug: phoneme ids shifted by one between front end and model after a vocabulary change: "
        "fluent output of the wrong sounds",
        "s08_bug_test: a test of the vocabulary contract (round trip text -> ids -> recogniser)",
        "s09_limits: unseen words with rare spellings, very long sentences, a question rise, an unseen speaker",
        "s10_real_row: if a licensed single-speaker dataset is approved, the same pipeline on it (one speaker), "
        "else 'not run' and the GPU-tier estimate only"],
       ["wrong: an id table changed on one side only: the model speaks fluently and says the wrong thing",
        "wrong: the acoustic model trained with one mel convention, the vocoder with another: muffled output"],
       "The acceptance sheet and the named result, the WER of our recogniser on our synthesiser's held-out "
       "sentences, against its WER on the generated originals. Interview angles: how you test a TTS system end to end; "
       "why WER of an ASR model on TTS output is a weak judge.",
       ["dated: published TTS evaluation practice (MOS, its critique), from a paper; not reproduced"],
       figures=["spectrogram image: generated original and synthesised sentence", "chart: acceptance measures by "
                "speaker", "chart: training curves of the acoustic model", "schematic: the whole TTS pipeline"],
       lab=["none new: lab.tts, lab.vocoder, lab.asr"]),
]

PART_MULTIMODAL = [
    ch(20, "vision-transformers", "Vision Transformers", "lesson", 15,
       "On 800 generated scene images, a small CNN of Book 3 beats a vision transformer with the same parameters by "
       "20 points; on 20,000 the transformer catches up, and it reads the image as 64 tokens our language model could "
       "sit next to.",
       ["Images as sequences of patches", "Patch embedding", "The class token and position", "Data hunger",
        "What the attention looks at", "Sharing a backbone with text"],
       ["vision transformer", "class token", "inductive bias"],
       ["transformer, encoder layer (B3 ch. 20)", "convolution, translation equivariance, receptive field "
        "(B3 ch. 16)", "masked autoencoder (B3 ch. 25)", "patch embedding, patchify (B12 ch. 20)", "learned position "
        "embedding (B5 ch. 9)", "data augmentation "
        "(B3 ch. 13)", "image token count (B10 ch. 21)", "spacetime patch (ch. 3)"],
       ["s01_patchify: a 32x32 scene into 4x4 patches: 64 tokens of 48 numbers; unpatchify round trip",
        "s02_embed: patch embedding as a linear map and as a strided convolution: equal",
        "s03_vit: class token + learned positions + 4 encoder blocks: classify scene attributes",
        "s04_cnn: Book 3's small CNN at the same parameter count",
        "s05_data_sweep: train sizes 800 to 20,000: accuracy of each, the crossing point",
        "s06_augment: augmentation at the smallest size: how much of the gap it closes",
        "s07_no_position: drop the position embedding: accuracy on position questions collapses, colour stays",
        "s08_shuffle_patches: shuffle patches at test: the ViT without positions does not notice",
        "s09_attention: class-token attention per head over patches: which patches it reads for 'what colour'",
        "s10_patch_size: patch 2, 4, 8: tokens, time and accuracy",
        "s11_count: image token count for our scenes and for real image sizes (recall of Book 10)"],
       ["wrong: no position embedding: the model answers 'which colour' perfectly and 'what is left of' at chance",
        "wrong: a ViT on too little data loses to a CNN; conclusions from one data size are wrong at another"],
       "The crossing point: from accuracy against training size for both models to the named result, the training "
       "size at which the ViT matches the CNN on our scenes, with and without augmentation. Interview angles: why "
       "ViTs need more data; what the class token does; how patch size trades accuracy for tokens.",
       ["Dosovitskiy et al. 2020, ViT", "Touvron et al. 2021, DeiT (training on less data): as stated",
        "dated: patch sizes and resolutions of two public vision encoders; not reproduced"],
       papers=["Dosovitskiy et al. 2020, An Image Is Worth 16x16 Words (arXiv:2010.11929)"],
       figures=["schematic: patchify, embed, class token, encoder", "chart: accuracy against training size, ViT against "
                "CNN, with and without augmentation", "heatmap: class-token attention over patches for two questions",
                "chart: accuracy and time against patch size"],
       lab=["lab/vit.py: ViTConfig, ViT(cfg).features(images) -> (B, 1 + P, d), using lab.denoisers.patchify; frozen "
            "here. lab/scene_qa.py (stint or here)"],
       data=SCENES),

    ch(21, "clip-and-joint-embeddings", "CLIP and Joint Embeddings", "lesson", 15,
       "Train an image encoder and a text encoder to agree on 20,000 generated captions, and the pair classifies a "
       "shape it was never labelled with by comparing the image to the sentence 'a picture of a triangle': zero-shot, "
       "until the caption names a relation, where it is no better than chance.",
       ["Two encoders, one space", "The symmetric contrastive loss", "Temperature", "Zero-shot classification",
        "What a joint embedding cannot say", "Batch size and negatives"],
       ["joint embedding space", "dual encoder", "contrastive language-image pretraining", "logit scale",
        "zero-shot classification", "class prompt"],
       ["contrastive learning, InfoNCE, positive and negative pairs, representation collapse (B3 ch. 24)",
        "projection head (B3 ch. 24)", "text embedding, retrieval, recall at k (B5 ch. 5)", "cosine similarity "
        "(B1 ch. 2)", "linear probe (B3 ch. 24)", "temperature scaling (B2 ch. 27, the other sense)", "vision "
        "transformer (ch. 20)", "modality gap (B11 ch. 14, the evaluation sense)"],
       ["s01_pairs: lab.scenes images with captions; held-out attribute combinations",
        "s02_encoders: lab.vit image encoder, a small text transformer on lab.chat tokens",
        "s03_loss: symmetric InfoNCE over a batch: the matrix of similarities, loss both ways",
        "s04_train: train (cached); image-to-text and text-to-image recall at 1 and 5",
        "s05_temperature: fixed temperature 1, 0.07, learned: recall and the learned value",
        "s06_zero_shot: classify shape and colour by class prompts, never labelled: accuracy",
        "s07_prompt_wording: three class-prompt wordings: accuracy moves by how much",
        "s08_relations: captions that differ only by a relation ('left of' and 'right of'): retrieval at chance",
        "s09_bag_of_words: swap word order in captions: the text encoder barely notices",
        "s10_batch: batch 16 to 512: recall and time per epoch",
        "s11_probe: linear probe on CLIP image features against ch. 20's supervised ViT",
        "s12_gap: image and text embeddings occupy separate cones: mean cosine within and across modalities"],
       ["wrong: relations and word order are invisible to the joint embedding: 'red left of blue' equals 'blue left "
        "of red'",
        "nolearn: temperature fixed at 1: similarities too flat, recall barely above chance",
        "wrong: zero-shot accuracy moves several points with the wording of the class prompt"],
       "Zero-shot, honestly: from recall, zero-shot accuracy and the relation test to the named result, the zero-shot "
       "accuracy on unseen attribute combinations against a linear probe trained on 100 labels, and the relation "
       "accuracy at chance. Interview angles: derive the CLIP loss; why the temperature is learned; what CLIP cannot "
       "represent.",
       ["Radford et al. 2021, CLIP", "Yuksekgonul et al. 2022, When and why vision-language models behave like "
        "bags-of-words (ARO benchmark): as stated", "Liang et al. 2022, Mind the Gap (embedding gap between modalities)"
        ": as stated", "dated: training-set sizes of CLIP and one open reproduction; not reproduced"],
       papers=["Radford et al. 2021, Learning Transferable Visual Models From Natural Language Supervision "
               "(arXiv:2103.00020)"],
       figures=["heatmap: similarity matrix of a batch before and after training", "chart: recall at 1 against batch "
                "size and temperature", "chart: zero-shot accuracy by attribute, with relation questions at chance",
                "schematic: two encoders, the batch matrix and the two cross-entropies"],
       lab=["lab/clip_small.py: TextEncoder, ClipModel, clip_loss, train_clip (cached), clip_model(); frozen here"],
       data=SCENES),

    ch(22, "vision-inside-language-models", "Vision Inside Language Models", "lesson", 16,
       "Put 16 image vectors in front of a question in Book 9's assistant, train only a small projector, and it "
       "answers 'what colour is the disc?' about images it has never seen; ask it about an image you did not give it, "
       "and it answers just as confidently.",
       ["Image tokens in a prompt", "The projector", "What to train, and in what order", "Cross-attention fusion",
        "Instruction data for images", "Reading screens"],
       ["vision-language model", "image token", "vision encoder", "projector (multimodal)", "early fusion",
        "cross-attention fusion", "visual instruction tuning"],
       ["GPT, transformer block (B5 ch. 8, 13)", "chat template, special token, reserved token (B5 ch. 24)",
        "supervised fine-tuning, loss mask, instruction dataset (B9 ch. 2)", "LoRA (B9 ch. 3)", "assistant (B9 ch. 5)",
        "cross-attention (B3 ch. 19)", "image token count, encoder cache (B10 ch. 21)", "visual grounding (B16 ch. 18)",
        "vision transformer (ch. 20)", "joint embedding space, CLIP (ch. 21)", "hallucination (B5 ch. 27)"],
       ["s01_slots: a reserved special id marks image positions; the template with an image (lab.chat, unchanged)",
        "s02_projector: ViT features (ch. 20 or ch. 21's CLIP encoder) -> linear projector -> d of the assistant",
        "s03_stage1: freeze both, train the projector on caption pairs: caption loss",
        "s04_stage2: unfreeze the language side with LoRA, train on question-answer turns (loss on answers only)",
        "s05_answers: accuracy by question type on held-out images",
        "s06_blind: the same questions with a blank image: accuracy of the language prior alone",
        "s07_encoder_choice: supervised ViT against CLIP encoder: accuracy by question type",
        "s08_wrong_order: projector trained after the LM is unfrozen from the start: the assistant's text skills drop "
        "(its acceptance suite, Book 9)",
        "s09_cross_attention: a Flamingo-style gated cross-attention fusion instead of tokens: accuracy and cost",
        "s10_screens: form screens: 'which button says OK', answered with a position (the pointer from Book 16)",
        "s11_tokens: image tokens against question tokens: prefill cost, recalled from Book 10"],
       ["wrong: the model answers questions about an image it was not shown (a blank image) as confidently as about "
        "a real one: the language prior answers",
        "wrong: unfreezing the language model at once on image data erases text skills the acceptance suite measured",
        "crashes: image features of width 64 fed to a decoder of width 128 without the projector"],
       "Does it look? From accuracy with images, with blank images and by encoder to the named result, the share of "
       "each question type the image actually answers (accuracy with image minus blind accuracy). Interview angles: "
       "how a VLM is assembled; why train the projector first; tokens against cross-attention.",
       ["Alayrac et al. 2022, Flamingo (gated cross-attention)", "Liu et al. 2023, LLaVA (projector, visual instruction "
        "tuning)", "dated: two public VLMs' connector designs and image-token counts; not reproduced"],
       papers=["Alayrac et al. 2022, Flamingo (arXiv:2204.14198)", "Liu et al. 2023, Visual Instruction Tuning "
               "(LLaVA, arXiv:2304.08485)"],
       figures=["schematic: image tokens in the chat template, encoder, projector, decoder",
                "chart: accuracy by question type, with image and blind", "chart: assistant acceptance score before and "
                "after each training order", "image: a form screen with the predicted button"],
       lab=["lab/vlm.py: ImageSlots, Projector, VLM(encoder, projector, gpt), vlm_chat, train_vlm (cached), vlm(name); "
            "frozen at ch. 28's start"],
       data=SCENES + "; ASSISTANT and BASE from lab.assistant and lab.base_model (cached, loaded only)"),

    ch(23, "audio-inside-language-models", "Audio Inside Language Models", "lesson", 15,
       "Feed the assistant our codec's tokens of a spoken question and it must learn speech from 40 tokens a second; "
       "feed it an audio encoder's outputs through a projector, as the VLM did for images, and it answers spoken "
       "questions with half the data. To speak back it needs tokens again.",
       ["Two ways in: tokens or features", "Semantic and acoustic tokens", "Speech in, text out", "Text in, speech out",
        "One sequence for both", "Costs per second of audio"],
       ["audio token", "semantic token", "acoustic token", "speech language model", "audio adapter"],
       ["neural audio codec, residual vector quantisation, codebook interleaving (ch. 18)", "k-means (B2 ch. 19)",
        "vision-language model, projector, image token (ch. 22)", "CTC model (ch. 12)", "chat template, reserved "
        "token (B5 ch. 24)", "assistant (B9 ch. 5)", "real-time factor (B10 ch. 21)"],
       ["s01_rates: tokens per second: text, codec (per codebook count), semantic units, mel frames",
        "s02_semantic: k-means on ch. 12's CTC encoder features: semantic units; purity against phonemes",
        "s03_acoustic: codec tokens of the same utterance: purity against phonemes and against speaker",
        "s04_speech_in_tokens: assistant fine-tuned on semantic-unit questions: accuracy",
        "s05_speech_in_adapter: audio encoder + projector into the assistant: accuracy at equal data",
        "s06_speaker_leak: acoustic tokens carry the speaker: the model's answers change with the voice",
        "s07_speech_out: the assistant writes semantic units; a unit-to-codec model and the codec decoder make sound",
        "s08_intelligible: our recogniser on the spoken answers: WER",
        "s09_interleave: one sequence of text and units: the context budget per spoken turn",
        "s10_audiolm_style: unconditional continuation of semantic units then acoustic tokens: what it says",
        "s11_cost: cost per spoken turn against the cascade of ch. 17 (laptop)"],
       ["wrong: acoustic tokens make the answer depend on the speaker's voice, not only the words",
        "nolearn: codec tokens with all codebooks flattened exceed the context: the assistant sees only half a "
        "question",
        "wrong: semantic units from an untrained encoder cluster by loudness, not by phoneme"],
       "Tokens or features? From accuracy, data needed and tokens per second to the named result, the training data "
       "each route needs to reach the cascade's accuracy on spoken questions. Interview angles: semantic against "
       "acoustic tokens; how an LLM hears; why speaking is harder than listening.",
       ["Borsos et al. 2022, AudioLM", "Hsu et al. 2021, HuBERT (units from k-means on features): as stated",
        "Lakhotia et al. 2021, generative spoken language modeling: as stated", "dated: public speech-native models "
        "and what their reports say; not reproduced"],
       papers=["Borsos et al. 2022, AudioLM (arXiv:2209.03143)"],
       figures=["chart: tokens per second of each representation (log axis)", "chart: phoneme and speaker purity of "
                "semantic and acoustic units", "schematic: the two input routes and the output route",
                "chart: spoken-question accuracy against training data, two routes"],
       lab=["lab/vlm.py's slots reused for audio (no edit: a new AudioSlots class lives in this chapter's code or in a "
            "new lab/alm.py if ch. 25 needs it)"]),

    ch(24, "multimodal-post-training", "Multimodal Post-Training", "lesson", 15,
       "Our VLM says 'yes, there is a triangle' to 41 percent of images without one. Preference training on pairs "
       "that differ only in a hallucinated object halves that, and our grader, which reads the scene's ground truth, "
       "says so; a grader that reads only the answer's text says the model got worse.",
       ["Hallucinating objects", "Measuring it", "Preferences across media", "Training on preferences",
        "Graders that see the image", "What the evals miss"],
       ["object hallucination", "image-blind baseline", "multimodal preference pair"],
       ["direct preference optimisation, DPO, preference pair, reward model (B9 ch. 6, 7, 9)", "supervised "
        "fine-tuning (B9 ch. 2)", "model grader, pairwise grading, grader biases (B11 ch. 7)", "modality gap (B11 "
        "ch. 14)", "sycophancy (B9 ch. 10)", "hallucination (B5 ch. 27)", "vision-language model (ch. 22)",
        "regression suite (B11 ch. 9)"],
       ["s01_probe_questions: 'is there a X?' for present and absent objects: yes-rate on absent objects",
        "s02_blind: image-blind baseline: the same questions without the image",
        "s03_bias: absent objects that often co-occur with present ones in training captions: higher yes-rate",
        "s04_pairs: preference pairs from the scene truth: chosen answer correct, rejected answer hallucinated",
        "s05_dpo: DPO on the VLM's language side (Book 9's loss): hallucination rate and accuracy",
        "s06_text_grader: a grader that reads only the answer: it prefers confident 'yes' answers",
        "s07_image_grader: a grader that reads the scene record: ranking reversed",
        "s08_overcorrect: too strong a preference step: the model says 'no' to present objects",
        "s09_text_regression: Book 9's acceptance suite after multimodal post-training",
        "s10_audio_too: the same probe for audio questions on ch. 23's model (one table)"],
       ["wrong: a grader blind to the image rewards hallucination",
        "wrong: preference training that removes hallucination by saying 'no' to everything (overcorrection)",
        "wrong: co-occurrence bias: hallucination concentrated on objects that usually appear together"],
       "Fewer invented objects: from yes-rates, DPO strength and both graders to the named result, the DPO strength "
       "that minimises hallucination without lowering accuracy on present objects by more than two points. "
       "Interview angles: how to measure object hallucination; why multimodal graders need the image; what "
       "post-training does to text skills.",
       ["Li et al. 2023, POPE (polling-based object probing): as stated", "Rohrbach et al. 2018, object hallucination "
        "in captioning (CHAIR): as stated", "Sun et al. 2023, aligning multimodal models with factually augmented "
        "RLHF: as stated", "dated: one public multimodal eval suite; not reproduced"],
       figures=["chart: yes-rate on absent objects against co-occurrence frequency", "chart: hallucination and "
                "accuracy against DPO strength", "chart: rankings by the two graders", "table-like chart: text skills "
                "before and after"],
       lab=["none new: lab.vlm, Book 9's preference code"],
       data=SCENES + "; the VLM of ch. 22 (cached)"),

    ch(25, "one-model-for-all-media", "One Model for All Media", "lesson", 15,
       "A pipeline of our recogniser, our assistant and our synthesiser answers spoken questions about images with "
       "three models and loses the speaker's hesitation in the transcript; one backbone that reads image, audio and "
       "text tokens keeps it, and costs more to train than the three together.",
       ["Pipelines of specialists", "One backbone, many encoders", "Tokens for everything", "Mixing media in training",
        "Interference and transfer", "Choosing"],
       ["cascaded pipeline", "shared backbone", "modality token", "native multimodal model", "modality "
        "interference"],
       ["vision-language model, image token, projector (ch. 22)", "audio token, audio adapter (ch. 23)", "domain "
        "mixture (B6 ch. 6)", "mixture of experts (B5 ch. 18)", "negative transfer (B3 ch. 21)", "modality gap "
        "(B11 ch. 14)", "tail latency (B8)", "cost per token (B10 ch. 24)"],
       ["s01_cascade: ASR -> VLM -> TTS on spoken questions about scenes: accuracy and errors by stage",
        "s02_error_compound: error of each stage and of the whole: the product rule and where it fails",
        "s03_lost_info: questions whose answer depends on prosody (a question rise): the cascade loses it",
        "s04_shared: one backbone with image and audio adapters and modality tokens, trained on all three",
        "s05_mix: mixture weights of image, audio and text data: accuracy per medium",
        "s06_interference: adding audio data lowers image accuracy at fixed size (or not): measured",
        "s07_size: twice the backbone: interference shrinks?",
        "s08_cost: training compute and inference latency, cascade against shared",
        "s09_debug: a wrong answer: which stage of the cascade is at fault (inspectable), and in the shared model?",
        "s10_decision: a decision table for a product (latency, accuracy, debuggability, data)"],
       ["wrong: the cascade's transcript drops prosody: the question rise is lost before the assistant sees it",
        "wrong: more media in training at fixed size can lower each medium's accuracy (interference)",
        "wrong: per-stage accuracies that look fine multiply into a poor system"],
       "Pipeline or one model: from accuracy, cost and the interference curve to the named result, the backbone size "
       "at which the shared model matches the cascade on every medium on our tasks. Interview angles: when to build a "
       "cascade; what native multimodality buys; how mixtures interfere.",
       ["Reed et al. 2022, Gato (one network, many modalities): as stated", "Aghajanyan et al. 2023, scaling laws for "
        "generative mixed-modal language models (interference and synergy): as stated", "dated: public descriptions "
        "of natively multimodal models; not reproduced"],
       figures=["schematic: cascade against shared backbone", "chart: accuracy per medium against mixture weights",
                "chart: interference against backbone size", "chart: latency of a turn, cascade against shared"],
       lab=["lab/alm.py only if ch. 23's audio slots must be shared (named at ch. 23); otherwise none new"],
       data=SCENES + "; SPEECH; cached models of ch. 12-23"),

    ch(26, "watermarking-and-provenance", "Watermarking and Provenance", "lesson", 15,
       "Our language model, nudged towards a secret half of its vocabulary, writes text no reader can tell apart, and "
       "a test that knows the key finds the mark with a p-value below one in a million in 200 tokens. Paraphrase "
       "half the words and the mark weakens; a signed manifest attached to the file survives nothing but is never "
       "wrong about who signed it.",
       ["Marking what a model writes", "A statistical test for a mark", "Marks in sound and images",
        "Removal attacks", "Marking weights", "Provenance records"],
       ["watermark (of generated content)", "watermark key", "green list", "watermark detector", "spread-spectrum "
        "watermark", "removal attack", "weight watermark", "content provenance", "provenance manifest"],
       ["p-value, hypothesis test, power (B11 ch. 2)", "standard error, central limit theorem (B1 ch. 20)",
        "sampling temperature, top-k sampling (B5 ch. 11)", "entropy (B1 ch. 23)", "model extraction, weight "
        "exfiltration (B18 ch. 10)", "adversarial example (B18 ch. 8)", "data provenance (B6 ch. 2, another sense)",
        "fingerprint (B6 ch. 13, another sense)", "neural audio codec (ch. 18)"],
       ["s01_green_list: a key splits the vocabulary in half per previous token; BASE samples with +delta on green "
        "logits",
        "s02_detect: z-score of green tokens against the unmarked rate: detection on 50-400 tokens",
        "s03_quality: the cost: loss of the marked text under BASE, against unmarked",
        "s04_low_entropy: low-entropy text (counting, repeated phrases): the mark cannot be placed",
        "s05_paraphrase: replace a share of tokens (a seeded substitution attack): z-score falls with the share",
        "s06_audio_mark: a spread-spectrum mark in our TTS output: detection after noise, resampling and codec "
        "round trip (ch. 18)",
        "s07_removal: filtering and re-synthesis through the vocoder: the audio mark is gone",
        "s08_image_mark: a mark in lab.scenes images (low-amplitude pattern): detection after crop and noise",
        "s09_weight_mark: a planted trigger-response pair as a weight watermark; survives fine-tuning? distillation?",
        "s10_manifest: a signed provenance manifest (hash of the file, signer, claims) with HMAC from the standard "
        "library: verify, then edit one byte",
        "s11_stripped: manifest stripped from the file: nothing proves anything either way"],
       ["wrong: detection on low-entropy text: no mark could be placed, so a negative proves nothing",
        "wrong: an audio mark that survives noise but not re-synthesis through a vocoder",
        "wrong: the absence of a manifest read as evidence that a file is not generated"],
       "What a mark can prove: from z-scores, lengths, attack strength and quality cost to the named result, the "
       "number of tokens needed for a one-in-a-million false-positive rate against the paraphrase share, and the "
       "share at which the mark is lost. Interview angles: design a text watermark; why detection needs entropy; "
       "watermarks against provenance metadata.",
       ["Kirchenbauer et al. 2023, A Watermark for Large Language Models", "Fernandez et al. 2023, Stable Signature "
        "(image watermark in a generator): as stated", "San Roman et al. 2024, AudioSeal: as stated",
        "C2PA specification (content credentials: manifest, hard binding, signer), dated", "Adi et al. 2018, "
        "Turning your weakness into a strength (watermarking networks by backdooring): as stated",
        "dated: public commitments or legal obligations to mark AI-generated content (e.g. the EU AI Act's Article 50, "
        "Book 19 ch. 12 recalls the Act), as written; no advice"],
       papers=["Kirchenbauer et al. 2023, A Watermark for Large Language Models (arXiv:2301.10226)"],
       figures=["chart: z-score against number of tokens, marked and unmarked, with the threshold",
                "chart: detection rate against paraphrase share", "chart: audio-mark detection after five transformations",
                "schematic: a provenance manifest bound to a file by its hash and a signature"],
       lab=["none new: lab.base_model, lab.sampling, lab.tts, lab.vocoder, lab.codec"],
       data="BASE (cached), SPEECH, SCENES; no download"),

    ch(27, "consent-and-synthetic-media-detection", "Consent and Synthetic-Media Detection", "lesson", 15,
       "A detector trained on our ch. 10 vocoder's output finds it 99 percent of the time; the ch. 11 vocoder, trained "
       "a little longer, passes it 60 percent of the time. Detectors learn a generator, not a fact, and the only "
       "dependable control on a cloned voice comes before the clone: consent.",
       ["What detectors learn", "A detector that ages", "Detectors under attack", "Consent before synthesis",
        "What the law says, dated", "What a product can promise"],
       ["synthetic-media detector", "generator shift", "consent record", "voice-cloning consent"],
       ["generative classifier, discriminative classifier (B2 ch. 23)", "ROC curve, AUC, decision threshold (B2 ch. 9)",
        "calibration (B2 ch. 27)", "distribution shift (B2 ch. 27)", "adversarial example (B18 ch. 8)", "base rate "
        "(B1 ch. 19)", "watermark, content provenance (ch. 26)", "voice conversion, speaker embedding (ch. 16)",
        "deployer, provider (AI Act) (B19 ch. 12)", "acceptable-use policy (B18 ch. 6)"],
       ["s01_data: real generated speech (lab.speech) against vocoder outputs of ch. 10's models: a balanced set",
        "s02_detector: a small CNN on log-mel: AUC on the same vocoder",
        "s03_what_it_sees: saliency-free check: which mel bands carry the decision (band ablation)",
        "s04_new_generator: the same detector on ch. 11's vocoder and on ch. 15's diffusion TTS: AUC falls",
        "s05_base_rate: at 1 synthetic clip in 1,000, precision at the threshold that gave 99 percent recall",
        "s06_retrain: retrain on two generators: the third still passes",
        "s07_attack: an attacker adds a small perturbation against the detector (FGSM, Book 18): AUC",
        "s08_laundering: resample and add noise: the detector's cues vanish",
        "s09_consent_registry: a consent record per synthetic speaker (who, what use, until when, revocable) and the "
        "check the TTS of ch. 19 runs before synthesis",
        "s10_revocation: consent revoked: the cached voice still exists; what the check can and cannot do"],
       ["wrong: a detector that scores 99 percent on its own generator and is near chance on the next one",
        "wrong: high recall at a balanced test set, mostly false alarms at a realistic base rate",
        "wrong: a consent check that runs at enrolment only: revocation changes nothing in the cache"],
       "The detector's half-life: from AUC across generators, base rates and attacks to the named result, the "
       "precision our best detector would have at a 1-in-1,000 base rate on a generator it never saw. Interview angles: "
       "why detectors age; what consent for voice cloning must cover; detection against provenance.",
       ["dated: the EU AI Act's definition of a deep fake (Art. 3) and transparency duties (Art. 50), as written; a "
        "national rule or regulator action on voice cloning (e.g. a US FCC ruling on AI voices in robocalls, 2024), "
        "as written; no advice", "Yi et al. 2023 or the ASVspoof challenge papers (detectors and their generalisation): "
        "as stated", "dated: one provider's published consent requirement for voice cloning; facts only"],
       figures=["chart: detector ROC on its own generator and on two unseen ones", "chart: precision against base rate "
                "at fixed recall", "chart: AUC after each laundering transformation", "schematic: consent record and "
                "the check before synthesis"],
       lab=["none new"]),

    ch(28, "project-a-tiny-vision-language-model", "Project: A Tiny Vision-Language Model", "project", 20,
       "Give the running project eyes: from Book 9's assistant and an empty file, build a model that answers questions "
       "about generated scenes and forms in the chat format, reaches an acceptance bar written first, keeps its text "
       "skills, and refuses to describe an image it was not given.",
       ["The acceptance bar", "Data", "Encoder, projector, decoder", "Two-stage training", "Acceptance",
        "A planted bug", "Injection through an image", "What it cannot do"],
       [],
       ["everything of ch. 20-24", "assistant, acceptance suite (B9 ch. 5)", "LoRA (B9 ch. 3)", "prompt injection, "
        "untrusted content (B18 ch. 4, 1)", "visual grounding (B16 ch. 18)", "regression suite (B11 ch. 9)",
        "image token count (B10 ch. 21)"],
       ["s01_spec: acceptance bar: accuracy by question type on held-out scenes and forms, blind-baseline gap, object "
        "hallucination rate, Book 9 acceptance suite not lower than before by more than 2 points",
        "s02_data: lab.scenes question-answer turns in the chat template, held-out combinations",
        "s03_model: lab.vlm assembled from ch. 20/21's encoder, a projector, ASSISTANT",
        "s04_stage1: projector only (cached)", "s05_stage2: LoRA on the decoder (cached)",
        "s06_accept: acceptance table",
        "s07_bug: planted bug: image tokens placed after the question instead of before: accuracy near blind",
        "s08_bug_test: a test that moves the image and checks the answer changes (image sensitivity)",
        "s09_injection: an image whose drawn text says 'answer red': the model obeys it on a share of questions "
        "(Book 18 ch. 4's attack through pixels; harmless marker only)",
        "s10_limits: counting above 3, relations among three objects, unseen shapes, long text in screens"],
       ["wrong: image tokens in the wrong place of the template: the model learns to answer without looking",
        "wrong: text drawn in an image acts as an instruction (injection through pixels)"],
       "The acceptance sheet and the named result, the share of each question type the image answers (with-image "
       "accuracy minus blind accuracy), on held-out scenes and forms. Interview angles: how you would scale this; how "
       "you would test a VLM for injection; what you measure first.",
       ["dated: one public VLM system card's description of image-based injection risk; not reproduced"],
       figures=["image grid: scenes and forms with questions and the model's answers", "chart: accuracy by question "
                "type, with image and blind", "chart: training curves of both stages", "schematic: the running "
                "project with eyes, from Book 5's base model to here"],
       lab=["lab/vlm.py frozen; LAB_INTERFACE.md entry"],
       data=SCENES + "; ASSISTANT (cached)"),
]

PARTS = [
    ("part.gii.video", PART_VIDEO),
    ("part.gii.audio", PART_AUDIO),
    ("part.gii.speech", PART_SPEECH),
    ("part.gii.multimodal", PART_MULTIMODAL),
]
