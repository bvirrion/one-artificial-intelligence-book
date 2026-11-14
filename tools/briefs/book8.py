"""Phase A briefs of One Artificial Intelligence Book 8, Distributed Training. Read by tools/make_briefs.py.

What a step prints decides what the chapter says. Every expected result below is a plan. Numbers marked "Phase A
scratch" came from throwaway runs on 2026-11-05 on a loaded machine: they show that an experiment is feasible and are
never quoted. Any other number in a hook (a 9-day wait, a 210 ms step) only shows the shape of the opening: the
chapter's own run replaces it, or the hook changes. Facts are leads from memory until a ledger row says otherwise. Arxiv ids under "facts" had their titles
checked through the arXiv API in Phase A, and nothing more: the paper file still reads the paper.

The rules every chapter of this book keeps
  Honest labels. Every output and chart says which of four things it is, in its caption:
    real       real processes on this laptop, at most four, one thread each ("laptop" for a timing)
    injected   real processes with a fault or a delay we add ourselves, and we say what we added
    simulated  a program that models what we do not have; it never prints a number as a fact about a real system
    record     a cited public record, in a dated box, "not reproduced"
  There is no rented GPU in this book and no GPU tier. Scaling numbers beyond four processes are simulated or record.
  What a laptop cannot show is said in the chapter, as the pilot's "What this does not prove" does. Loopback has no
  link limit and shared memory: a result that depends on the network must be counted (messages, bytes, rounds, which
  are exact) or injected, never timed bare.
  Timings. List the step in steps/MEASURED.txt, say "laptop" in the caption, quote ratios with ranges. Never build an
  argument on a small difference. Prefer counts: they are exact and machine-independent, and the tests can assert them.
  Every step that can hang has its own limit (gloo's timeout= argument, socket timeout, p.join(t) then kill), so that
  capture_output.py never waits on it. Workers flush: sys.stdout.reconfigure(line_buffering=True).
  Processes that use torch.distributed start with the spawn context and a __main__ guard (about 1.5 s per rank to import
  torch), or fork when no thread exists yet, as the pilot does for lab.ddp. Process start-up is not part of a timing.
  JAX: os.sched_setaffinity before importing jax, as Book 3 ch. 3 found (the XLA flags do not hold it to one core).
  A step of type .sh: tools/capture_output.py now puts .venv/bin first on the PATH (fixed by the main session after
    Phase A), so a .sh step calls `python` with no PATH line.

The model ladder used by the arcs
  TinyGPT d=32   lab.model, T=32, 37,376 parameters. Global batch 32 over four ranks, the pilot's model. 600 steps at four
                 ranks is about 10 s (Phase A scratch). Default for anything about the mechanics.
  TinyGPT d=128  184,832 parameters, global batch 128: 52 ms a step on one process, 21 ms on four (Phase A scratch).
                 For timing, because d=32 is too cheap for compute to dominate.
  chapter blocks Ch. 4 needs several blocks to shard by layer: lab.gpt.GPT with d=64, h=2, N=4, T=64 once Book 5's module
                 is frozen at the sync. Fallback if it is late: four residual Linear blocks written in the step, which
                 is enough for every sharding result and is what Phase A probed.
  SMALL          lab.base_model.SMALL (d=64, h=2, N=2, T=64) on lab.corpus for ch. 26 only, if the sync freezes them;
                 fallback TinyGPT d=64 on the sample corpus.
  Plain tensors  numpy or torch arrays up to 16 MB where only bytes matter (ch. 2).
  Book 5's proposed model and recipe are not frozen. Only ch. 4 and ch. 26 depend on them, and both have a fallback.

Ports (Book 8 owns 29500-29990). The pilot holds 29500-29519, 29600-29619, 29700-29719 and 29800-29939. Blocks:
  ch1 29520-29529, ch2 29530-29549, ch3 29550-29569, ch4 29570-29589, ch5 29590-29599, ch6 29620-29639, ch7 29640-29659,
  ch9 29660-29679, ch10 29680-29689, ch12 29720-29739, ch13 29740-29769, ch15 29770-29779, ch16 29780-29789,
  ch18 29790-29799, ch19 29940-29949, ch20 29950-29959, ch24 29960-29969, ch25 29970-29974, ch8 29975-29976,
  ch22 29977-29978, ch26 29979-29990. Ch. 11, 17, 21, 23 open no socket. Inside a block, a new port per world and per attempt, as the pilot does.

What the pilot (ch. 14) says about its neighbours, and they must honour
  "The collectives are those of chapters 2 and 7"; rank 0 adds in rank order, not arrival order; every rank holds the same
  generator and keeps a slice of one global batch; "Chapters 12 and 13 described checkpoints and restart policies";
  object stores have no rename, "chapter 12 builds the equivalent there, a marker written last"; "chapter 12 owns sharded
  saving"; a heartbeat that a watchdog reads, "as chapter 13 describes"; "Chapter 18 treats" silent data corruption;
  "Chapter 21 compares checkpoint policies across a simulated cluster, with failures that are not so tidy". The pilot's
  ledger says ch. 11-12 own and will source POSIX rename, fsync, object stores having no rename, and GPU non-determinism.
  SYNC 2026-11-05: Book 6 ch. 13 owns fingerprint, bit-identical, atomic replacement and complete training state; the
  pilot now recalls them with a prose pointer, and so does every chapter here. Young's interval stays with ch. 14.
  Ch. 12's protocol is the commit marker, which needs no rename. Ch. 13 stops at a restart budget
  counted in attempts: the rule that counts progress is the pilot's exercise 8.

Exercises 8 (3/3/2), weekend problem about 20 questions in Parts I-IV to a named result, 5-8 interview questions per chapter:
roles here are mostly infra, pretraining and research. No question is harvested. Every "because" gets an instrumented check.
"""

SLUG = "distributed"
PFX = "dt"
HEAD = "One Artificial Intelligence Book 8 --- Distributed Training"

SAMPLE = "lab.data.load_sample (the frozen sample corpus); token shards derived from it in a temporary directory"


def ch(
    num,
    slug,
    title,
    kind,
    pages,
    hook,
    sections,
    defines,
    uses,
    arc,
    failures,
    problem,
    facts,
    papers=(),
    figures=(),
    lab=(),
    data=SAMPLE,
):
    return dict(
        slug=f"{num:02d}-{slug}",
        title=title,
        kind=f"{kind}, {pages} pp",
        hook=hook,
        sections=list(sections),
        defines=list(defines),
        uses=list(uses),
        arc=list(arc),
        failures=list(failures),
        problem=problem,
        facts=list(facts),
        papers=list(papers),
        figures=list(figures),
        lab=list(lab),
        data=data,
    )


PART_PARALLEL = [
    ch(
        1,
        "why-parallel-training-is-hard",
        "Why Parallel Training Is Hard",
        "lesson",
        15,
        "Four processes train the same model on the same global batch. The step gets about 2.4 times faster, not 4 "
        "(Phase A scratch: 52 ms to 21 ms at d=128). Communication is a sixth of the step, which does not explain it:"
        " the "
        "forward and backward passes themselves did not shrink by four. We find out where the rest went.",
        [
            "A step, timed by phase",
            "Speedup and efficiency",
            "Amdahl's law, fitted and tested",
            "What the law leaves out",
            "Strong and weak scaling",
            "The communication you did not plan for",
            "Stating a scaling claim honestly",
        ],
        [
            "speedup",
            "parallel efficiency",
            "Amdahl's law",
            "serial fraction",
            "strong scaling",
            "weak scaling",
            "Gustafson's law",
            "load imbalance",
        ],
        [
            "training throughput, FLOP (B5 ch. 12)",
            "minibatch, batch size (B1 ch. 26)",
            "AdamW (B3 ch. 11)",
            "TinyGPT, causal self-attention (B5 ch. 7)",
            "all-reduce, recalled forward from ch. 2 as a black box",
            "memory bandwidth, memory wall (B7 ch. 5, reserved: one sentence and a pointer)",
            "NUMA, core pinning (B7 ch. 23, reserved: a pointer)",
            "performance model (B7 ch. 24, reserved: a pointer)",
        ],
        [
            "s01_phases: new file, one process, TinyGPT d=128, global batch 128, 40 steps; ms per phase: data, "
            "forward and "
            "backward, optimiser. MEASURED",
            "s02_share: from s01, the share each phase holds, and the speedup a naive reader predicts from it",
            "s03_world: lab.ddp at worlds 1, 2, 4, with the phase table per world; comm appears; the first surprise. "
            "MEASURED",
            "s04_speedup: speedup and efficiency from s03 as a table",
            "s05_amdahl: fit the serial fraction at world 2, predict world 4, compare; whether the law holds is for "
            "the run to say",
            "s06_second_point: the same fit at d=32, where communication weighs more. A serial fraction belongs to a "
            "configuration and not to a program. MEASURED",
            "s07_contention: the instrument for the 'because'. Four independent processes with no communication, each"
            " doing "
            "a quarter of the batch, against one doing it alone: does forward and backward slow down when neighbours "
            "run? "
            "Also a quarter of the batch alone: is the work really divisible by four? Run both before explaining. "
            "MEASURED",
            "s08_weak: fixed batch per worker; steps per second and examples per second. MEASURED",
            "s09_rank0_eval: rank 0 evaluates every 10 steps while others wait; per-rank busy and wait time. MEASURED",
            "s10_scalar: an all-reduce of the loss every step only to log it; its cost against the gradient's. "
            "MEASURED",
            "s11_imbalance: unequal slices (one rank gets twice the windows): the step takes the max, not the mean. "
            "MEASURED",
            "s12_project: new file, simulated. t(P) = s + p/P + c(P) with s, p, c taken from s03; speedup to P = 1000"
            " for "
            "c constant, log P and linear in P, labelled as a model",
            "tests: speedup and efficiency arithmetic on fixed inputs; Amdahl fit recovers a planted s; the "
            "simulation at "
            "c = 0 equals Amdahl exactly; mutant: efficiency computed with P+1 fails",
        ],
        [
            "wrong: speedup claimed from examples per second at a fixed batch per worker (weak scaling), read as a 4x"
            " faster "
            "run, when the time to a given loss did not improve by four",
            "wrong: timing rank 0 only, with its evaluation pause or without it: two honest-looking speedups that "
            "disagree",
        ],
        "The 1,000-worker budget: from a measured step, the model t(P) = s + p/P + c P and t(P) = s + p/P + c log2 P."
        " Named "
        "result: the break-even world size, P* = sqrt(p/c) for the first and p ln 2 / c for the second, and what each "
        "costs per unit of progress. Interview angles: why not linear, weak against strong scaling, reading someone "
        "else's scaling chart.",
        [
            "Amdahl 1967, AFIPS 'Validity of the single processor approach'",
            "Gustafson 1988, CACM 'Reevaluating Amdahl's law'",
            "One public scaling record in a dated box, not reproduced: MLPerf Training results page, or Megatron-LM's "
            "(arXiv:1909.08053) own scaling table",
        ],
        figures=[
            "chart: speedup against world for d=32 and d=128, with the ideal line (laptop, three worlds only)",
            "chart: stacked phase bars per world (laptop)",
            "chart: modelled speedup to 1000 for three c(P), labelled simulated",
            "schematic: one step across four ranks on a time axis: compute, wait, all-reduce",
        ],
        data="Sample corpus via lab.data.load_sample. Tier: real and laptop, plus one labelled simulation.",
    ),
    ch(
        2,
        "collectives-from-scratch",
        "Collectives from Scratch",
        "lesson",
        16,
        "Two processes swap a tensor over a socket. At 1 MB it works. At 8 MB, the same code hangs forever with no "
        "error "
        "(Phase A scratch: confirmed, timeout on both sides). By the end we have broadcast, all-gather and "
        "all-reduce, by "
        "star, tree, doubling and ring, and an honest answer to which is fastest, which is not the textbook's on a "
        "laptop.",
        [
            "Frames over a socket",
            "The swap that hangs",
            "A world of ranks",
            "Broadcast: star and tree",
            "All-gather",
            "All-reduce: star, recursive doubling, ring",
            "Counting messages and bytes",
            "What a laptop hides",
            "A cost model",
        ],
        [
            "process rank",
            "world size",
            "collective",
            "broadcast",
            "all-gather",
            "all-reduce",
            "reduce-scatter",
            "binomial tree",
            "recursive doubling",
            "ring all-reduce",
            "latency-bandwidth model",
            "send-send deadlock",
        ],
        [
            "tensor (B1 ch. 8)",
            "gradient (B1 ch. 11)",
            "NVLink, RDMA, InfiniBand, RoCE (B7 ch. 21, reserved)",
            "network topology, fat tree (B7 ch. 22, reserved)",
            "standard error (B1 ch. 20)",
        ],
        [
            "s01_pair: new file, rank 0 sends a tensor to rank 1 over a socket, length-prefixed frame, prints a "
            "checksum",
            "s02_swap: both send, then both receive; 1 kB and 1 MB work",
            "s03_swap_large: the same at 8 MB, each side with a 3 s socket timeout: the failure below. MEASURED only "
            "for the "
            "threshold, which depends on the socket buffers; print the sizes tried and the outcome, and read SO_SNDBUF",
            "s04_swap_fixed: receive in a thread while sending (and, in prose, odd-even ordering as the other fix)",
            "s05_mesh: connect_mesh for four ranks: every pair has a socket; print the peer table",
            "s06_bcast_star: broadcast from rank 0, with counters of messages, bytes and rounds",
            "s07_bcast_tree: binomial tree; the same bytes arrive in 2 rounds instead of 3 at P=4; counters",
            "s08_allgather: ring all-gather; the assembled tensor is the same on every rank (assert)",
            "s09_allreduce_star: reduce at rank 0, then broadcast: the shape of lab.ddp.all_reduce_mean",
            "s10_doubling: recursive doubling with XOR partners",
            "s11_doubling_three: world = 3: the failure below, then the fix by folding the extra rank in",
            "s12_ring: ring all-reduce as reduce-scatter then all-gather, n/P per link per round",
            "s13_counts: new file, no sockets: exact messages, rounds and maximum bytes on one link, for each "
            "algorithm, "
            "P = 2 to 64 (simulated counters checked against s06-s12's real counters at P = 4)",
            "s14_loopback: time star, doubling, ring at 4 kB, 1 MB, 16 MB. MEASURED. Phase A scratch: star wins at "
            "small sizes and "
            "ties at 16 MB: loopback has no per-link limit, and rank 0 can use memory bandwidth for all of it",
            "s15_throttle: injected per-link limit (a token bucket in _send, 100 MB/s, labelled): now star pays 6n on"
            " rank 0, and "
            "ring 1.5n per rank. MEASURED",
            "s16_model: fit alpha and beta to s15 and predict the crossover; compare with a second limit (10 MB/s)",
            "tests: every collective equals a local computation on seeded inputs, at P = 2, 3, 4; counters exact; "
            "mutant: a ring with "
            "an off-by-one chunk index fails; s03's outcome is not asserted by size in CI (reference only)",
        ],
        [
            "hangs: the swap at 8 MB, both ranks blocked in sendall with full socket buffers; real output is two "
            "timeouts. "
            "It passes every small test, which is why it reaches production",
            "crashes: recursive doubling at world 3: KeyError on a partner that does not exist",
            "wrong (exercise, then ch. 7): a sum in arrival order is not repeatable; left for the project",
        ],
        "Which all-reduce: T_ring = 2(P-1)a + 2((P-1)/P) n b against T_doubling = log2(P)(a + n b), plus star on rank"
        " 0. "
        "Named result: the ring-doubling crossover size n*, its growth with P, and the check against the throttled "
        "laptop "
        "run. Interview angles: implement all-gather (new wording), why a ring, deadlock on send-send, cost of a "
        "collective.",
        [
            "Thakur, Rabenseifner and Gropp 2005, IJHPCA 'Optimization of collective communication operations in "
            "MPICH'",
            "Patarasuk and Yuan 2009, JPDC 'Bandwidth optimal all-reduce algorithms for clusters of workstations'",
            "Sergeev and Del Balso 2018, Horovod, arXiv:1802.05799: ring all-reduce in deep learning",
            "Linux tcp(7) and socket(7): send buffer behaviour",
            "PyTorch distributed docs at the pinned 2.14: table of "
            "collectives per backend (gloo on CPU), in a dated box if it can change",
        ],
        figures=[
            "schematic: star, binomial tree, ring at P = 8, arrows per round",
            "schematic: the reduce-scatter then all-gather of a ring, chunk by chunk at P = 4",
            "chart: time against size for three algorithms, loopback (laptop)",
            "chart: the same under an injected link limit, with the fitted model (log-log)",
        ],
        lab=[
            "lab/collectives.py: connect_mesh(rank, world, port, timeout=None) -> lab.ddp.Group; broadcast(group, t, "
            "root=0, "
            "algo='tree'); all_gather(group, t) -> t; reduce_scatter(group, t) -> t; all_reduce(group, t, op='mean', "
            "algo='ring'); barrier(group); group counters; throttle(group, bytes_per_s). A new module: lab/ddp.py "
            "stays frozen"
        ],
        data="Synthetic tensors only. Tier: real (loopback), injected (throttle), simulated (counters at large P). Counts are exact.",
    ),
    ch(
        3,
        "data-parallelism",
        "Data Parallelism",
        "lesson",
        16,
        "Four lines turn a trainer into a distributed one. Ask what those lines do, at construction and at each step,"
        " and "
        "one of them answers with a crash that tells you what to do, one with a hang, and one with nothing at all.",
        [
            "The mean of means",
            "Replicas",
            "What DDP does at construction",
            "What DDP does in backward",
            "Buckets and hooks",
            "Buffers",
            "Unused parameters",
            "Uneven inputs",
        ],
        ["data parallelism", "replica", "synchronous SGD", "DistributedDataParallel", "gradient bucket"],
        [
            "all-reduce, broadcast, rank, world size (ch. 2)",
            "stochastic gradient, minibatch (B1 ch. 26)",
            "gradient hook (B3 ch. 5)",
            "batch normalisation (B3 ch. 10)",
            "parameter registration (B3 ch. 6)",
            "GPU (B7 ch. 3, reserved: gloo here, NCCL there)",
        ],
        [
            "s01_mean_of_means: new file, one process; the gradient of 32 windows against the mean over 4 slices of "
            "8; max "
            "absolute difference, in units of float32 rounding",
            "s02_unequal: slices of 20, 4, 4, 4: the plain mean of means is not the gradient: the failure below",
            "s03_group: init_process_group('gloo') with a tcp:// address and a timeout; rank and world printed",
            "s04_wrap: DistributedDataParallel around TinyGPT d=32, two ranks then four; three steps",
            "s05_against_one: four ranks against one process on the same global batch: the largest weight difference "
            "after 100 steps",
            "s06_ctor: ranks seeded differently before the wrap; a hash of the weights before and after: construction"
            " broadcasts",
            "s07_when: instrument: the local gradient (no_sync) against p.grad after backward: averaging has already "
            "happened "
            "when backward returns; a gradient hook prints in which order parameters finish",
            "s08_buckets: ddp.reducer logging data, or a counting wrapper on the process group: how many all-reduces "
            "per step at "
            "the default bucket size and at bucket_cap_mb small",
            "s09_no_sync: count collectives with no_sync; recall for ch. 9",
            "s10_buffers: a small batch-norm model: rank buffers with broadcast_buffers on and off",
            "s11_unused: a parameter not used in forward: the crash below",
            "s12_find_unused: find_unused_parameters=True; its cost over 100 steps. MEASURED",
            "s13_uneven: one rank has fewer batches: the hang below, with a 5 s gloo timeout",
            "s14_join: the Join context manager",
            "tests: mean of means equal within a tolerance, and unequal not; s06's hashes; collective counts; mutant:"
            " DDP "
            "with broadcast disabled fails the s06 check",
        ],
        [
            "wrong: unequal slices weighted equally: no error, a biased gradient; printed as a number",
            "crashes: unused parameter. Phase A scratch: the real RuntimeError, 'Expected to have finished reduction "
            "in the prior "
            "iteration', at the second step and not the first, which is the part worth teaching",
            "hangs: uneven inputs, then gloo's timeout error; without a timeout it would wait 30 minutes by default "
            "(verify)",
        ],
        "The imbalance penalty: unequal shard sizes n_i. Part I the unbiased weighting. Part II the variance of the "
        "plain mean "
        "of means, (sum 1/n_i)/P^2 against 1/sum n_i. Part III a measurement on real gradients. Part IV what a "
        "dropped batch "
        "costs. Named result: the imbalance penalty factor. Interview angles: what DDP does at each step, why "
        "gradients "
        "and not weights, what goes wrong with buffers, unused parameters, and uneven data.",
        [
            "Li et al. 2020, 'PyTorch Distributed', arXiv:2006.15704, VLDB: bucketing, hooks, the claims about "
            "overlapping "
            "communication",
            "PyTorch DDP docs at 2.14: construction broadcast, broadcast_buffers, find_unused_parameters, Join",
            "gloo default timeout value in torch.distributed.init_process_group",
        ],
        figures=[
            "schematic: one DDP step: forward with buffer broadcast, backward with hooks, bucket all-reduce, local "
            "optimiser step",
            "chart: largest weight difference against one process over steps (log y)",
            "schematic: buckets filling in reverse parameter order",
        ],
        data="Sample corpus. Tier: real. Timings only in s12.",
    ),
    ch(
        4,
        "sharding-the-model",
        "Sharding the Model",
        "lesson",
        18,
        "Data parallelism keeps a full copy of the model and optimiser on every worker. Four workers, four copies. We"
        " count "
        "the bytes, then shard the optimiser, the gradients and the weights in turn on our own collectives; then a "
        "linear layer "
        "cut across ranks; then the activations. The last of these has a bug that gives a different dropout mask on "
        "the way back.",
        [
            "What memory holds in training",
            "Shard the optimiser",
            "Shard the gradients",
            "Shard the weights",
            "The library's way",
            "Tensor parallelism",
            "Seeds in a sharded model",
            "Activation checkpointing",
            "Which one when",
        ],
        [
            "model parallelism",
            "fully sharded data parallelism",
            "tensor parallelism",
            "column-parallel layer",
            "row-parallel layer",
            "pipeline parallelism",
            "activation checkpointing",
        ],
        [
            "all-gather, reduce-scatter (ch. 2)",
            "memory footprint, parameter count (B5 ch. 12)",
            "Adam (B3 ch. 11)",
            "transformer block (B5 ch. 8)",
            "dropout (B3 ch. 13)",
            "float16, mixed precision (B7 ch. 6, reserved)",
            "rematerialisation (B7 ch. 18, reserved: activation checkpointing is its special case, a pointer)",
            "GPU memory (B7 ch. 3, reserved)",
        ],
        [
            "s01_ledger: new file, GPT (or fallback blocks): bytes of weights, Adam state, gradients; activations "
            "counted with "
            "torch.autograd.graph.saved_tensors_hooks, so the count is exact on any machine",
            "s02_ddp_total: the same ledger per rank and in total at four ranks under DDP",
            "s03_opt_sharded: each rank keeps Adam state for one slice of each parameter; reduce-scatter of gradients; "
            "all-gather of the update (ZeRO's first stage). Weights match DDP within a tolerance",
            "s04_grad_sharded: gradients freed after reduce-scatter (second stage)",
            "s05_weights_sharded: weights held as slices; all-gather before a block's forward, drop after (third "
            "stage)",
            "s06_against_one: the sharded model against one process over 100 steps: largest difference",
            "s07_comm_bytes: counters: DDP against each stage, per step, exact",
            "s08_fully_shard: torch's fully_shard on CPU over gloo, four ranks, block by block; parameter shape "
            "64x64, local "
            "16x64 (Phase A scratch: works). The older FullyShardedDataParallel class refuses CPU with a clear error:"
            " print it",
            "s09_root_only: fully_shard on the root alone: the whole model is gathered at once: the failure below, by"
            " counting",
            "s10_full_tensor: printing a weight on rank 0 only with full_tensor(): the hang below",
            "s11_column: a column-parallel linear layer on two then four ranks; all-gather the output; equal to the "
            "full layer",
            "s12_row: a row-parallel layer; all-reduce the output; a block built from the two; equal to the full block",
            "s13_tp_seed: the same seed on every shard: the failure below; then the rule for which draws differ",
            "s14_activation: torch.utils.checkpoint on each block: saved bytes (hook count) and time. MEASURED for "
            "time only",
            "s15_activation_rng: dropout inside a checkpointed block with preserve_rng_state=False: the failure below",
            "s16_table: memory per rank against world for each scheme: the chart's data",
            "tests: every scheme against one process within a tolerance; saved-bytes counts exact; mutant: a shard "
            "offset off by "
            "one fails; mutant: an all-gather replaced by the local slice fails with a shape error",
        ],
        [
            "wrong: fully_shard on the root alone: everything works and no peak memory is saved. Counted, not measured",
            "hangs: a collective on one rank only (full_tensor under `if rank == 0`). Phase A scratch: both ranks "
            "time out "
            "with gloo's error after the 4 s limit set",
            "wrong: tensor-parallel shards initialised with one seed: every shard is the same matrix; the rank of the"
            " layer "
            "collapses; training continues, worse",
            "wrong: checkpoint without preserving RNG: backward's recompute draws another mask; gradient check "
            "against the plain "
            "block differs",
            "crashes: FullyShardedDataParallel on CPU, 'FSDP needs a non-CPU accelerator device' (Phase A scratch, "
            "real)",
        ],
        "The 100-billion-parameter plan: invented inputs stated as such. Memory per worker as weights/P + optimiser/P"
        " + activations "
        "(with and without checkpointing) + one gathered block. Named result: the sharding budget, the smallest P and"
        " the "
        "cheapest scheme for a given model on a given device, then what float16 changes. Interview angles: DDP "
        "against FSDP, "
        "what is gathered when, tensor against pipeline parallelism, the cost of activation checkpointing.",
        [
            "ZeRO, Rajbhandari et al., arXiv:1910.02054",
            "Megatron-LM, Shoeybi et al., arXiv:1909.08053",
            "Chen et al. 2016, sublinear memory cost, arXiv:1604.06174",
            "PyTorch FSDP, Zhao et al. 2023, arXiv:2304.11277",
            "torch.distributed.fsdp.fully_shard docs at 2.14, including any 'experimental' status",
            "torch.utils.checkpoint docs: preserve_rng_state, use_reentrant",
        ],
        papers=[
            "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (arXiv:1910.02054): reproduce the "
            "three "
            "stages at four ranks, memory by count",
            "Megatron-LM (arXiv:1909.08053): reproduce column and row parallel layers and the seed rule",
        ],
        figures=[
            "schematic: what each rank holds under DDP, then the three ZeRO stages, then TP",
            "schematic: a column-parallel and a row-parallel layer as cut matrices",
            "chart: memory per rank against world, per scheme (counted, not timed)",
            "chart: communication bytes per step, per scheme (counted)",
        ],
        data="Sample corpus. Tier: real, with counts instead of timings. Needs lab.gpt.GPT, lab.accounting.memory_bytes, or the fallback.",
    ),
    ch(
        5,
        "sharding-in-jax",
        "Sharding in JAX",
        "lesson",
        15,
        "The same jitted function runs on four devices. Change one string in a partition spec, and the compiled "
        "program holds "
        "other collectives: we read them in its text. There are no cluster and no timings here: four virtual devices "
        "on one "
        "core teach the structure exactly and tell us nothing about speed. We say so and count instead.",
        [
            "Four devices on one core",
            "Meshes",
            "Named shardings",
            "What jit does with them",
            "Reading the compiled collectives",
            "The same model mapped two ways",
            "Two axes",
            "Costs JAX does not warn you about",
        ],
        ["device mesh", "partition spec", "named sharding", "sharding propagation", "single program, multiple data"],
        [
            "jit compilation, tracer behaviour, pure functions (B3 ch. 3)",
            "all-reduce, all-gather (ch. 2)",
            "tensor parallelism, column-parallel layer (ch. 4)",
            "data parallelism (ch. 3)",
            "XLA, fusion, computation capture (B7 ch. 15-16, reserved: recalled in two sentences)",
            "TPU (B7 ch. 4, reserved)",
        ],
        [
            "s01_devices: new file: the force_host_platform_device_count flag and the affinity call before importing "
            "jax; four devices",
            "s02_mesh: Mesh of 4; a matrix under PartitionSpec('x', None): each device's shard shape",
            "s03_other_axis: PartitionSpec(None, 'x')",
            "s04_two_axes: Mesh (2, 2) named data, model; a shard of each kind",
            "s05_jit_output: a jitted product: the output's sharding printed: propagation",
            "s06_read_text: compile, print the lines holding all-reduce or all-gather; a small counter over the "
            "compiled text "
            "(Phase A scratch: all-gather over replica groups {0,1},{2,3} and all-reduce are visible)",
            "s07_model: new file: the loss of a two-layer model in plain JAX on one device; a target value",
            "s08_data_map: the same step with the batch sharded: the collectives",
            "s09_model_map: the same step with the weights sharded: other collectives, and the bytes from their shapes",
            "s10_compare: table of collectives and bytes for the two maps; both reach the target loss within a "
            "tolerance",
            "s11_two_d: both axes at once",
            "s12_not_divisible: a dimension that four devices cannot divide: what really happens decides the "
            "failure's marker",
            "s13_hidden_move: an input held under a different sharding from the one the function was compiled for: "
            "extra movement "
            "with no error; caught by counting, or by jax.transfer_guard",
            "tests: shard shapes exact; collective counts exact for the JAX pin (reference if the text is "
            "version-sensitive), "
            "losses within a tolerance; mutant: a swapped mesh axis changes the counted collectives",
        ],
        [
            "wrong: a sharding mismatch that silently adds a move at every step: right answer, wasted bandwidth, no "
            "warning",
            "crashes or wrong: the non-divisible dimension; the run decides",
            "wrong: reading a laptop time for four virtual devices as a speedup. They share a core. Print one to show"
            " it "
            "means nothing, then state the rule",
        ],
        "Counting a 2-D mesh: for a matrix product on a sqrt(P) x sqrt(P) mesh against a 1-D mesh of P. Named result:"
        " the "
        "square-root advantage of two axes in bytes per device, derived, then checked on the compiled text at P = 4 "
        "and "
        "by counting at 64. Interview angles: how JAX and PyTorch differ in where the sharding lives, reading a "
        "collective "
        "from HLO, when propagation surprises you.",
        [
            "JAX docs at the pinned 0.6.2: distributed arrays and automatic parallelisation, jax.sharding, "
            "transfer_guard, the "
            "host device count flag",
            "GSPMD, Xu et al. 2021, arXiv:2105.04663",
        ],
        figures=[
            "schematic: a 2x2 mesh with a matrix cut by each spec",
            "schematic: same model, two maps: who holds what, which collective appears",
            "chart: bytes per device against P for 1-D and 2-D (counted, labelled simulated beyond 4)",
        ],
        data="None beyond small synthetic arrays. Tier: real structure, no timings. One process, four virtual devices.",
    ),
    ch(
        6,
        "keeping-workers-consistent",
        "Keeping Workers Consistent",
        "lesson",
        16,
        "A run trains for 300 steps with no error, and its logged loss falls. Rank 0 steps the schedule, and the "
        "other three "
        "do not. Phase A scratch: rank 0 validates at 5.10, ranks 1-3 agree with each other at 4.70, and the "
        "checkpoint is "
        "saved from rank 0. The log shows only rank 0's numbers. This chapter is a list of what must be equal and "
        "what must differ.",
        [
            "What must be equal, and what must differ",
            "Seeds",
            "A schedule on one rank",
            "Dropout across ranks",
            "Samplers",
            "Padding and evaluation",
            "Buffers",
            "Checking consistency",
            "Bits and tolerance",
        ],
        ["desynchronisation", "shared seed", "per-rank seed", "distributed sampler", "consistency check"],
        [
            "DistributedDataParallel, replica (ch. 3)",
            "dropout (B3 ch. 13)",
            "batch normalisation (B3 ch. 10)",
            "learning-rate schedule (B3 ch. 12)",
            "standard error (B1 ch. 20)",
            "GPU (B7 ch. 3, reserved)",
            "determinism of a single process (B6 ch. 13, recalled)",
        ],
        [
            "s01_table_run: new file, four ranks under DDP; a hash of the weights from every rank at the end; all "
            "equal",
            "s02_seeds: the no-broadcast loop on lab.ddp with rank-dependent seeds: gradients mixed across different "
            "models",
            "s03_sched: the rank-0-only scheduler: the failure below: per-rank validation and hashes",
            "s04_check: an every-N-step consistency check; catches s03 at which step, and what it costs. MEASURED",
            "s05_dropout: shared against per-rank dropout seed; the gradient noise each gives, measured over several "
            "steps. Print before explaining",
            "s06_sampler: DistributedSampler partition of 10 indices over 4 ranks",
            "s07_set_epoch: no set_epoch: every epoch in the same order: the failure below; count repeated batch "
            "compositions, then the loss effect over two seeds",
            "s08_padding: padded evaluation: accuracy on a small set changes with world size: the failure below",
            "s09_drop_last: the alternatives, and what each costs",
            "s10_buffers: batch-norm buffers without broadcast: replicas evaluate differently",
            "s11_syncbn: SyncBatchNorm on CPU: the crash below; a small all-reduce of running statistics in its place",
            "s12_param_order: rank-dependent parameter order (PYTHONHASHSEED differs per rank, set for that "
            "subprocess only) "
            "on lab.ddp.all_reduce_mean, which only sees shapes: the failure below",
            "s13_tolerance: one rank against four in float32: where to set a tolerance, from two unbroken runs",
            "tests: sampler partition properties; s03 gives differing hashes, a clean run does not; s12 differs; "
            "mutant: a consistency check that compares rank 0 with itself must fail its own test",
        ],
        [
            "wrong: schedule on rank 0 only. Phase A scratch: as in the hook",
            "wrong: sampler without set_epoch: the run looks fine; the effect may be small, and the run decides how "
            "much we claim",
            "wrong: padded evaluation prints a score that depends on the number of workers",
            "wrong or nolearn: parameter order differs between ranks; the run decides which",
            "crashes: SyncBatchNorm on CPU. Phase A scratch: 'SyncBatchNorm layers only work with GPU modules'",
        ],
        "The padded metric: an evaluation set of n examples over P ranks pads r = (-n) mod P repeats. Named result: "
        "the padded-metric "
        "bias, r/(n+r) times the gap between the repeated examples' score and the mean; its worst case; when it "
        "matters. "
        "Interview angles: what should differ across ranks, a run whose ranks disagree, why rank-0 logging hides it.",
        [
            "PyTorch docs at 2.14: DistributedSampler, set_epoch, drop_last; SyncBatchNorm's stated requirement; DDP "
            "broadcast_buffers",
            "PyTorch 'Reproducibility' note: what is not deterministic on a GPU. The pilot's ledger left this one to "
            "this book "
            "and the pilot's limits section relies on it",
        ],
        figures=[
            "table as figure: what is shared and what differs, with the failure each breaks",
            "chart: per-rank validation after the rank-0 scheduler (bars)",
            "schematic: DistributedSampler with padding at n=10, P=4",
        ],
        data="Sample corpus; a tiny labelled set for padding. Tier: real.",
    ),
    ch(
        7,
        "project-ddp-from-scratch",
        "Project: DDP from Scratch",
        "project",
        20,
        "A hundred and twenty lines of sockets train the same model as one process and as PyTorch's DDP. How close? "
        "Close "
        "enough to print the difference, per step, on a log axis. Then we run it twice and ask for the same bytes. "
        "Then we "
        "change the order of one sum and run it three times: three different results (Phase A scratch: three "
        "different hashes).",
        [
            "The acceptance test",
            "Stage 1: frames",
            "Stage 2: joining the group",
            "Stage 3: the all-reduce, and its order",
            "Stage 4: one global batch",
            "Stage 5: comparing ranks",
            "Stage 6: losing a peer",
            "Against one process",
            "Against DDP",
            "What this does not prove",
        ],
        ["message framing", "Nagle's algorithm", "rank-order reduction", "peer loss"],
        [
            "all-reduce, rank, world size, send-send deadlock (ch. 2)",
            "DistributedDataParallel (ch. 3)",
            "desynchronisation, consistency check (ch. 6)",
            "TinyGPT (B5 ch. 7)",
            "Adam (B3 ch. 11)",
            "mutant test (B1 ch. 15)",
        ],
        [
            "PILOT CONTRACT: this chapter teaches code/lab/ddp.py as it stands, function by function, and does not "
            "replace it. "
            "The last stage's file holds the same functions; a test compares each with lab.ddp through ast. Terms "
            "fingerprint and "
            "bit-identical are Book 6 ch. 13's: recall them with a pointer",
            "s01_frames: new file: _read, _send, _recv as in lab.ddp, a two-process round trip",
            "s02_connect: connect, rank 0 accepting, others retrying, rank prefix on the wire",
            "s03_nodelay: without TCP_NODELAY: a small message exchange timed: the wrong below. MEASURED",
            "s04_allreduce_first: an all-reduce summing in arrival order through selectors, on d=32: run three times: "
            "the failure below. Phase A scratch: three different hashes in 100 steps",
            "s05_rank_order: all_reduce_mean as in lab.ddp: three runs, one hash",
            "s06_same_batch: every rank using the same whole batch: the failure below, then global_batch",
            "s07_digest_agree: digest and agree; agree catches s03 of ch. 6 when it is put back",
            "s08_none_grad: an unused parameter: the crash below, and the same crash in DDP's language (recall)",
            "s09_timeout: kill a peer: PeerLost at once; freeze a peer: silence until the timeout (recall forward to "
            "ch. 13)",
            "s10_accept: a worker dead before it connects: rank 0 waits in accept for ever, since connect's timeout "
            "covers the "
            "peers it already has. The frozen code has this limit: print it, name it, and let a supervisor cover it",
            "s11_against_one: the acceptance run: four ranks against one process, per-step largest weight difference,"
            " written to a CSV",
            "s12_against_ddp: the same model under torch DDP over gloo on the same batches: the same comparison",
            "s13_speed: lab.ddp against torch DDP, 100 steps at d=128. MEASURED, ratio only",
            "s14_acceptance: one script runs the five conditions and prints PASS or FAIL for each",
            "tests: ast equality with lab.ddp; two runs give one hash; mutants: sum instead of mean fails against one"
            " process; "
            "arrival order fails the repeat (reference, since a race may by chance not show in a short run); all "
            "ranks on one "
            "slice fails the batch check",
        ],
        [
            "wrong: a sum in arrival order. Right answer to three decimals, different bytes each time, and nothing "
            "downstream can be compared",
            "wrong: every rank trains on the same batch: an effective batch of 8, with a good-looking curve",
            "crashes: p.grad is None on an unused parameter: AttributeError in the torch.cat",
            "hangs: rank 0 in accept with a dead worker",
            "wrong: no TCP_NODELAY: correct but slow; whether delayed acknowledgements bite on loopback here is for "
            "the run to say; "
            "if it does not show, the chapter says so and keeps the option on the grounds of its documented purpose",
        ],
        "The last bit: why one process and four differ after one step. Named result: the drift law: largest weight "
        "difference "
        "against steps, its measured growth, compared with a rounding bound, and the step at which a tolerance would "
        "be crossed. "
        "Interview angles: implement all-reduce, why sum in rank order, what breaks if ranks draw their own batches, "
        "how to test "
        "a distributed trainer against a single process (new wording).",
        ["Linux tcp(7): TCP_NODELAY; Nagle 1984, RFC 896 'Congestion control in IP/TCP internetworks'"],
        figures=[
            "schematic: the star of lab.ddp and one step's frames on the wire",
            "chart: largest weight difference per step, four ranks against one process, and DDP against one process "
            "(log y)",
            "chart: time per step for lab.ddp and DDP (laptop)",
        ],
        data="Sample corpus. Tier: real. TinyGPT d=32, 600 steps, as in ch. 14.",
    ),
]

PART_SCALE = [
    ch(
        8,
        "large-batches-and-learning-rates",
        "Large Batches and Learning Rates",
        "lesson",
        15,
        "Four workers make the global batch four times larger and the run four times shorter in steps. Keep the "
        "learning "
        "rate, and the loss is much worse; scale it, and most of the loss comes back; go further and it stops coming "
        "back. Phase A "
        "scratch, same examples seen: 5.09, 5.32, 5.94 at fixed rate against 5.09, 5.14, 5.27 scaled, for batches 32,"
        " 128, 512 under "
        "SGD. Warmup, the famous half of the recipe, did nothing here. We find out when it does.",
        [
            "One process is enough for this",
            "A fixed budget of examples",
            "The linear rule",
            "Why it should work",
            "Warmup at scale",
            "Where it breaks",
            "Adam is not SGD",
            "Measuring parallelism's return",
            "How to test a rule",
        ],
        [
            "linear scaling rule",
            "square-root scaling rule",
            "steps to target",
            "perfect-scaling regime",
            "diminishing-returns regime",
            "maximal-data-parallelism regime",
            "large-batch generalisation gap",
        ],
        [
            "batch size, stochastic gradient, SGD noise (B1 ch. 26)",
            "learning rate (B1 ch. 25)",
            "momentum, Adam, AdamW (B3 ch. 11)",
            "warmup (B3 ch. 12)",
            "lr range test (B3 ch. 12)",
            "effective batch size (B6 ch. 12)",
            "synchronous SGD (ch. 3)",
            "standard error (B1 ch. 20)",
            "speedup (ch. 1)",
        ],
        [
            "s01_equivalence: recall: four ranks against one process on the global batch; from here on one process, "
            "with the reason stated",
            "s02_budget: new file: a fixed budget of examples, B=32, SGD with momentum, one seed",
            "s03_fixed_lr: B = 32, 128, 512, 2048 at the same rate",
            "s04_linear: the same with the linear rule; B=2048 gets 6 steps: a run that is too short to teach anything",
            "s05_seeds: three seeds with standard errors; only now claim a difference",
            "s06_best_lr: for each B, a grid of rates; slope of best rate against B on log axes: the test of the rule"
            " itself",
            "s07_steps_to_target: steps to reach a target loss against B, normalised; regimes, as far as this model "
            "shows them",
            "s08_warmup: linear warmup at each scale: result decided by the run; a second model or larger scale if "
            "warmup "
            "shows nothing, since a result at one point is not a rule. Phase A scratch: no gain at up to 16x",
            "s09_diverge: raise the rate until it breaks: the failure below",
            "s10_curvature: the largest eigenvalue of the Hessian by power iteration with Hessian-vector products; "
            "2/lambda against the rate that diverged",
            "s11_adam: the same sweep for AdamW. Phase A scratch: the linear rule helps Adam here at 4x and 16x, and "
            "warmup hurts. "
            "Say that no rule was derived for it; try a second learning rate before stating anything",
            "s12_sum: an all-reduce that sums instead of averaging: an accidental linear rule: the failure below",
            "s13_time_to_loss: steps to target times step time from ch. 1: the best world for this run. MEASURED",
            "tests: small runs: a higher fixed rate than the stable limit diverges; power iteration on a known matrix; "
            "the budget in examples is the same across B; mutant: budget counted in steps fails",
        ],
        [
            "nolearn: the rate past the stable limit: nan or a flat loss, printed",
            "wrong: comparing runs per step rather than per example: the larger batch always looks better",
            "wrong: gradient sum in place of mean: a hidden learning-rate change proportional to the world, which "
            "looks like a good "
            "scaling result until the world changes",
        ],
        "The useful-batch ceiling: fit steps to target S(B) = S0 (1 + B*/B), and step time t(B) = s + p B. Time to "
        "target is their "
        "product. Named result: the ceiling B*, and the batch minimising time, on measured data, with its uncertainty"
        " from "
        "three seeds. Interview angles: scale the learning rate when you scale workers, warmup, what the regime names"
        " mean, Adam.",
        [
            "Goyal et al. 2017, arXiv:1706.02677: the rule, warmup and the batch-norm and momentum details",
            "Shallue et al. 2018, arXiv:1811.03600: the three regimes",
            "Keskar et al. 2016, arXiv:1609.04836",
            "Smith et al. 2017, arXiv:1711.00489",
        ],
        papers=[
            "Accurate, Large Minibatch SGD (arXiv:1706.02677): small reproduction of the linear rule; state plainly "
            "which "
            "half of the recipe did and did not show at this scale",
            "Measuring the Effects of Data Parallelism (arXiv:1811.03600): steps to target against batch on our model",
        ],
        figures=[
            "chart: validation loss against B for three policies with error bars",
            "chart: best rate against B, log-log, with slope 1 and slope 1/2 for reference",
            "chart: normalised steps to target against B, with regimes marked only if the data shows them",
            "chart: rate at which training diverges against 2/lambda",
        ],
        data="Sample corpus, TinyGPT d=32. Tier: real, one process, because s01 shows the equivalence. About 40 s for six runs "
        "of three policies at 12,800 examples (Phase A scratch); the budget in s03 onward must stay near that.",
    ),
    ch(
        9,
        "reducing-communication",
        "Reducing Communication",
        "lesson",
        15,
        "Send a gradient one step in eight. Send one number in a hundred. Stop waiting for anyone. Each of these "
        "still trains, "
        "and each costs something else. The chapter measures what, then finds that on our own laptop compression "
        "loses: "
        "loopback is so fast that compressing takes longer than sending. So we have to ask at what link speed it pays.",
        [
            "Counting the bytes",
            "Accumulation",
            "Local SGD",
            "Top-k and why it stalls",
            "Error feedback",
            "Quantising",
            "When compression pays",
            "Staleness",
            "Parameter servers",
            "Lock-free updates",
            "Which one when",
        ],
        [
            "local SGD",
            "gradient compression",
            "gradient sparsification",
            "gradient quantisation",
            "error feedback",
            "parameter server",
            "stale gradient",
            "staleness",
            "asynchronous SGD",
            "lock-free training",
        ],
        [
            "gradient accumulation, effective batch size (B6 ch. 12)",
            "all-reduce, reduce-scatter, latency-bandwidth model (ch. 2)",
            "synchronous SGD (ch. 3)",
            "linear scaling rule (ch. 8)",
            "Adam (B3 ch. 11)",
            "federated averaging (B18 ch. 12, forward: a pointer)",
            "straggler (ch. 18, forward)",
        ],
        [
            "s01_bytes: new file: bytes per step and bytes to a fixed loss from lab.collectives counters, four ranks,"
            " d=32",
            "s02_accumulate: no_sync over k steps: the same weights as a batch k times larger? tolerance",
            "s03_local_h1: SGD averaging weights every step against averaging gradients: identical up to rounding",
            "s04_local_adam: the same with Adam: not identical, and how far: the failure below",
            "s05_local_sweep: H = 1, 2, 4, 8, 16, 32: loss against bytes",
            "s06_topk: keep the top 1%: the failure below",
            "s07_error_feedback: keep what was not sent, add it to the next gradient",
            "s08_quantise: 8 bits, then the sign alone",
            "s09_ratio: table: bytes and final loss for each method, three seeds",
            "s10_cost: compress plus send, against send, on loopback: the instrument for the hook. MEASURED",
            "s11_injected: the same under an injected link limit from ch. 2; find the rate at which each method wins."
            " MEASURED",
            "s12_staleness: new file, one process, deterministic: gradients applied tau steps late, tau = 0 to 32; "
            "divergence point",
            "s13_ps: a real parameter server with three workers on sockets; apply in arrival order; final loss varies"
            " per run: say so. MEASURED",
            "s14_straggler_vs_async: one worker slowed by injected sleep: sync against async, by time",
            "s15_hogwild: lock-free updates to shared memory, four processes, on the sparse problem of the paper and "
            "on TinyGPT",
            "tests: s03's equality within a tolerance; error feedback reaches below top-k's stall (property, small); "
            "staleness "
            "simulator at tau = 0 equals plain SGD exactly; mutant: error-feedback residual never subtracted fails",
        ],
        [
            "wrong: local SGD with Adam, replicas' optimiser states silently diverge; weights are averaged, the "
            "moments are not",
            "nolearn: top-k without error feedback stalls above the target",
            "wrong: 'compression saves time' claimed from bytes alone; the laptop's s10 disagrees",
            "wrong: a parameter server's run reported from one execution, when the order of arrival changes the result",
        ],
        "The bandwidth budget: bytes n, link rate R, compress time c, ratio rho and extra steps kappa needed to reach"
        " a target. Named "
        "result: the compression break-even rate, the R below which a method wins. Evaluate on our measured numbers, "
        "and for a "
        "cited interconnect in a dated box. Interview angles: why synchronous won, staleness, top-k's stall, "
        "accumulation's "
        "hidden costs.",
        [
            "Lin et al. 2017, Deep Gradient Compression, arXiv:1712.01887",
            "Recht et al. 2011, Hogwild!, arXiv:1106.5730",
            "Alistarh et al. 2016, QSGD, arXiv:1610.02132",
            "Stich 2018, Local SGD, arXiv:1805.09767",
            "Karimireddy et al. 2019, 'Error feedback fixes SignSGD', arXiv lead, check the id",
            "Chen et al. 2016, 'Revisiting distributed synchronous SGD', arXiv lead, check the id; it says why sync "
            "returned",
        ],
        papers=[
            "Deep Gradient Compression (arXiv:1712.01887): sparsify with a residual, on our model",
            "Hogwild! (arXiv:1106.5730): shared memory without locks, on the sparse setting where its proof lives",
        ],
        figures=[
            "chart: loss against bytes sent, per method (log x)",
            "chart: loss against staleness (simulated, one process)",
            "chart: time to loss against link rate, per method (injected)",
            "schematic: parameter server and all-reduce side by side",
        ],
        data="Sample corpus; a synthetic sparse logistic problem for Hogwild. Tier: real, injected, one deterministic simulation.",
    ),
    ch(
        10,
        "data-loading-at-scale",
        "Data Loading at Scale",
        "lesson",
        15,
        "A worker spends half its time waiting for data while every loss curve looks healthy. Then we give three "
        "loader "
        "processes the same stream, and the model trains on every window three times. Nothing complains. Data loading "
        "fails silently, so we measure it first.",
        [
            "Measuring a data stall",
            "Loader processes",
            "Who reads which shard",
            "Running out unevenly",
            "Prefetching",
            "Streaming and caching",
            "A cache that hits nothing",
            "Resuming mid-stream",
        ],
        ["input pipeline", "data stall", "shard assignment", "prefetching", "Little's law", "sequential flooding"],
        [
            "shard, shard manifest, token stream, shuffle buffer, stream state (B6 ch. 6)",
            "data cursor, resume drift (B6 ch. 13, recalled, not restaged)",
            "distributed sampler (ch. 6)",
            "uneven inputs (ch. 3)",
            "load imbalance (ch. 1)",
            "object store (ch. 11, forward)",
            "GPU (B7 ch. 3, reserved: a stall is more expensive there)",
        ],
        [
            "s01_shards: new file: write token shards from the sample corpus to a temporary directory with lab.shards"
            " if the sync freezes it (write_shards, ShardStream.for_rank), else in the step; print counts and a "
            "checksum",
            "s02_stall: time waiting against time training, per step. MEASURED",
            "s03_slow: injected read latency 5 ms per window; the stall grows; loss unchanged, which is the point. "
            "MEASURED",
            "s04_workers: DataLoader with num_workers 0, 1, 3 (the cap: four processes). MEASURED",
            "s05_dup: an IterableDataset with no worker split: the failure below; count how many times each window "
            "appears",
            "s06_split: get_worker_info, and rank times workers shard assignment; exact coverage count",
            "s07_uneven: shards of unequal size: one rank runs out first: the hang of ch. 3 again, by a new route",
            "s08_wrap: an endless stream with an explicit epoch counter; every window seen within one per epoch "
            "(count)",
            "s09_prefetch: a bounded queue; stall against queue depth; memory counted. MEASURED",
            "s10_little: workers needed = rate times latency: predict, then check against s09",
            "s11_cache: new file, simulated: an LRU cache in front of a slow tier at 50, 90, 110% of the dataset: the"
            " failure below",
            "s12_resume: recall Book 6's data cursor at ranks times loader processes: what each must save so that no "
            "window repeats (count); Book 6 stages the single-process failure and we do not repeat it",
            "tests: exact coverage for ranks x workers at several sizes; LRU on a cyclic scan hits 0 below full size,"
            " and on "
            "shuffled access hits in proportion; Little's law on a seeded queue; mutant: a shard assignment with rank"
            " ignored fails",
        ],
        [
            "wrong: every loader process yields the same data: effective data is a third, and the loss looks better "
            "than it should",
            "hangs: one rank runs out of data; the others wait in a collective",
            "wrong: a 90% LRU cache hits 0% on a cyclic scan; on a dashboard, a cache that 'is working' as storage",
        ],
        "Sizing the pipeline: rate, latency, burstiness. Named result: Little's law applied to a prefetch queue, the "
        "depth that "
        "keeps the stall below a target with variable read times. Check against a seeded simulation. Interview "
        "angles: finding a "
        "data stall, duplicate data bug, shard-worker assignment, where a cache goes.",
        [
            "Mohan et al. 2021, 'Analyzing and mitigating data stalls in DNN training', VLDB; arXiv id to check",
            "PyTorch DataLoader docs at 2.14: IterableDataset, get_worker_info, worker seeding",
            "Little 1961, Operations Research",
            "One public streaming library's docs (WebDataset or StreamingDataset), in a dated box",
        ],
        figures=[
            "schematic: disks to shards to ranks and loader processes, showing assignment",
            "chart: stall against queue depth (laptop, injected latency)",
            "chart: cache hit rate against cache size for cyclic and shuffled access (simulated)",
        ],
        data="Token shards derived from the sample corpus in a temporary directory, removed by the step. Tier: real, injected, simulated.",
    ),
    ch(
        11,
        "storage",
        "Storage",
        "lesson",
        15,
        "The same tokens, as one file and as twenty thousand small ones, on the same disk: the second is far slower. "
        "Then read "
        "the same bytes again and it is four thousand times faster, because a cache was answering and not the disk "
        "(Phase A "
        "scratch: 236 microseconds against 2.8 for a random 4 kB read). A storage benchmark mostly measures whether "
        "you noticed. "
        "Everything beyond one disk here is a labelled stand-in, with real prices from public tables.",
        [
            "The page cache, and how to get past it",
            "Sequential, random, small",
            "What POSIX promises",
            "Object stores",
            "Conditional writes",
            "Parallel file systems",
            "A checkpoint storm",
            "The storage bill",
        ],
        [
            "page cache",
            "small-file problem",
            "object store",
            "ranged read",
            "read-after-write consistency",
            "conditional write",
            "parallel file system",
            "striping",
            "metadata server",
            "checkpoint storm",
        ],
        [
            "shard (B6 ch. 6)",
            "Little's law, data stall (ch. 10)",
            "the cost model of a run (B7 ch. 27, reserved)",
            "exponential distribution (B1 ch. 17)",
            "checkpoint (B6 ch. 13)",
        ],
        [
            "s01_cold_warm: new file: 200 MB of random bytes; read cold (posix_fadvise DONTNEED, unprivileged, which "
            "Phase A scratch "
            "confirms works here), then warm. MEASURED",
            "s02_patterns: sequential, random 4 kB, cold and warm. MEASURED",
            "s03_small_files: 20,000 small files against one with an index: create, stat, read. MEASURED",
            "s04_index: a tar-like shard with an offset table, np.memmap; random windows",
            "s05_fsync: writing with and without fsync; the cost, and the meaning in the POSIX and Linux text. "
            "MEASURED",
            "s06_store: lab.objectstore, a labelled stand-in over a directory with injected per-request latency: put,"
            " get, list",
            "s07_ranged: whole-object get against a ranged read; requests counted",
            "s08_parallel: ranged gets with up to four processes; injected latency. MEASURED",
            "s09_no_rename: fake a rename as copy then delete, killed in between: the failure below",
            "s10_conditional: put_if_absent as the one thing a store can do atomically; used by ch. 12",
            "s11_pfs: new file, simulated: stripes over N servers and one metadata server, a queue; bandwidth against"
            " stripe count",
            "s12_storm: the same simulator with 1,000 clients opening at once: the storm below; then staggering",
            "s13_bill: storage, request and egress costs from a table of public prices for one month; a request-heavy"
            " layout against a shard layout",
            "tests: the stand-in's semantics (put is all-or-nothing, get after put returns the new bytes, "
            "put_if_absent is exclusive across "
            "processes); the PFS simulator at one client and no contention equals the arithmetic; bill arithmetic on "
            "fixed prices; mutant: put_if_absent without a lock fails a race test",
        ],
        [
            "wrong: a benchmark that re-reads a file it just wrote measures the page cache. Numbers look like a very "
            "fast disk",
            "wrong: copy-then-delete instead of rename: killed in between, both or neither is visible to a reader, "
            "and a listing shows a half-moved checkpoint",
            "hangs: in the simulator, a checkpoint storm: metadata queue time exceeds the worker's timeout, and a "
            "healthy run restarts itself",
            "wrong: a bill dominated by requests because the layout has too many small objects",
        ],
        "The bill for a petabyte: from a dated price table. Named result: the request-storage crossover, the object "
        "size below which a month's "
        "requests cost more than a month's storage, for a given read pattern. Interview angles: why one file a sample"
        " is bad, what you can rely on "
        "from an object store, striping, a checkpoint storm.",
        [
            "The pilot's ledger left these to this chapter: POSIX rename() atomicity (The Open Group), Linux fsync(2)"
            " and directory sync; "
            "object stores have no rename",
            "Linux posix_fadvise(2)",
            "S3 strong read-after-write consistency, AWS announcement Dec 2020; S3 conditional writes, Aug 2024, in a"
            " dated box; "
            "the same for Google Cloud Storage and Azure Blob, same standard for each",
            "Prices: S3 Standard, GCS Standard, Azure Hot: storage, requests, egress, each in a dated box with its "
            "region",
            "Lustre manual: striping and metadata servers; one public description of a large ML cluster's storage, if"
            " a primary source exists",
        ],
        figures=[
            "chart: read time per pattern, cold and warm (log y, laptop)",
            "schematic: POSIX file, object store and parallel file system: who holds what, and what is atomic",
            "chart: bandwidth against stripe count, and metadata queue against clients (simulated)",
            "chart: monthly bill against object size (from a dated price table)",
        ],
        lab=[
            "lab/objectstore.py: LocalObjectStore(root, latency=0.0): put(key, data), get(key, start=None, end=None),"
            " list(prefix), "
            "delete(key), put_if_absent(key, data) -> bool, .stats: a labelled stand-in over a directory, for ch. 12,"
            " 13 and 26"
        ],
        data="Random bytes in a temporary directory, at most 400 MB, removed by the step, by name. Tier: real for one disk, "
        "injected for the stand-in, simulated for parallel file systems, cited for prices.",
    ),
    ch(
        12,
        "distributed-checkpoints",
        "Distributed Checkpoints",
        "lesson",
        16,
        "Rank 2 dies while saving. The directory holds four shard files, and a restart loads them without a word: two"
        " from step "
        "300, two from step 200. The run continues, and the loss jumps only slightly. A checkpoint made of many files"
        " can be wrong "
        "in a way a checkpoint made of one cannot. We build the protocol that prevents it, and restart on a different"
        " number of workers.",
        [
            "From one file to many",
            "A checkpoint from two different steps",
            "A manifest and a marker written last",
            "Which checkpoint is complete",
            "Bad bytes",
            "Resharding on restart",
            "The library",
            "Saving without stopping",
            "On an object store",
            "What to keep",
        ],
        [
            "sharded checkpoint",
            "checkpoint manifest",
            "commit marker",
            "resharding",
            "asynchronous checkpointing",
            "retention policy",
        ],
        [
            "checkpoint, restart test, reproducible run (B6 ch. 13)",
            "fully sharded data parallelism (ch. 4)",
            "all-gather, barrier (ch. 2)",
            "object store, conditional write, read-after-write consistency (ch. 11)",
            "atomic replacement, complete training state (ch. 14, forward: the pilot owns them; no pair here, and no "
            "rename in this protocol)",
        ],
        [
            "NOTE: code/lab/trainer.py and code/lab/ddp.py hold no checkpoint code, whatever the run file says, so "
            "this chapter writes its "
            "own, in steps and then lab/distckpt.py. The single-process save and the restart test are Book 6 ch. 13's"
            " (lab/checkpoint.py, proposed): recall in a sentence, and "
            "use its TrainState for the unsharded part (step, generator, cursor) if the sync freezes it",
            "s01_sharded_model: new file: four ranks each hold one slice of each weight (ch. 4's sharded form, on "
            "lab.collectives, or "
            "fully_shard): train 100 steps; a hash of the gathered weights as target",
            "s02_save_shards: each rank writes shard-r.pt into one directory, overwriting. Load at the same world: "
            "same hash",
            "s03_mixed: rank 2 killed mid-save at step 300: the failure below: the loaded hash is neither run's",
            "s04_step_dirs: one directory per step; rank 2's shard is missing; a restart must decide. It crashes on a"
            " missing file: better",
            "s05_marker: a checkpoint manifest (shard list, sizes, checksums, world, global shapes) and a marker "
            "written last by rank 0 after a barrier",
            "s06_latest: latest_complete: step 300 has no marker, so step 200 loads; the target hash is reached on "
            "rerun",
            "s07_marker_early: rank 0 writes the marker without the barrier: the failure below, with a kill to expose"
            " it",
            "s08_checksum: one flipped byte in a shard: caught by the manifest, and a clear error instead of a "
            "strange loss",
            "s09_reshard_naive: load a four-rank checkpoint on two ranks: the shape crash below",
            "s10_reshard: global shapes and offsets in the manifest; load_resharded for 4 to 2, 2 to 4, 4 to 3: the "
            "gathered hash is "
            "equal, and the next step's loss on the same batch equals within rounding",
            "s11_library: torch.distributed.checkpoint with fully_shard: 4 to 2 to 1. Phase A scratch: works on CPU, "
            "files .metadata and __r_0.distcp, "
            "same loss at each world. Read the files it writes against our manifest",
            "s12_async: save in a thread while training goes on, with no snapshot: the failure below: the saved hash "
            "matches no step",
            "s13_snapshot: copy first, then write in the background; stall against synchronous save, and against "
            "world. MEASURED",
            "s14_store: the same protocol on lab.objectstore with put_if_absent for the marker; no rename anywhere",
            "s15_retention: delete old checkpoints; deleting before the new marker exists loses both: kill in that "
            "window; the order that survives",
            "tests: kill at each named point in the save and always recover a complete checkpoint; resharding round "
            "trip at world 4, 3, 2, 1 equal by hash; "
            "mutants: a marker written before the barrier, a marker not checked on load, and a resharding offset off "
            "by one must each fail",
        ],
        [
            "wrong: shards from two different steps load silently. The loss is plausible, and the hash is the only "
            "witness",
            "wrong: a marker written before all shards are durable: complete by every check, missing data on restart",
            "crashes: load on another world size: size mismatch; the good kind",
            "wrong: asynchronous save with no snapshot: weights written while the optimiser changes them; a state no "
            "step ever had",
            "wrong: old checkpoint deleted first; a kill in that window leaves nothing",
        ],
        "The tear probability: N writers, write time t, failure rate per machine. Named result: the tear probability "
        "1 - exp(-N t / m) "
        "of a save, its growth with N, what the marker buys, and how many checkpoints to retain so that a loss of k "
        "is survivable. Interview "
        "angles: what makes a sharded checkpoint complete, resharding, async saving, deleting safely. The pilot's "
        "interview 7 asks the object-store "
        "design: do not repeat it; ask about the failure windows.",
        [
            "torch.distributed.checkpoint docs at 2.14: save, load, resharding behaviour, file names",
            "Orbax docs, and the JAX side, in a dated box",
            "The pilot's ledger left object-store rename and marker conventions here and to ch. 11; S3 conditional "
            "write row shared with ch. 11",
            "One public write-up of checkpoint size and time in a large run, record, if one exists with a primary "
            "source",
        ],
        figures=[
            "schematic: the directory after each kill, by step, as in the pilot's atomic figure, without using its "
            "term",
            "schematic: resharding four slices to three, with offsets",
            "chart: stall against world, synchronous and snapshot (laptop)",
            "chart: the tear probability against N (formula, checked by simulation)",
        ],
        lab=[
            "lab/distckpt.py: save_shard(root, step, rank, tensors, extra=None, store=None); commit(group, root, "
            "step, layout, store=None); "
            "latest_complete(root, store=None) -> int | None; load_resharded(root, step, rank, world, store=None) -> "
            "dict; prune(root, keep=2, store=None). "
            "New: the frozen lab files hold no checkpoint code. Wraps lab.checkpoint.TrainState (Book 6) if frozen, "
            "and needs no rename"
        ],
        data="Sample corpus, TinyGPT d=32 or the sharded blocks of ch. 4. Tier: real and injected (kills). Temporary directories only.",
    ),
    ch(
        13,
        "elastic-and-fault-tolerant-training",
        "Elastic and Fault-Tolerant Training",
        "lesson",
        16,
        "A worker dies at step 250. Our launcher restarts everyone, three times, reports success, and burns four "
        "times the compute, "
        "because nobody told the trainer to load anything. We then build what large runs do: detection that does not "
        "depend on "
        "a closed socket, a policy for when to stop trying, and a group that can continue with fewer machines.",
        [
            "Noticing a failure",
            "A heartbeat that a watchdog reads",
            "A heartbeat that lies",
            "Restarting everyone",
            "Restart policies",
            "A crash loop",
            "Rendezvous",
            "Continuing with fewer workers",
            "Designing for failure",
        ],
        [
            "heartbeat",
            "watchdog",
            "restart policy",
            "gang restart",
            "restart budget",
            "exponential backoff",
            "crash loop",
            "rendezvous",
            "elastic training",
        ],
        [
            "checkpoint, restart test (B6 ch. 13)",
            "sharded checkpoint, resharding, commit marker (ch. 12)",
            "peer loss (ch. 7)",
            "exponential distribution (B1 ch. 17)",
            "mean time between failures (ch. 14's M, recalled forward in a sentence)",
            "linear scaling rule (ch. 8)",
        ],
        [
            "PILOT CONTRACT: ch. 14 builds its own supervisor from nothing and stages SIGSTOP on its sockets. This "
            "chapter uses the launcher "
            "first, then a heartbeat, and must leave that build fresh. It stops at a budget counted in attempts: "
            "exercise 8 of ch. 14 asks for the rule that counts progress",
            "s01_torchrun: torch.distributed.run, two workers, a real run; the environment it sets",
            "s02_kill_one: default policy: one death, and the launcher ends the world; its report, read line by line",
            "s03_restarts: --max-restarts. Phase A risk: in two trials the second attempt died with 'Gloo "
            "connectFullMesh failed ... Connection refused' "
            "under env:// on loopback. Try init_method tcp:// with a fresh port per TORCHELASTIC_RESTART_COUNT. If it"
            " stays broken: print the real "
            "failure as a crashes box, report it, and continue on our own launcher (below), which is what later "
            "chapters use anyway",
            "s04_from_zero: restarts with no load: the failure below; the step counter proves it",
            "s05_resume: load through lab.distckpt on restart; compute spent against steps of progress",
            "s06_heartbeat: every worker writes step and time to a small file; a watchdog process reads; a freeze is "
            "noticed in a known delay",
            "s07_liar: a heartbeat thread that keeps writing while the training loop is stuck: the failure below",
            "s08_progress_beat: the beat carries the step counter and comes from the loop; the same freeze is caught",
            "s09_delay: detection delay against false alarms, as the beat interval and threshold vary, with injected "
            "slow steps. MEASURED",
            "s10_poison: a batch that crashes at step 412 every time: restart for ever: the failure below",
            "s11_budget: maximum attempts, then stop and page; backoff with jitter; total time as a table",
            "s12_rendezvous: a small rendezvous over a file or socket: who is here, generation number, new ranks; a "
            "late joiner waits for the next generation",
            "s13_shrink: four workers, one lost, three continue from a resharded checkpoint, with the global batch "
            "held fixed. Use a global batch of 24, "
            "because 32 does not divide by three; show what a batch of 32/3 does to global_batch as a small crash",
            "s14_cost: new file, simulated: lost compute for gang restart and elastic shrink, at several failure "
            "rates; the fuller comparison stays with ch. 21",
            "tests: a heartbeat watchdog catches a frozen loop in bounded delay, and not a slow healthy one (seeded "
            "timings, tolerant); budget and backoff arithmetic; "
            "shrink's final loss within a tolerance, and its weights differ from the unbroken run's (an elastic run "
            "is not expected to match); "
            "mutants: a beat from a thread must fail the frozen-loop test, a restart with no load must fail the "
            "progress test",
        ],
        [
            "wrong: restarted from zero: exit code 0, success in the log, and four times the compute. The same broken"
            " trainer the pilot's fifth condition catches, seen from the launcher's side",
            "wrong: a heartbeat from a thread stays green while the loop has stopped",
            "hangs: a crash loop; nobody crashes for good, and the run never ends",
            "crashes: the launcher's own restart failure, if s03 stays broken: printed as it is",
        ],
        "The give-up rule: failures are transient with probability q or poison. After k consecutive failures at the "
        "same step, Bayes gives the "
        "chance of poison; each restart costs r and a stuck run costs a rate. Named result: the give-up rule, the k "
        "at which to stop and page, with a backoff bill. "
        "Interview angles: detection without closed sockets, restart policies, what elastic training changes (batch, "
        "rate, data), why heartbeats lie.",
        [
            "torchrun and torchelastic docs at 2.14: --max-restarts, rendezvous, environment, --nnodes min:max, "
            "membership changes",
            "Google SRE book on backoff and retries; AWS Builders' Library on exponential backoff and jitter; same "
            "standard for both",
            "One public record of restart policy in a large run, if a primary source exists; the OPT row is the "
            "pilot's and may be recalled",
        ],
        figures=[
            "schematic: launcher, workers and watchdog, with what each can see",
            "chart: detection delay against false-alarm rate (injected)",
            "chart: time to finish against attempts with backoff and a poison batch",
            "schematic: rendezvous generations with a worker leaving and one joining",
        ],
        lab=[
            "lab/supervise.py: Heartbeat(path, every).beat(step); Watchdog(paths, limit).silent() -> list[int]; "
            "RestartPolicy(max_attempts, base, cap, jitter, seed).next_delay(attempt) -> float | None; "
            "rendezvous(path, rank_hint, min_world, max_world, timeout) -> (rank, world, generation)"
        ],
        data="Sample corpus, TinyGPT d=32. Tier: real, injected (kills, freezes), one labelled simulation.",
    ),
    ch(
        14,
        "project-a-fault-tolerant-trainer",
        "Project: A Fault-Tolerant Trainer",
        "project",
        20,
        "Four kills, one during a write; the final weights match an untouched run bit for bit. (Pilot, written and "
        "reviewed.)",
        ["The goal and the acceptance test", "Stages 1-7", "How often to save", "What this does not prove"],
        ["Young's interval"],
        [
            "collectives (ch. 2)",
            "DDP from scratch (ch. 7)",
            "sharded saving and the marker (ch. 12)",
            "restart policies, heartbeats (ch. 13)",
            "TinyGPT, corpus (B5 ch. 7)",
            "silent data corruption (ch. 18, forward)",
            "cluster simulator (ch. 21, forward)",
        ],
        [
            "The pilot as written: s01-s10 under code/distributed/14-project-a-fault-tolerant-trainer; do not reread "
            "unless a neighbour changes it"
        ],
        ["crashes: a torn checkpoint", "wrong: weights only", "hangs: a frozen worker"],
        "The square-root tax: overhead about sqrt(2CN/m). Written.",
        ["See this chapter's ledger, already full (F1-F7)"],
        figures=["written: parts, atomic save, timeline, overhead chart"],
        data="Sample corpus. Written.",
    ),
]

PART_CLUSTER = [
    ch(
        15,
        "slurm",
        "Slurm",
        "lesson",
        15,
        "A job script tells Slurm it has failed, or it does not: this one ends with `echo done`, so a crashed trainer "
        "reports COMPLETED. Another traps the warning signal and saves nothing, since bash runs a trap only when its "
        "foreground "
        "child has finished. Both failures are bash and happen here for real. We have no cluster, so the scheduler "
        "around them is a labelled stand-in, "
        "and every claim about real Slurm carries a row from its documentation.",
        [
            "What we can and cannot run here",
            "A job script",
            "Allocations and tasks",
            "Starting a real group",
            "The queue",
            "The time limit and its warning",
            "Requeue and a long run in segments",
            "Arrays and dependencies",
            "A job script that behaves",
        ],
        [
            "job script",
            "allocation",
            "cluster partition",
            "job step",
            "walltime limit",
            "requeue",
            "job array",
            "job dependency",
        ],
        [
            "rank, world size (ch. 2)",
            "lab.ddp, peer loss (ch. 7)",
            "sharded checkpoint (ch. 12)",
            "restart budget (ch. 13)",
            "backfill scheduling (ch. 17, forward)",
            "GPU (B7 ch. 3, reserved)",
            "performance model (B7 ch. 24, reserved)",
        ],
        [
            "HONEST APPROACH: no sbatch on this machine and none on a reader's laptop. lab/minislurm.py is a teaching"
            " stand-in of about 200 lines: it parses a subset of #SBATCH, "
            "keeps a queue over virtual nodes (at most four tasks at once), sets the documented SLURM_ variables, and"
            " runs each job script through real bash and real processes. "
            "Every output of it starts with the line 'minislurm: a teaching stand-in, not Slurm'. Real: bash, "
            "signals, exit codes, processes. Modelled: queueing, nodes, accounting. "
            "A table in the chapter sets out what the stand-in imitates and what it leaves out. Real Slurm would run "
            "these scripts, but we have not checked that unless the main session supplies a transcript",
            "s01_script.sh: a job script; bash -n; run it directly first, as plain bash",
            "s02_sbatch.sh: submit to the stand-in; the environment the script sees",
            "s03_no_srun.sh: --ntasks=4 and a bare python trainer on lab.ddp: one task, rank 0 alone in accept: the "
            "failure below, ended by the stand-in's time limit",
            "s04_srun.sh: srun starts four tasks, rank from SLURM_PROCID, rank 0's address from the node list; the "
            "run completes",
            "s05_both_rank0.sh: rank read from a variable that is not set: all claim rank 0: the bind crash below",
            "s06_echo_done.sh: a crash followed by echo: exit code 0: the failure below; set -euo pipefail, and the "
            "exit code passed on",
            "s07_queue.py: three jobs on four tasks; start order, wait times; squeue-like output",
            "s08_limit.sh: --time reached: SIGTERM then SIGKILL after the grace period: work since the last save is "
            "lost",
            "s09_trap_foreground.sh: --signal=B:USR1@10 with a trap and a foreground python: the failure below. Phase"
            " A scratch: the trap ran only after the child had finished",
            "s10_trap_wait.sh: python in the background, wait, forward the signal to the trainer; it saves, and the "
            "script exits on purpose",
            "s11_requeue.sh: --requeue: a second start; SLURM_RESTART_COUNT; resume from the checkpoint; a long run "
            "finished in segments",
            "s12_array.sh: --array=0-3 with %2: a small sweep",
            "s13_dependency.py: afterok chain; one job fails; what is left waiting",
            "s14_accounting.py: sacct-style table for all of this: wait, run, state, exit code; useful against "
            "allocated CPU-seconds",
            "tests: the stand-in's parser on documented option forms, its environment names, signal order and "
            "exit-state mapping; bash behaviours asserted for real; "
            "mutants: echo after a crash reports failure only with the fix; a trap without wait fails the "
            "save-before-kill test",
        ],
        [
            "hangs: --ntasks=4 and no srun: rank 0 waits for three peers that were never started",
            "crashes: every task thinks it is rank 0: Address already in use (real)",
            "wrong: `echo done` at the end: a crashed trainer is COMPLETED (real bash exit code; state mapped by the "
            "stand-in as documented)",
            "wrong: the trap never runs in time, so the warning buys nothing (real bash)",
        ],
        "The signal lead: save times have a tail; the warning arrives L seconds before the kill. Named result: the "
        "signal lead rule, the L that bounds the chance of a lost save for a measured save "
        "distribution, and the number of segments for a long run with a wait between each. Interview angles: job "
        "script failures, srun against sbatch, how a run survives a time limit, what an allocation is.",
        [
            "SchedMD docs: sbatch (--signal, --time, --requeue, --array, --dependency), srun, output environment "
            "variables, KillWait, job exit codes, job states, scontrol show hostnames; each row with what the "
            "stand-in copies",
            "bash manual: 'Signals' section on traps and foreground commands; set -e, pipefail",
            "One record of Slurm's use on large ML clusters, in a dated box, from a primary source",
            "NVIDIA's acquisition of SchedMD, if it is confirmed and relevant, in a dated box; Slurm's licence",
        ],
        figures=[
            "schematic: sbatch, allocation, srun, tasks on nodes",
            "schematic: the time limit: signal, grace, kill, with what a good script does at each",
            "chart: wait time and start order for a small queue (stand-in, labelled simulated)",
        ],
        lab=[
            "lab/minislurm.py: a labelled stand-in: `python -m lab.minislurm sbatch|squeue|sacct|scancel`, and srun "
            "as a module command; uses lab/schedsim.py"
        ],
        data="Sample corpus for the trainer. Tier: bash and processes real; scheduler simulated. No real Slurm: the chapter says plainly that its scripts were not run on one (sync item 9).",
    ),
    ch(
        16,
        "kubernetes-for-training",
        "Kubernetes for Training",
        "lesson",
        15,
        "Two training jobs, four pods each, six free slots. The default scheduler places pods one at a time, each job"
        " gets three, and "
        "neither can start. Nobody has failed, and the cluster looks 100% allocated. Kubernetes was built for "
        "services, and this chapter "
        "is about the gap. We run it on a labelled simulator with no cluster behind it, and check our manifests "
        "against the published schema.",
        [
            "What we can and cannot run here",
            "Objects and controllers",
            "The reconcile loop",
            "Pods one at a time",
            "Gangs",
            "Rank from an index",
            "One pod dies",
            "Requests, limits and being killed",
            "What it adds and costs",
            "Against Slurm",
        ],
        ["pod", "controller", "reconcile loop", "gang scheduling", "indexed job", "resource request"],
        [
            "job script, allocation, requeue (ch. 15)",
            "rank, world size (ch. 2)",
            "gang restart (ch. 13)",
            "preemption (ch. 17, forward)",
            "autoscaling (B10 ch. 15, forward)",
            "GPU (B7 ch. 3, reserved)",
        ],
        [
            "HONEST APPROACH: no kubectl, kind or container runtime here, and none is needed. lab/kubesim.py is a "
            "labelled simulator of about 250 lines: API objects as dictionaries read from YAML, controllers as "
            "explicit reconcile loops with a tick, a pod-at-a-time scheduler, an event log. Each output starts "
            "'kubesim: a teaching simulator, not Kubernetes'. Manifests are checked for field names and types "
            "against a small table written by hand from the API reference pages, so that they are real manifests. At "
            "two points it starts real processes for pods: at most four, on lab.ddp. "
            "A reader with a cluster can apply the printed manifests, and we say that we did not",
            "s01_objects: new file: nodes and a Pod manifest; the schema check, then a bad field caught",
            "s02_reconcile: a controller that keeps a desired count; delete a pod, the controller recreates it, tick "
            "by tick",
            "s03_scheduler: place pods one at a time on nodes with slots",
            "s04_deadlock: the failure below: two half-placed jobs",
            "s05_gang: all-or-nothing placement; the same two jobs now run in turn",
            "s06_indexed: an Indexed Job with a headless Service: JOB_COMPLETION_INDEX as rank; real processes run "
            "lab.ddp",
            "s07_one_dies: one pod killed; the default Job policy replaces it alone; its peers are in a group that no"
            " longer exists: the failure below (real sockets in real processes)",
            "s08_restart_all: a failure policy that restarts the whole gang, in the manner of JobSet; resume from a "
            "checkpoint",
            "s09_oom: memory limit reached: OOMKilled in the event log, in the simulator; requests against limits",
            "s10_priority: a priority class evicts a training gang; lost work; a save window",
            "s11_startup: gang start time with image pulls on N nodes, as the maximum of N draws: straggling start, "
            "simulated",
            "s12_overhead: API objects and watch events per job against nodes, simulated; a record from a public "
            "write-up in a dated box",
            "s13_side_by_side: the same training job as a job script and as a manifest; what each gives you",
            "tests: reconcile converges from any state in the test set; gang never places partial; pod-at-a-time "
            "deadlocks on the planted input; "
            "schema check accepts the printed manifests and rejects a planted bad field; mutants: a gang scheduler "
            "that commits before it checks must fail",
        ],
        [
            "hangs: two half-placed gangs, in the simulator, and a dashboard that says the cluster is busy",
            "hangs: one replaced pod and three peers stuck on a dead group (real processes, with a timeout)",
            "wrong: a cluster at 100% allocation doing nothing",
            "crashes: OOMKilled, in the simulator: exit code 137 as documented",
        ],
        "The half-placed gang: k jobs of size g on S slots, placed pod by pod in random order. Named result: the "
        "chance of deadlock, by exact counting at small sizes and by simulation at larger ones, "
        "and the utilisation a gang scheduler recovers. Interview angles: why default scheduling fails for training, "
        "rank assignment, what a pod failure means for a group, Kubernetes against Slurm for a given team.",
        [
            "Kubernetes docs: Pod, Job, Indexed completion mode, Pod failure policy, backoffLimit, resource requests "
            "and limits, priority and preemption, headless Service, OOMKilled; the API reference pages (read, not "
            "downloaded as a dataset)",
            "Gang scheduling status in current Kubernetes, in a dated box; Kueue, Volcano, JobSet and the "
            "coscheduling plugin, in the same box; Kubeflow Trainer",
            "OpenAI, 'Scaling Kubernetes to 7,500 nodes', record in a dated box with a ledger row; another lab's or "
            "cloud provider's equivalent to keep the standard even",
        ],
        figures=[
            "schematic: API server, controller and scheduler, and the reconcile loop",
            "schematic: the two half-placed gangs on six slots, then the gang-scheduled order",
            "chart: deadlock probability against load (simulated)",
            "chart: gang start time against nodes (simulated)",
        ],
        lab=[
            "lab/kubesim.py: a labelled simulator: Cluster(nodes), apply(manifest), tick(), events(), with Scheduler "
            "classes pod_at_a_time and gang; uses lab/schedsim.py; a derived field table in "
            "data/distributed/k8s_fields.json"
        ],
        data="DATA RULE 2026-11-05: no download of any kind. The field table is written by hand from the Kubernetes API reference pages read for fact-checking, each field with a ledger row. Tier: simulated, with real processes at two points. "
        "PyYAML is installed and pinned (sync).",
    ),
    ch(
        17,
        "scheduling-a-shared-cluster",
        "Scheduling a Shared Cluster",
        "lesson",
        15,
        "A cluster reports 95% utilisation. In the same week a third of what was allocated did no useful work, a "
        "large job waited nine days behind small ones, and 40 free accelerators could not "
        "start a job that needed 32. All numbers here are from a simulator, and what is honest about them is the "
        "method: each policy against each mechanism, on the same seeded workload.",
        [
            "A simulator of a queue",
            "What FIFO does to a large job",
            "Backfill",
            "When estimates are wrong",
            "Priorities and fair share",
            "Preemption and what it costs",
            "Fragmentation",
            "Utilisation numbers that mislead",
        ],
        [
            "discrete-event simulation",
            "backfill scheduling",
            "preemption",
            "external fragmentation",
            "fair share",
            "dominant resource fairness",
            "allocation rate",
            "useful utilisation",
        ],
        [
            "job array, allocation (ch. 15)",
            "gang scheduling (ch. 16)",
            "exponential distribution (B1 ch. 17)",
            "data stall (ch. 10)",
            "standard error (B1 ch. 20)",
            "Young's interval (ch. 14, for the cost of preemption)",
            "scheduling and fairness in serving (B10 ch. 11, forward: a different problem)",
        ],
        [
            "s01_events: new file: lab.schedsim from nothing: an event queue, a clock, a job starting and ending",
            "s02_workload: a seeded job mix: sizes, runtimes, arrivals; print its summary; heavy-tailed sizes",
            "s03_fifo: FIFO on 64 slots; mean and tail wait; large job against small",
            "s04_backfill: EASY backfill with a reservation for the head of the queue",
            "s05_bad_estimates: runtime requests off by a factor: the effect on backfill, by the sweep",
            "s06_priorities: strict priority: starvation: the failure below",
            "s07_fair_share: usage-decayed fair share across three teams",
            "s08_preempt: preemption, with lost work and restart: useful against allocated",
            "s09_save_window: preemption with a save window, from ch. 14's cost",
            "s10_fragment: nodes of 8: 40 free and no 32-slot gang possible: the failure below; a placement policy "
            "that compacts",
            "s11_utilisation: allocation rate against useful utilisation with a stall from ch. 10 and idle "
            "reservations: the failure below",
            "s12_drf: two resources: dominant resource fairness on a small example, and a check against its stated "
            "properties",
            "s13_compare: every policy on common random numbers over 20 seeds; ablate each mechanism in turn",
            "tests: event order; conservation (every job finishes once, no over-allocation); FIFO equals arithmetic "
            "on a tiny case; backfill never delays the reservation; DRF example from the paper; "
            "mutants: backfill that ignores the reservation fails; a stability test that repeats the compare under 2 "
            "other seeds",
        ],
        [
            "wrong: 'we are at 95%': allocation rate, read as useful work",
            "hangs: a low-priority job starves for ever under strict priority (in the simulator, by a deadline)",
            "wrong: enough free slots in total, none in one place",
            "wrong: preemption raises the allocation rate and lowers what is done",
        ],
        "Tetris in a training cluster: job sizes and node size. Named result: the fragmentation loss: the fraction of"
        " slots unusable by the next job in the queue, derived for a two-size mix and simulated for a realistic one. "
        "Interview angles: reading utilisation, backfill, preemption cost, fair share, designing a queue for a mixed "
        "team.",
        [
            "Lifka 1995, EASY backfill, or Mu'alem and Feitelson 2001",
            "Ghodsi et al. 2011, Dominant Resource Fairness, NSDI",
            "Jeon et al. 2019, multi-tenant GPU clusters, USENIX ATC (Philly traces): a record, and a description only",
            "Verma et al. 2015, Borg, EuroSys",
            "Singularity, arXiv:2202.07848",
            "Slurm's multifactor priority and fair-tree docs",
        ],
        figures=[
            "chart: wait time CDF by policy (simulated)",
            "chart: allocation rate against useful utilisation by policy (simulated)",
            "schematic: fragmented nodes with 40 free slots",
            "chart: backfill's gain against estimate error (simulated)",
        ],
        lab=[
            "lab/schedsim.py: Event loop and policies: Job(id, size, runtime, requested, team, arrival); "
            "workload(seed, n, ...); simulate(jobs, slots, policy) -> Result; policies fifo, backfill, priority, "
            "fair_share, preemptive. "
            "Introduced for ch. 15's stand-in in a first small form, and taught here as code"
        ],
        data="Generated, seeded workload, its shape justified from published descriptions with ledger rows. No public trace is downloaded (data rule, 2026-11-05). Tier: simulated.",
    ),
    ch(
        18,
        "failure-modes-at-scale",
        "Failure Modes at Scale",
        "lesson",
        16,
        "One bit flips in one gradient on one rank at step 300. No crash, no NaN. All four ranks agree. The pilot's "
        "agree passes, and the loss looks ordinary. We have an unbroken twin to compare with, and "
        "a real run does not. So we learn to find the machine by other means, in a real run of four with injected "
        "faults, then in a simulated thousand.",
        [
            "A slow machine",
            "Finding it from the wait",
            "Tails grow with scale",
            "A flaky link",
            "Silent corruption",
            "What a flipped bit does",
            "Canaries",
            "Redundant execution",
            "Replaying to find the machine",
        ],
        [
            "straggler",
            "tail latency",
            "flaky link",
            "silent data corruption",
            "mercurial core",
            "canary workload",
            "redundant execution",
        ],
        [
            "fingerprint, bit-identical (B6 ch. 13)",
            "all-reduce (ch. 2)",
            "peer loss (ch. 7)",
            "checkpoint (B6 ch. 13)",
            "complete training state (B6 ch. 13)",
            "exponential distribution (B1 ch. 17)",
            "gradient norm (B3 ch. 14)",
            "floating-point number, NaN, overflow (B1 ch. 1)",
        ],
        [
            "s01_slow: four ranks, one with injected 30% extra compute: the whole run's step time. MEASURED",
            "s02_find: per-rank wait in the all-reduce: the fast ranks wait, and the slow one does not: invert to "
            "find it. MEASURED",
            "s03_max_of_n: new file, simulated: step time as the maximum of N draws, for light and heavy tails, N to "
            "10,000",
            "s04_hedge: a backup or dropped-worker scheme in the simulator, and why synchronous training can rarely "
            "use it",
            "s05_flaky: an injected link: a socket wrapper that adds 200 ms with probability p on one pair; tail of "
            "the step time. MEASURED",
            "s06_ping: an all-pairs latency matrix on the mesh of ch. 2; the bad pair stands out. MEASURED",
            "s07_flip: one bit in one gradient value at step 300: the failure below: agree passes, target differs",
            "s08_bit_position: sweep bit position and step: effect on final loss by exponent, sign, mantissa: the "
            "chart. A second seed before any rule",
            "s09_canary: a fixed computation run by each rank, hashed, compared: only the bad rank differs, when the "
            "fault is persistent",
            "s10_intermittent: fault with probability 1e-3 per step: canaries miss it: the failure below",
            "s11_redundant: pairs of ranks compute the same batch and compare: catches it, costs half the machines",
            "s12_replay: from a saved checkpoint, rerun the interval with ranks moved; bisect to the first differing "
            "step, then to the rank",
            "s13_scale: new file, simulated: 1,000 workers with a stated assumed rate; time to detect by each method,"
            " labelled as assumed",
            "tests: inversion finds the planted rank across seeds; canary finds a persistent fault and misses a rare "
            "one with the predicted chance; bisection finds the planted step; "
            "mutants: a wait metric that uses mean across ranks fails to localise",
        ],
        [
            "wrong: a flipped low mantissa bit: same-looking loss, all ranks agree",
            "nolearn: a flipped exponent bit: a spike or NaN, the lucky case",
            "wrong: canaries pass on a machine with an intermittent fault",
            "wrong: the mean step time hides one slow machine (recall forward to ch. 19)",
        ],
        "Find the one bad machine: N machines and a test that can run on a group. Named result: the group-testing "
        "bound, log2 N adaptive rounds for one fault, the cost of a test as a save-replay interval, against "
        "one-at-a-time, and how it fails with an intermittent fault. "
        "Interview angles: straggler diagnosis, silent corruption, what `all ranks agree` does not prove, finding a "
        "bad link.",
        [
            "Hochschild et al. 2021, 'Cores that don't count', HotOS",
            "Dixit et al. 2021, 'Silent data corruptions at scale', arXiv lead, check the id (2102.11245)",
            "Dean and Barroso 2013, 'The tail at scale', CACM",
            "Meta 'Detecting silent errors in the wild' 2022, arXiv lead, check",
            "Public rates in dated boxes, each with its source",
        ],
        papers=[
            "Cores that Don't Count (HotOS 2021): what is a mercurial core; reproduce the detection logic with an "
            "injected fault",
            "Silent Data Corruptions at Scale (2021): the canary method; reproduce with an intermittent injected "
            "fault, and show what it misses",
        ],
        figures=[
            "chart: step time per rank and wait per rank (laptop, injected)",
            "chart: expected max of N against N, by tail (simulated)",
            "chart: effect of a flip by bit position (injected, two seeds)",
            "schematic: replay and bisect to a machine",
        ],
        data="Sample corpus, TinyGPT d=32. Tier: real with injected faults; simulated for the large worlds; rates cited or labelled assumed.",
    ),
    ch(
        19,
        "observability",
        "Observability",
        "lesson",
        15,
        "A dashboard shows mean step time flat at 210 ms for a thousand workers. One worker is at 900 ms and sets the"
        " pace for everyone, and the mean moved less than the noise. We build metrics, logs and traces for real "
        "ranks; since we have only four, "
        "a labelled emitter stands in for the thousand, so that we can see what each signal costs at that size.",
        [
            "Print, and what it costs",
            "Structured logs",
            "Metrics",
            "The mean and the tail",
            "Merging histograms",
            "Cardinality",
            "Traces",
            "Clocks that disagree",
            "Sampling",
        ],
        [
            "structured log",
            "telemetry metric",
            "metric cardinality",
            "histogram merge",
            "distributed trace",
            "span",
            "clock skew",
            "log sampling",
        ],
        [
            "straggler, tail latency (ch. 18)",
            "all-reduce (ch. 2)",
            "training throughput (B5 ch. 12)",
            "run log (B6 ch. 14)",
            "timeline, tracing profiler (B7 ch. 8, reserved: that profiler's traces are not these)",
            "NUMA (B7 ch. 23, reserved)",
            "monitoring for models in production (B15 ch. 8, forward)",
        ],
        [
            "s01_print: print per rank per step to a file: bytes per day at a thousand workers, by arithmetic; real "
            "cost per step. MEASURED",
            "s02_json: one JSON object per line, rank, step, phase; grep with jq-free Python",
            "s03_torn: multiple ranks appending to one file with big lines: real interleaving test; O_APPEND's "
            "guarantee, checked, or a file per rank",
            "s04_metrics: counter, gauge, fixed-bucket histogram in a small class",
            "s05_all_reduce_metrics: gather step time per rank via an all-reduce per step: its cost against the "
            "gradient's; reduce it to every N. MEASURED",
            "s06_mean_hides: a labelled emitter for 1,000 workers with one slow: mean, median, p99, max: the failure "
            "below",
            "s07_mean_of_p99: averaging the per-worker p99s: the failure below; merge histograms instead",
            "s08_cardinality: label sets per metric at scale: series count and storage per day, computed; a label "
            "with a run step in it",
            "s09_spans: spans for data, forward, backward, all-reduce, optimiser; written per rank",
            "s10_timeline: merged from four real ranks, into the CSV of a chart: who waited for whom. MEASURED",
            "s11_skew: inject a clock offset on one rank: a span ends before its cause begins: the failure below",
            "s12_offset: estimate the offset from an exchange; correct; bound the error",
            "s13_sampling: 1 in N and keep-the-slow sampling; chance of catching one bad worker within an hour",
            "tests: histogram merge is exact against the pooled data (by bucket); percentile arithmetic; offset "
            "estimator on seeded delays; sampling chance; mutant: a merge that averages buckets per worker fails",
        ],
        [
            "wrong: the mean hides one slow worker",
            "wrong: mean of p99s is not the p99",
            "wrong: spans that travel backwards in time from clock skew, read as a mystery",
            "crashes or hangs: a metrics collective inside `if rank == 0`; recall ch. 4's hang",
        ],
        "The telemetry budget: W workers, M metrics, rate f, bytes per point. Named result: the sampling budget, the "
        "smallest sampling rate that still catches one bad worker within a stated time, with the bytes it costs. "
        "Interview angles: what to log per worker, why percentiles do not average, how to find a slow rank from a "
        "dashboard, cardinality.",
        [
            "Sigelman et al. 2010, Dapper, Google technical report",
            "OpenTelemetry specification: trace, span, metric",
            "Prometheus docs: histograms, and the warning on aggregating quantiles; label cardinality",
            "Chrome trace event format",
            "Cristian 1989 or the NTP RFC 5905 for offset estimation",
            "Linux write(2) on O_APPEND",
        ],
        figures=[
            "chart: mean, p50, p99, max for 1,000 workers (simulated emitter)",
            "chart: a span timeline of four real ranks for a few steps (laptop)",
            "schematic: logs, metrics and traces, and what question each answers",
            "chart: chance of catching a bad worker against sampling rate",
        ],
        data="Sample corpus, TinyGPT d=32. Tier: real at four ranks; a labelled emitter for scale; bytes computed.",
    ),
    ch(
        20,
        "keeping-a-large-run-healthy",
        "Keeping a Large Run Healthy",
        "lesson",
        16,
        "Saturday, 03:10. The loss has spiked in a two-month run, and the last checkpoint may hold it. Continue, roll"
        " back or stop? This chapter is about making that decision with a stopwatch running. "
        "We have no large run: real ranks at small scale with injected faults for the drills, a simulator for the "
        "decisions, and two published logbooks read for what really happened, not reproduced.",
        [
            "What can go wrong during a run",
            "Alerts from symptoms",
            "Alert fatigue, measured",
            "A runbook as code",
            "A drill",
            "Rollback or ride it out",
            "Keeping known-good checkpoints",
            "Handover",
            "What logbooks show",
        ],
        [
            "symptom alert",
            "alert fatigue",
            "detection delay",
            "runbook",
            "game day",
            "rollback",
            "known-good checkpoint",
        ],
        [
            "heartbeat, watchdog, restart budget (ch. 13)",
            "retention policy, commit marker (ch. 12)",
            "straggler, silent data corruption (ch. 18)",
            "telemetry metric (ch. 19)",
            "fingerprint (B6 ch. 13)",
            "run log (B6 ch. 14)",
            "stall of a run, diagnosing the model from its charts (B6 ch. 15, the boundary: this chapter is the "
            "operational response)",
            "training logbook, run chronology (B6 ch. 25: only what touches operations here)",
            "SLO (B10 ch. 18, forward)",
        ],
        [
            "s01_log: a real four-rank run writing the structured log of ch. 19; a monitor reads it live, on "
            "lab.runlog.Watch if the sync freezes it",
            "s02_threshold: a threshold on the loss: fires on ordinary noise: the failure below; count of alerts per "
            "clean hour-equivalent",
            "s03_rules: multi-window rate, gradient norm and progress rules; false alarms and misses on a seeded set "
            "of clean and bad runs",
            "s04_progress: step counter stuck: catches ch. 14's freeze with a stated delay",
            "s05_roc: detection delay against false alarm rate, sweeping thresholds",
            "s06_runbook: a runbook as a function: alert in, checks and a recommended action out; a typed record of "
            "what it did",
            "s07_drill: real ranks: injected NaN from one rank at step N; the monitor stops the run, finds the last "
            "good checkpoint, resumes after cordoning that rank",
            "s08_poison_ckpt: retention keeps only the newest two, both saved after the fault began: the failure below",
            "s09_known_good: tag a checkpoint known good by a validation check before it may displace older ones; its"
            " cost",
            "s10_decide: new file, simulated: expected loss for continue, roll back, stop, with a chance that the "
            "spike is real",
            "s11_game_day: a scripted scenario file, a run with faults, and a score for the responder function",
            "s12_logbook: a table of events from a published logbook, read and coded by hand from the source with "
            "each row in the ledger; what share were hardware, and how long each took. Record, not reproduced",
            "tests: rule evaluation on seeded runs; drill ends with a resumed run whose weights match a clean run "
            "from the same known-good point; decision arithmetic; mutants: a monitor reading only rank 0 must miss a "
            "fault on rank 3",
        ],
        [
            "wrong: an alert threshold set on one good run fires all week, and gets muted",
            "wrong: the newest two checkpoints both hold the fault",
            "nolearn: a NaN from one rank propagates through the all-reduce to all, unless the drill stops it",
            "hangs: a monitor waiting on a rank that has stopped",
        ],
        "Rollback or ride it out: a spike may be real with probability p, a rollback costs T since the last known "
        "good, riding out costs D if it was real. Named result: the rollback rule, the p above which to roll back, "
        "with detection delay in the sum. "
        "Interview angles: designing alerts, what to do at 03:10, keeping checkpoints that can be trusted, what you "
        "would automate.",
        [
            "OPT logbook in the metaseq repository (row F5 of ch. 14; read events here)",
            "BLOOM training chronicles in the bigscience repository, public; check licence and URL",
            "Google SRE book: monitoring, symptom against cause, alerting on burn rate, handover",
            "Google SRE: game days (DiRT), or AWS Well-Architected, same standard for both",
        ],
        figures=[
            "chart: detection delay against false alarm rate, by rule",
            "schematic: a runbook's decision tree for one alert",
            "chart: events in a public logbook by kind (record, coded by us)",
            "chart: the rollback decision against p and T",
        ],
        data="Sample corpus for the drills. Logbook events are coded by hand while reading the published logbooks for fact-checking, each with a ledger row; no file is downloaded. Tier: real, injected, simulated, record.",
    ),
    ch(
        21,
        "project-a-cluster-simulator",
        "Project: A Cluster Simulator",
        "project",
        20,
        "Two checkpoint policies on one simulated cluster with one sequence of failures: the first loses about three "
        "times the compute (the run decides the ratio). Before believing that, the simulator must first reproduce the"
        " "
        "exact formula of ch. 14's weekend problem. Then failures stop being tidy: racks, infant mortality, a bad "
        "machine that fails again.",
        [
            "The acceptance test",
            "Stage 1: an event loop",
            "Stage 2: machines that fail",
            "Stage 3: a job that saves",
            "Stage 4: matching the formula",
            "Stage 5: racks",
            "Stage 6: failures that are not memoryless",
            "Stage 7: a machine that keeps failing",
            "Stage 8: two levels of checkpoint",
            "The comparison",
            "What this does not prove",
        ],
        ["lost compute", "correlated failure", "cordon", "multi-level checkpointing", "hot spare"],
        [
            "Young's interval, the exact overhead formula (ch. 14)", "fingerprint (B6 ch. 13)",
            "discrete-event simulation (ch. 17)",
            "restart policy (ch. 13)",
            "tear probability (ch. 12's problem)",
            "memorylessness, exponential distribution, Poisson process (B1 ch. 17)",
            "standard error (B1 ch. 20)",
        ],
        [
            "PILOT CONTRACT: 'compares checkpoint policies across a simulated cluster, with failures that are not so "
            "tidy'. Failures from the pilot's ledger (OPT's rates) may be the base case, labelled",
            "s01_events: new file: heap, clock, and a mistake-proof order for simultaneous events",
            "s02_machines: N machines, exponential lifetimes, per-machine sampling",
            "s03_rate_bug: one lifetime for the whole cluster at the per-machine mean: the failure below",
            "s04_job: a gang job across all machines, a save every T, restart cost R",
            "s05_formula: acceptance 1: at a range of T, N, C and R, overhead against M(exp(L/M) - 1)/T - 1 + restart"
            " term, within standard error (common random numbers, many seeds)",
            "s06_young: Young's interval, Daly's refinement and the best found by search",
            "s07_racks: correlated failures: a rack takes k machines at once: M changes shape, and the best T moves "
            "or does not",
            "s08_weibull: shape below 1: new machines fail early; a restart resets ages: Young's assumption breaks: a"
            " second cluster size before any rule",
            "s09_bad_machine: one machine fails ten times as often; cordon after two failures against never: lost "
            "compute",
            "s10_two_levels: fast local saves and slow remote ones; a machine loss needs the remote; choose both "
            "intervals",
            "s11_spare: hot spares against waiting for repair",
            "s12_compare: each policy, each failure model, 4 scales, 40 seeds, common random numbers",
            "s13_ablate: remove each mechanism the text credits; each number moves as the text says, or the text "
            "changes",
            "s14_acceptance: PASS or FAIL for: formula limit, zero failures means zero lost compute, N doubled at "
            "fixed m halves M, a mutant must fail",
            "tests: all acceptance conditions; 'a save with no cost and no failures gives overhead 0'; event order; "
            "conservation of machine-time; mutants: forgetting to reset progress on failure, the rate bug, an "
            "always-on cordon",
        ],
        [
            "wrong: the cluster's failure rate taken as a machine's: everything looks reasonable, with M wrong by N",
            "wrong: progress not rolled back on failure: overhead too low",
            "hangs: two events at the same time rescheduling each other; the clock stops; a step limit catches it",
            "wrong: a Young's interval applied to infant-mortality failures: the optimum moves, or does not, as the "
            "run shows",
        ],
        "The policy frontier: lost compute against save bandwidth for each policy, under each failure model. Named "
        "result: the policy frontier, and the point at which two-level saving beats one-level, with its uncertainty. "
        "Interview angles: designing a checkpoint policy for a 10,000-node run, testing a simulator, correlated "
        "failures.",
        [
            "Schroeder and Gibson 2006 (DSN) or 2010, LANL failure data: Weibull shape",
            "Moody et al. 2010, SCR, SC10: multi-level checkpointing",
            "Daly 2006 (row F7 of ch. 14: the full text was not obtained; try again, as this chapter would use its "
            "formula)",
            "OPT rates (ch. 14's rows)",
            "One public rack or correlated-failure source (Google, Ford et al. 2010, OSDI, 'Availability in globally "
            "distributed storage systems')",
        ],
        figures=[
            "schematic: the simulator's parts: machines, racks, job, policy, event heap",
            "chart: measured overhead against the exact formula, with error bars (acceptance)",
            "chart: lost compute by policy and failure model (simulated)",
            "chart: best T against N for exponential and Weibull",
            "chart: the policy frontier",
        ],
        lab=[
            "lab/clustersim.py: Machines(n, lifetime, racks=None, seed), Job(work, save_cost, restart), policies "
            "fixed(T), young(C, M), two_level(T1, T2, C1, C2), cordon(k); simulate(...) -> Result(overhead, lost, "
            "events), built on the event loop of lab/schedsim.py"
        ],
        data="No data; failure parameters cited or labelled assumed. Tier: simulated throughout; the whole chapter says so in its first paragraph.",
    ),
]

PART_INFRA = [
    ch(
        22,
        "experiment-tracking",
        "Experiment Tracking",
        "lesson",
        15,
        "Last month's best run is called final_v2. Book 6 gave each run a directory, a manifest and a log. Now there "
        "are four hundred of them and six people. Which commit, what data, what seed, and why do these two differ? We"
        " build the layer that makes those a lookup, and then break it three ways.",
        [
            "What a result needs",
            "From one run directory to many",
            "Capturing the facts automatically",
            "Queries and comparisons",
            "Crashes and half-written lines",
            "Ranks and restarts",
            "Picking the best is an experiment too",
            "Off-the-shelf",
        ],
        ["experiment tracker", "run identifier", "lineage"],
        [
            "run directory, run manifest, rerun test, model card (B6 ch. 17)",
            "run log (B6 ch. 14)",
            "selection noise of a checkpoint (B6 ch. 16)",
            "seeds and variance (B11 ch. 18, forward)",
            "multiple comparisons (B11 ch. 2, forward)",
            "hyperparameter (B2 ch. 5)",
            "atomic replacement (B6 ch. 13)",
            "test-set reuse (B2 ch. 5)",
        ],
        [
            "s01_print_only: new file: a run that prints; two reruns and a comparison by eye",
            "s02_directory: recall: a run directory with a run manifest and a run log, by lab.run and lab.runlog if "
            "frozen, else a small local form",
            "s03_index: start_run assigns an identifier and writes one index row; lab.tracker over a root holding many "
            "directories",
            "s04_capture: what Book 6's manifest may leave out at team scale: code hash (git if there is a commit, "
            "hash of files if not), environment list, command line, user-independent machine facts",
            "s05_query: find runs by config field; a table with columns chosen",
            "s06_diff: two runs: what differs in config, code, data, environment",
            "s07_torn: kill during a write: the last line is half a JSON object: the crash below; a reader that "
            "tolerates it",
            "s08_ranks: all four ranks log: duplicate rows: rank-0 logging, or a rank column",
            "s09_restart: resume after a kill; steps 200-250 logged twice: the failure below; same run id, and "
            "last-write-wins by step",
            "s10_artifacts: a checkpoint recorded by path and hash; lineage from a run to the data and a parent run",
            "s11_best_of: pick best of 20 identical configs with different seeds: the winner's validation number is "
            "optimistic: the failure below; a pointer to B11",
            "tests: round trip of a run; query; a torn file parsed; duplicates resolved; capture changes when a file "
            "changes; mutant: a hash that omits the data file must fail the data-change test",
        ],
        [
            "crashes: a half-written last line in the metrics file",
            "wrong: after a restart, logged steps repeat, and the chart zigzags or looks better than it was",
            "wrong: choosing the best of many runs by the number used for reporting",
            "wrong: a code hash that ignores uncommitted changes (nothing here is committed; say so)",
        ],
        "Which run was it: short run identifiers. Named result: the birthday budget for identifiers: bits required "
        "for a stated chance of collision across a stated number of runs per day and year, then what a real collision"
        " would do to a tracker. Interview angles: what you record for each run, finding why two runs differ, build "
        "or buy.",
        [
            "MLflow, Weights & Biases, TensorBoard, Aim: what each records and its licence or terms, in a dated box, "
            "same standard for each"
        ],
        figures=[
            "schematic: a run directory, its index row and what points to what",
            "chart: the zigzag of a restarted run and its corrected form",
            "chart: the winner's curse against number of seeds (real, small)",
        ],
        lab=[
            "lab/tracker.py: start_run(root, name, config, run_id=None) -> Run, on top of lab.runlog.RunLog and "
            "lab.run.manifest (Book 6, proposed); Run.artifact(path); Run.finish(status); find_runs(root, **where); "
            "diff_runs(a, b); capture_environment() -> dict"
        ],
        data="Sample corpus, TinyGPT d=32 for short real runs. Tier: real.",
    ),
    ch(
        23,
        "configs-and-reproducibility",
        "Configs and Reproducibility",
        "lesson",
        15,
        "A result from three weeks ago will not reproduce: the loss is worse by half a nat, and five things have "
        "changed. We stage all five (a typo that silently took a default, a changed data file, a library flag, a "
        "thread count, a seed in the wrong place), then find them by machine.",
        [
            "Flags grow",
            "A config that refuses typos",
            "Layers and overrides",
            "Locking the environment",
            "Versions of data",
            "What changes the bits",
            "An unreproducible result",
            "Finding the cause by machine",
        ],
        ["layered config", "config hash", "lockfile", "data version", "environment capture", "delta debugging"],
        [
            "model config (B5 ch. 19)",
            "reproducible run, what determinism can promise (B6 ch. 13)",
            "rerun test, RunConfig (B6 ch. 17)",
            "data manifest (B6 ch. 9)",
            "experiment tracker, run identifier (ch. 22)",
            "fingerprint, bit-identical (B6 ch. 13)",
            "seeds and variance (B11 ch. 18, forward)",
            "BLAS (B7 ch. 12, reserved)",
        ],
        [
            "s01_argparse: new file: flags, and a run command that nobody can recall",
            "s02_dataclass: a frozen dataclass config, from JSON",
            "s03_typo: `lr_rate` in the file: silently ignored by a naive loader: the failure below; a strict loader",
            "s04_layers: defaults, experiment, command line; print the resolved config and each value's origin",
            "s05_hash: canonical JSON then a hash; same run, same hash",
            "s06_lockfile: a pinned list (this repository's own requirements.txt is one), and a check of the running "
            "environment against it, printing differences",
            "s07_threads: recall, Book 6 ch. 13 stages the thread count: here it is one suspect among five, printed "
            "only as same or different",
            "s08_kernels: ATEN_CPU_CAPABILITY and OPENBLAS_CORETYPE differ: the same (this book's own pinned "
            "environment, tools/capture_output.py, exists because of this); a lockfile cannot catch it, and "
            "environment capture can",
            "s09_data: a data file with one line changed: its hash; the model changes",
            "s10_five: the unreproducible run: five changes at once, and a loss that is worse: the failure below",
            "s11_ddmin: delta debugging over the five changes, each probe a short real run: which subset is enough? "
            "Interactions are the hard part: plant one",
            "s12_reproduce: `reproduce <run>` reruns from a run directory and diffs",
            "tests: strict loader rejects; layer order; hash stability under key order; ddmin finds a planted culprit"
            " and a planted pair; environment diff; mutant: a hash that depends on key order fails",
        ],
        [
            "wrong: a typo in a config key takes the default, and the run looks fine",
            "wrong: a result that depends on an unrecorded thread count",
            "wrong: a data file edited in place under the same name",
            "crashes: a strict loader refusing an old config: the good kind, and migration",
        ],
        "The bisect budget: n candidate changes with k culprits; each probe is a run. Named result: the number of "
        "runs that delta debugging needs in the best and worst cases, against testing each change alone, and what an "
        "interaction does to that count. Interview angles: a result does not reproduce: what do you do; what should a"
        " config system refuse; what a lockfile does and does not fix.",
        [
            "Zeller and Hildebrandt 2002, 'Simplifying and isolating failure-inducing input'",
            "PEP 751, pylock.toml; pip hash-checking mode; uv's lockfile, in a dated box",
            "Pineau et al. 2021 reproducibility report, JMLR (arXiv:2003.12206; check)",
            "PyTorch and OpenBLAS docs for ATEN_CPU_CAPABILITY and OPENBLAS_CORETYPE",
        ],
        figures=[
            "schematic: layers resolving into one config, with its hash",
            "chart: the five changes: loss with each alone and all together",
            "schematic: ddmin's probes as a tree",
        ],
        lab=[
            "lab/configs.py: load_config(cls, *layers, strict=True) -> config; config_hash(config) -> str; "
            "origin_table(config) -> list; check_lock(path) -> list[str]. For team-scale layering around Book 6's "
            "RunConfig; config_hash should be the one lab.checkpoint.TrainState stores, decided at the sync"
        ],
        data="Sample corpus, plus a deliberately edited copy of a small slice in a temporary directory. Tier: real.",
    ),
    ch(
        24,
        "testing-ml-code",
        "Testing ML Code",
        "lesson",
        15,
        "All tests pass, and the model has no causal mask: the suite tests shapes. We grade a test suite the only "
        "honest way, by planting bugs and counting how many it catches. We then make it fit in CI: under 20 seconds, "
        "including four real processes that may hang, on machines whose digits differ.",
        [
            "What a shape test misses",
            "Grading a suite with mutants",
            "Invariants",
            "Testing distributed code",
            "When a test hangs",
            "Flakes",
            "Digits across machines",
            "Test tiers",
            "Faults as tests",
        ],
        ["test tier", "flaky test", "property-based test", "golden output", "fault-injection test"],
        [
            "mutant test, gradient check (B1 ch. 15)",
            "differential testing (B3 ch. 15)",
            "overfit one batch (B3 ch. 14)",
            "causal mask, assert_causal (B5 ch. 7)",
            "lab.invariants (B5 ch. 10, 13)",
            "regression testing and golden sets for evals (B11 ch. 9, forward: another subject)",
            "fingerprint (B6 ch. 13)",
            "bit-identical (ch. 14)",
        ],
        [
            "s01_shape: new file: a shape test on TinyGPT; passes on the model with no mask",
            "s02_mutants: a small harness: ten mutants of the model and trainer; kill rate of the suite (printed per "
            "mutant)",
            "s03_invariants: first loss near ln V, causal check, one-batch overfit, gradient check, parameter count; "
            "kill rate rises",
            "s04_properties: a hand-rolled generator of sizes; a property checked on all of them (no library); "
            "shrinking in 10 lines",
            "s05_multi: a pytest of four real processes on lab.ddp: same weights across ranks",
            "s06_hang: remove the timeout, and a test with a hung rank waits for ever: the failure below, shown under"
            " a limit",
            "s07_fixture: a port and timeout helper that always kills its processes",
            "s08_flake: a timing assertion, run 30 times: the failure below; rate printed; the fix is an assertion on"
            " a property",
            "s09_digits: exact digits on this machine, AVX2 and not: why the pinned env exists; golden tests with a "
            "tolerance",
            "s10_tiers: this repository's markers: fast tests and `reference`; time budget",
            "s11_fault_tests: the pilot's kills as a test in the fast tier; the mutant that restarts from zero",
            "s12_data: tests on data: a shard checksum, token range, no empty document",
            "tests: the harness kills what it should; helper leaves no process behind (checked by pid); a flake's "
            "rate is above 0 and the fix's is 0 in the set tried (reference); mutant: a harness that runs tests on "
            "the original file must fail its own self-check",
        ],
        [
            "wrong: green suite on a model with no mask",
            "hangs: a distributed test with no timeout blocks CI for hours",
            "wrong: a flaky timing assertion teaches everyone to rerun",
            "wrong: a golden number passes here and fails on CI on another processor, or the reverse",
        ],
        "The flake budget: n tests with false-failure rate p and r retries. Named result: the flake budget, the "
        "largest p that keeps a CI's chance of a false red below a target, against the slip in real bugs from "
        "retries. Interview angles: test a trainer, what unit tests cannot do in ML, how to test a distributed system"
        " cheaply, how to judge a test suite.",
        [
            "Breck et al. 2017, 'The ML Test Score', IEEE Big Data",
            "pytest docs: markers, fixtures, timeouts",
            "Hypothesis docs (as the library we do not use, and why), in a sentence",
            "A public mutation-testing reference, e.g. DeMillo, Lipton and Sayward 1978",
        ],
        figures=[
            "chart: mutants killed per test family (a table-like bar)",
            "schematic: test tiers with their time budgets",
            "chart: false-red chance against test count (formula)",
        ],
        data="Sample corpus, TinyGPT d=32. Tier: real. The chapter's own fast tests must stay within the 20 s rule, which it teaches.",
    ),
    ch(
        25,
        "many-clusters-many-teams",
        "Many Clusters, Many Teams",
        "lesson",
        15,
        "A job waits eleven days in a full cluster while another, an ocean away, sits half idle. Moving it means "
        "moving 400 TB. Run it across both? An all-reduce with a 70 ms round trip answers that in one run (injected)."
        " None of this "
        "can run here at real scale: this chapter is a model, an injected delay and public records, each labelled.",
        [
            "What we can and cannot run here",
            "Two clusters, one queue",
            "Data gravity",
            "A step across an ocean",
            "Shared code across teams",
            "Quotas and who pays",
            "Productivity numbers that mislead",
            "Build or buy",
        ],
        ["global scheduler", "data gravity", "quota", "chargeback", "monorepo"],
        [
            "backfill scheduling, preemption, useful utilisation (ch. 17)",
            "object store, the storage bill (ch. 11)",
            "local SGD (ch. 9)",
            "lockfile, config hash (ch. 23)",
            "test tier (ch. 24)",
            "the cost of a run (B7 ch. 27, reserved)",
            "A/B tests (B15 ch. 22, forward)",
            "ML platforms (B15 ch. 11, forward)",
        ],
        [
            "s01_two: new file: lab.schedsim on two clusters, each with its own queue; wait by cluster",
            "s02_global: one queue over both; the same seeded jobs: wait falls",
            "s03_transfer: data transfer time at a stated link rate and egress cost from public prices: add both to "
            "placement",
            "s04_placement: three policies: stay, follow free slots, follow the data; lost time and bill, over seeds",
            "s05_wan: real four ranks, two on each side of an injected 35 ms one-way delay on the crossing links: "
            "step time. MEASURED: the failure below",
            "s06_local: recall ch. 9: all-reduce locally, average across sites every H steps; loss and time",
            "s07_shared_lib: a shared utility changes a default; three teams' pinned and unpinned runs, in a small "
            "simulated dependency graph: the failure below",
            "s08_pin: pin per run, with a lockfile; what is left to break",
            "s09_quota: quota as a slot-hours ledger; a team hoards: idle held capacity; a borrow-and-preempt rule in"
            " the simulator",
            "s10_chargeback: from a schedsim trace, a bill per team; the behaviour it causes, as a change to the "
            "seeded mix",
            "s11_productivity: experiments per week against time to a trustworthy result, on a synthetic team log: "
            "the failure below",
            "tests: scheduling conservation across clusters; transfer arithmetic; injected delay really adds what it "
            "should (a timed property, with tolerance); mutant: a placement that ignores transfer cost must lose in "
            "the test case",
        ],
        [
            "wrong: a global scheduler that ignores data size looks great on wait time, and loses to transfer",
            "wrong: synchronous training over a slow link: it runs, and costs orders of magnitude in time (injected)",
            "wrong: an unpinned shared library silently changes three teams' results",
            "wrong: a productivity number that rewards launching many short runs",
        ],
        "Move the job or the data: wait W, transfer D/R, cost per GB. Named result: the break-even wait, in days, "
        "above which moving pays; then with a repeat-use discount. Interview angles: multi-cluster scheduling, why "
        "training does not span regions, shared code, how to measure a research platform's value.",
        [
            "Choudhury et al. 2024, MAST, OSDI: Meta's global scheduler",
            "Singularity, arXiv:2202.07848: Microsoft",
            "Verma et al. 2015, Borg",
            "Potvin and Levenberg 2016, CACM: Google's monorepo",
            "Forsgren et al., DORA metrics, in a sentence, with a source",
            "Cross-region latency and egress prices for each of three clouds, in dated boxes, same standard",
        ],
        figures=[
            "schematic: two clusters, a queue, a data store, the link",
            "chart: wait and bill per placement policy (simulated)",
            "chart: step time against injected one-way delay (laptop)",
            "schematic: shared code with pinned and unpinned consumers",
        ],
        data="Sample corpus for s05, s06; synthetic workload otherwise; prices cited. Tier: simulated, injected, record.",
    ),
    ch(
        26,
        "project-a-small-research-platform",
        "Project: A Small Research Platform",
        "project",
        20,
        "One tool launches a run from a config, queues it, starts four ranks, tracks it, survives a kill, compares "
        "it, and reproduces it. Then we plant a bad result: a run on a quietly changed data file that looks best on "
        "the table. Our platform has to say so before we believe it. All of this runs on one laptop in under five "
        "minutes.",
        [
            "The acceptance test",
            "Stage 1: launch from a config",
            "Stage 2: a queue",
            "Stage 3: four ranks",
            "Stage 4: tracking",
            "Stage 5: surviving a kill",
            "Stage 6: compare, with uncertainty",
            "Stage 7: reproduce",
            "Stage 8: the planted result",
            "What this does not prove",
        ],
        ["research platform"],
        [
            "experiment tracker, run identifier, lineage (ch. 22)",
            "run directory, rerun test (B6 ch. 17)",
            "run log (B6 ch. 14)",
            "lockfile, config hash (ch. 23)",
            "test tier, fault-injection test (ch. 24)",
            "job script, queue (ch. 15)",
            "lab.ddp (ch. 7)",
            "lab.distckpt, commit marker (ch. 12)",
            "lab.supervise (ch. 13)",
            "fingerprint, bit-identical (B6 ch. 13)",
            "model card (B6 ch. 17)",
            "paired comparisons, confidence on a score (B11 ch. 2, forward)",
            "ML platforms (B15 ch. 11, forward)",
        ],
        [
            "s01_launch.py: new file, `researchkit launch cfg.json`: resolves a config (lab.configs), hashes it, "
            "starts one process, writes a run directory (Book 6's form)",
            "s02_queue.py: a local queue with a limit of four worker processes; three runs waiting",
            "s03_ranks.py: the same run on four ranks with lab.ddp; a real trainer on lab.gpt if frozen, else TinyGPT"
            " d=64",
            "s04_tracking.py: metrics to lab.tracker, rank 0 only, plus each rank's weight hash at the end; a "
            "consistency check",
            "s05_kill.py: a kill at a chosen step; the supervisor resumes; same bytes as an untouched run",
            "s06_sweep.py: three configs by three seeds, nine short runs under the four-process cap (under 2 minutes,"
            " on the small model)",
            "s07_compare.py: per-config mean with a standard error; which difference is real",
            "s08_reproduce.py: `researchkit reproduce <id>`: the same bytes, or a printed diff of what changed",
            "s09_planted.py: a run on a changed data file wins the table: the failure below; the platform's data-hash"
            " column and comparison refuse it",
            "s10_acceptance.py: PASS or FAIL for: launch, queue limit honoured, restart matches, reproduce matches, "
            "planted run flagged",
            "tests: each acceptance item in small form (under 20 s, TinyGPT d=32); mutants: a platform without data "
            "hash fails the planted test; a resume from zero fails the restart test; a queue with no limit fails",
        ],
        [
            "wrong: the planted winner, on the changed data",
            "wrong: 'best' from one seed; the standard error says otherwise",
            "crashes: a run directory from an older schema version; the platform refuses it plainly",
        ],
        "The cost of the platform: every run spends o on overhead; each planted error caught saves R. Named result: "
        "the platform's break-even: the rate of silent errors above which the platform pays for itself, using its own"
        " measured numbers and a stated range. Interview angles: design a small research platform, what you would "
        "build first, what you would buy, how to know that it works.",
        [
            "No new external facts; recall ch. 22's dated box for off-the-shelf tools. If a number from Book 6's "
            "model card or a Book 5 base-model report is quoted, it is that book's row"
        ],
        figures=[
            "schematic: the platform's parts, as code/lab modules and files on disk",
            "chart: nine runs with seeds, by config",
            "chart: step-by-step timeline of a run with a kill, from its own records",
            "schematic: from a table row to its data, code and environment",
        ],
        lab=[
            "lab/researchkit.py: launch(config_path, root) -> run_id; Queue(root, max_procs); compare(root, ids); "
            "reproduce(root, id) -> Report; a CLI. Named so as not to shadow the standard library's platform module"
        ],
        data="lab.base_model('small') and lab.corpus.load_corpus (frozen; SMALL is cached, about 2 minutes cold), or the sample corpus and TinyGPT d=64 where nine runs must fit in two minutes. Tier: real, on a laptop, with no claim about scale.",
    ),
]

PARTS = [
    ("part.dt.parallel", PART_PARALLEL),
    ("part.dt.scale", PART_SCALE),
    ("part.dt.cluster", PART_CLUSTER),
    ("part.dt.infra", PART_INFRA),
]
