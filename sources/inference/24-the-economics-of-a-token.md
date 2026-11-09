# 24. The Economics of a Token --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** Divide a machine's hourly price by the tokens per second on its spec sheet, and you get a number which is a fraction of what it really costs: nobody runs at spec-sheet rate all day at an acceptable latency. We build the sum and find out which term matters most.
- **Sections.** One token, one formula; Utilisation, again; By hardware; By model size; Input and output, cached and not; Price against cost; What moves the number.
- **Defines.** cost per token; amortised hardware cost; blended token price; batch tier.
- **Uses (defined elsewhere).** service-time model, utilisation (ch. 9); utilisation knee, headroom (ch. 15); prompt caching (ch. 12); lab.accounting (B5 ch. 12); cost per run and per token (B7 ch. 27, pointer); accelerator, GPU (B7 ch. 3-4); economics of compute (B18 ch. 7, forward); cost control (B16 ch. 23, forward); lab.servesim (ch. 9).
- **Listing arc.** s01_formula: cost per token = hourly / (3600 x rate x utilisation): the function, first with invented round numbers, flagged; s02_laptop: this laptop: energy from a stated wattage and an amortisation stated: cost per million tokens of BASE, with the honest caveat on what those tokens are worth; s03_real_utilisation: utilisation from ch. 15's fleet run at a stated SLO: the spec-sheet rate against the real one; s04_public_rates: a dated table: MLPerf-style throughput and cloud hourly prices: cost per million tokens per hardware type, not reproduced; s05_model_size: cost against model size from lab.accounting and the fitted rate: scaling law; s06_input_output: prefill and decode are different work: cost by phase, the ratio against published input and output prices; s07_cache_term: with hit rate h and cached KV memory: the cost saved; s08_blended: a blended price is not an average of two prices: the wrong failure on a generated chat and agent traffic mix; s09_margin: price minus estimated cost in one dated worked case: stated as an estimate with its range, no claim about any firm's actual costs; s10_sensitivity: a tornado: which input moves the result most; s11_batch_tier: off-peak batch at half price: when it pays, from the demand curve of ch. 15
- **Staged failures.** wrong: spec-sheet rate at 100% utilisation: cost low by a factor of the real utilisation; wrong: averaging input and output prices evenly on a traffic mix where input tokens dominate: a blended price far off; wrong: comparing hardware on tokens per second at unequal latency: throughput measured without a latency bound; wrong: a price taken as a cost: no public record tells you a provider's margin
- **Figures.** chart: cost per million tokens against utilisation; chart: tornado of inputs; chart: cost per million tokens by hardware (dated); chart: blended price against input share
- **Lab components.** none
- **Data.** Prices and rates in a dated derived CSV under data/inference/, each row with a ledger id; generated traces
- **Weekend problem.** A cost model of one service: from hardware price, utilisation and traffic mix to the named result, cost per million tokens with a range and a sensitivity ranking. Interview angles: cost per token by hand, what utilisation really is, input against output pricing.
- **Facts to verify.** dated: API prices of named providers, each with a row, equal standard, 60 days at delivery; dated: cloud GPU hourly list prices from provider pages; MLPerf Inference results, a stated round and system, for throughput with its latency constraint; Hardware list prices, only with a public source, or EXCLUDED; Power draw figures of named accelerators from vendor spec sheets; Any third-party cost estimate cited as an estimate

## Deviations from the brief

- Listing arc: s01 formula, s02 laptop (from s01), s03 utilisation (chapter 15's numbers, quoted: 49 % of slots at 6 req/s, 12.4 autoscaled and 19 fixed workers for 40 req/s), s04 hardware (a roofline bound of LLaMA's 6.7B shape on two rented GPUs from a dated CSV), s05 latency (the unequal-latency failure), s06 model size (LLaMA's four sizes; GPUs by a 60 % weight rule; even split assumed), s07 phases (prefill against decode, beside six price lists: the price-as-cost failure), s08 cache term (keeping KV in GPU memory against recomputing), s09 blended (failure), s10 sensitivity (from s06), s11 batch tier. The brief's s09 margin worked case is exercise 7, on a hypothetical service only, with no claim about any provider.
- No MLPerf: no round's results were read (the results pages are interactive); the GPU rates are roofline bounds from datasheets, said to be bounds. The failure on unequal latency uses the bound at two batches.
- No hardware purchase price: GPUs are priced by one lessor's list (Lambda, 8-GPU instances, prices taking effect 2026-11-16), which is an amortised cost with the lessor's margin. Cloud hyperscaler pages not read.
- The laptop's price, life, wattage and electricity price are stated assumptions; its rate is chapter 22's sustained run (about 1,700 tokens a second, quoted). Intel's page gives the cores (16, of three kinds) and base power (28 W).
- The cache term charges GPU memory its share of the GPU's hourly price, an assumption stated; host memory at a tenth of that is an assumption (exercise 5), with no price source.
- Blended prices use lab.trace's chat_trace and agent_trace (3.3:1 and 14.9:1 input to output), and quote chapter 20's 254:1 in prose.
- Facts: API prices of two providers (six models; Anthropic's table also lists other models, not used), the batch tiers' 50 %, GPU list prices, datasheet bandwidth, FP16 with sparsity (dense taken as half, as the A100 sheet's 312 | 624 shows) and maximum power.

## Data

`data/inference/gpus_2026-11.csv` and `data/inference/api_prices_2026-11.csv`, typed by hand from the pages below, with `data/inference/LICENSES.md`. No dataset downloaded.

## Book 7 pointers

None in print (accelerators are described only through their datasheet figures).

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Core Ultra 7 155H: 16 total cores (6 performance, 8 efficient, 2 low-power efficient), 22 threads, processor base power 28 W, maximum turbo power 115 W | Intel, Core Ultra 7 Processor 155H specifications | https://www.intel.com/content/www/us/en/products/sku/236847/intel-core-ultra-7-processor-155h-24m-cache-up-to-4-80-ghz/specifications.html | 2026-11-07 | read | dat:inf:the-economics-of-a-token:hardware |
| F2 | LLaMA table 2: 6.7B 4096/32/32; 13.0B 5120/40/40; 32.5B 6656/52/60; 65.2B 8192/64/80 (dimension, heads, layers) | H. Touvron et al., LLaMA: Open and Efficient Foundation Language Models, arXiv 2302.13971 | https://arxiv.org/abs/2302.13971 | 2026-11-07 | read: table 2 (PDF text) | sec:inf:the-economics-of-a-token:size |
| F3 | Lambda instances, price a GPU an hour: 8x HGX A100 80 GB $3.19, 8x HGX H100 $4.59 (also 8x HGX B200 $7.69); prices take effect November 16, 2026 at 00:00 UTC; taxes extra | Lambda, Pricing | https://lambda.com/pricing | 2026-11-07 | read | dat:inf:the-economics-of-a-token:hardware |
| F4 | A100 80GB SXM: FP16 Tensor Core 312 TFLOPS, 624 with sparsity; 2,039 GB/s; max TDP 400 W | NVIDIA A100 Tensor Core GPU datasheet | https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf | 2026-11-07 | read: specifications table (PDF text) | dat:inf:the-economics-of-a-token:hardware |
| F5 | H100 SXM: FP16 Tensor Core 1,979 teraFLOPS with sparsity; 80 GB; 3.35 TB/s; max TDP up to 700 W (configurable) | NVIDIA, H100 Tensor Core GPU specifications | https://www.nvidia.com/en-us/data-center/h100/ | 2026-11-07 | read | dat:inf:the-economics-of-a-token:hardware |
| F6 | Claude Opus 5.5 $4 input, $0.20 cache hits, $20 output a MTok; Sonnet 5.5 $2, $0.10, $10; Haiku 5.5 (prompts up to 100,000 tokens) $0.10, $0.01, $0.50; the Batch API: 50 percent discount on input and output | Anthropic, Pricing (Claude platform docs) | https://platform.claude.com/docs/en/about-claude/pricing | 2026-11-07 | read | dat:inf:the-economics-of-a-token:prices |
| F7 | Standard tier, short context, a 1M tokens: gpt-6.1-sol $2.00 input, $0.10 cached, $10.00 output; gpt-5.6-terra $2.00, $0.20, $12.00; gpt-5.5 $5.00, $0.50, $30.00; Batch tier lists half of each | OpenAI, API pricing | https://developers.openai.com/api/docs/pricing | 2026-11-07 | read (openai.com/api/pricing answered 403) | dat:inf:the-economics-of-a-token:prices |
