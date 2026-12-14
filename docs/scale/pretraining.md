---
seo_title: "LLM Pretraining: Data, Deduplication, FLOPs & MFU"
description: "The end-to-end LLM pretraining pipeline: web data cleaning, MinHash deduplication, quality filtering, data mixtures and annealing, FLOP accounting, MFU, and what goes wrong in real runs."
level: core
time: "60 min"
---

# 15. Pretraining

!!! abstract "In this chapter"
    **You'll learn**

    - the end-to-end pretraining pipeline, from raw web pages to a base model;
    - where trillions of training tokens come from, and how web text is cleaned and filtered;
    - how MinHash finds near-duplicate documents among billions, and why it works;
    - how data mixtures, annealing and mid-training shape the end of a run;
    - how to turn $C\approx6ND$ into GPU-hours, and what model FLOPs utilization (MFU) measures;
    - what goes wrong in real runs, what a base model is, how to prompt it, and how it is evaluated.

    **Why it matters:** architecture is now largely standardized. The differences between frontier models come mostly from **data** and **scale**, and pretraining is where nearly all of the compute is spent.

!!! prereq "Before you start"
    - [Ch. 7 · Backpropagation](../nn/backprop.md#76-the-cost-of-training-why-6n-flops-per-token): training costs about $6N$ FLOPs per token (§7.6).
    - [Ch. 10 · Tokenization](../transformer/tokenization.md): text becomes tokens, the unit everything in this Part is counted in.
    - [Ch. 14 · GPT from scratch](../transformer/gpt.md): a complete training loop. This chapter scales it up.
    - [M3 · Matrices](../essentials/matrices.md#what-a-matrix-multiplication-costs): a matmul costs 2 FLOPs per multiply-add, the start of every compute estimate.
    - [M8 · Cross-entropy and perplexity](../essentials/information.md#m85-perplexity): the numbers used to track a base model (§15.8).
    - [ML5 · Evaluating models](../ml/evaluation.md#ml57-how-much-can-you-trust-a-test-score): test sets, and why a score is only as good as the data behind it.

!!! watch "Watch"
    Andrej Karpathy, *Deep Dive into LLMs like ChatGPT* (3.5 h, 2025). The first hour covers pretraining data (FineWeb), tokenization, and what a base model is.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/7xTGNNLPyMI" allowfullscreen loading="lazy"></iframe></div>

    More:

    - Hugging Face, [FineWeb: decanting the web for the finest text data at scale](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1) (2024): how a 15-trillion-token web dataset was built, with every filter tested.
    - The [Llama 3 paper](https://arxiv.org/abs/2407.21783) §3 (pretraining data and recipe): the most detailed public account of a frontier-scale run.
    - Stanford [CS336: Language Modeling from Scratch](https://stanford-cs336.github.io/): lectures and assignments covering this whole Part.
    - **MIT lectures:** 15.773 [Self-supervised learning](https://www.youtube.com/watch?v=v-lHsawHyaI) · 6.7960 [L21 Language models](https://www.youtube.com/watch?v=9GWd3SAWLbA).

---

## 15.1 The pipeline

**Pretraining has two halves: prepare trillions of tokens of text, then train a Transformer to predict the next one.**

```mermaid
flowchart LR
  A[Raw sources: web crawl, code, books, papers, math] --> B[Extract text] --> C[Filter: language, heuristics, quality model] --> D[Deduplicate] --> E[Decontaminate & PII] --> F[Mix & tokenize into shards]
  F --> G[Train: AdamW, warmup, decay, thousands of GPUs] --> H[Anneal on high-quality data] --> I[Base model]
  G -. eval & checkpoints .-> G
```

| Half | What happens | Sections |
|---|---|---|
| **Data** | collect raw text, clean it, remove duplicates and test questions, choose the mixture | §15.2–15.4 |
| **Training** | the loop of Ch. 14, on thousands of GPUs for weeks; budget it, keep it alive | §15.5–15.6 |
| **Result** | a base model: what it can do and how to measure it | §15.7–15.8 |

A **base model** is the output: a next-token predictor over a huge text distribution. It's not yet a chat assistant (that's post-training, Ch. 21). Pretraining uses ~95–99% of all the compute of a model's development.

## 15.2 Where the tokens come from

**Training sets grew more than 3,000-fold in six years.**

| Model | Year | Training tokens |
|---|---|---|
| GPT-2 | 2019 | ≈10B (WebText, 40 GB) |
| GPT-3 | 2020 | 300B |
| Chinchilla | 2022 | 1.4T |
| Llama 2 | 2023 | 2T |
| Llama 3 | 2024 | 15.6T |
| DeepSeek-V3 | 2024 | 14.8T |
| Qwen3 | 2025 | 36T |

To get a feel for the scale: at the usual rule of thumb of 0.75 English words per token, 15T tokens is about 11 trillion words. Reading 8 hours a day at 250 words per minute, that would take about 250,000 years.

The main sources:

- **Web crawl.** [Common Crawl](https://commoncrawl.org/) has archived billions of pages every month since 2008, petabytes in total. It's the bulk of every corpus, and mostly junk: boilerplate, spam, duplicates, machine-generated text.
- **Code**: public repositories (e.g. [The Stack v2](https://arxiv.org/abs/2402.19173)). Code improves reasoning even on non-code tasks.
- **High-quality text**: Wikipedia, books, academic papers (arXiv), patents, StackExchange.
- **Math**: web pages filtered for math content (e.g. OpenWebMath, FineMath), and textbooks.
- **Multilingual** web text.
- **Synthetic data**: text generated by other models, such as rewritten web pages, textbook-style explanations (the Phi models, [Gunasekar et al., 2023](https://arxiv.org/abs/2306.11644)), and verified math and code solutions. A growing share of frontier corpora.

Llama 3's final mix:

| General knowledge | Math and reasoning | Code | Multilingual |
|---|---|---|---|
| ≈ 50% | 25% | 17% | 8% |

!!! llm "Running out of data?"
    Estimates put the stock of public, high-quality human text at a few hundred trillion tokens ([Villalobos et al., 2024](https://arxiv.org/abs/2211.04325)). Frontier runs are approaching that scale. Responses include repeating good data for several epochs (up to ~4 epochs is nearly as good as new data; [Muennighoff et al., 2023](https://arxiv.org/abs/2305.16264), §17.5), synthetic data, multimodal data, and moving compute from pretraining into RL post-training and inference-time reasoning (Ch. 22).

## 15.3 Cleaning the web

**Most of what a crawler downloads is not worth training on. A modern pipeline throws most of it away, and checks every filter by training small models on the result.**

FineWeb ([Penedo et al., 2024](https://arxiv.org/abs/2406.17557)) documents a modern pipeline. Each stage was validated by an **ablation**: train the same small model on the data with and without the stage, and compare benchmark scores.

1. **Text extraction** from HTML (e.g. with `trafilatura`), removing navigation, ads and menus. Working from raw HTML rather than Common Crawl's pre-extracted text gave noticeably better models.
2. **URL filtering** against blocklists (adult content, spam).
3. **Language identification** with a fastText classifier; keep documents with a high English score (or route by language).
4. **Heuristic quality filters**, inherited from Gopher ([Rae et al., 2021](https://arxiv.org/abs/2112.11446)) and C4 ([Raffel et al., 2020](https://arxiv.org/abs/1910.10683)): document length; mean word length; fraction of lines ending in punctuation; ratio of symbols to words; fraction of duplicated lines; presence of words like "lorem ipsum" or "javascript".
5. **Deduplication** (below).
6. **Model-based quality filtering.** For FineWeb-Edu, Llama-3-70B-Instruct scored 460,000 pages for educational value on a 0–5 scale; a small classifier was trained on those scores and run on everything, keeping pages scoring ≥3: 1.3T tokens out of 15T. Models trained on it beat models trained on unfiltered FineWeb by a large margin on knowledge and reasoning benchmarks. DCLM ([Li et al., 2024](https://arxiv.org/abs/2406.11794)) used a fastText classifier trained to recognize instruction-like, high-quality text.
7. **PII removal** (emails, phone numbers, IP addresses) and toxicity filtering.
8. **Decontamination**: remove documents that contain benchmark test questions (by n-gram overlap), so evaluation scores measure generalization rather than memorization.

Here is what those stages did to FineWeb's data, in the paper's own numbers:

<div class="fig" data-fig="c15-data-funnel"></div>

Two things stand out. Deduplication alone removed almost half of the filtered text. And the educational filter kept under 9% of FineWeb, yet models trained on that 9% learned more: **quality beats quantity**, as long as you can still afford enough tokens.

### Deduplication with MinHash

**The web repeats itself: mirrors, templates, quoted text, the same article on a hundred sites. Duplicates waste compute and encourage memorization** ([Lee et al., 2022](https://arxiv.org/abs/2107.06499)).

- **Exact duplicates** are easy: hash each document and keep one per hash value.
- **Near-duplicates** (the same article with a different header, a template with a few words changed) need a *similarity* measure, and a way to find similar pairs without comparing every pair.

**Step 1 · A document becomes a set.** Represent a document by its set of word $n$-grams, called **shingles**. With 2-word shingles:

| Document | Its set of shingles |
|---|---|
| A: "the cat sat on the mat" | {the cat, cat sat, sat on, on the, the mat} |
| B: "the cat sat on a mat" | {the cat, cat sat, sat on, on a, a mat} |

(FineWeb uses 5-word shingles; 2 words keep the example small.)

**Step 2 · Similarity of two sets.** The **Jaccard similarity** is the fraction of shingles the two documents share, out of all the shingles either one has:

$$
J(A,B) = \frac{|A\cap B|}{|A\cup B|},
$$

where $|A\cap B|$ counts shingles in both, and $|A\cup B|$ counts shingles in at least one. It's 0 for documents with nothing in common and 1 for identical sets.

!!! example "Worked example"
    A and B share 3 shingles (*the cat*, *cat sat*, *sat on*). Together they have $5 + 5 - 3 = 7$ distinct shingles. So $J(A,B) = 3/7\approx0.43$.

**Step 3 · MinHash: a cheap fingerprint that estimates $J$.** A web crawl has around $10^{10}$ documents, so about $5\times10^{19}$ pairs: comparing them all is impossible. MinHash compresses each set into a short signature whose agreement estimates $J$.

The trick fits in one picture. Shuffle all possible shingles into a random order. A document's **min-hash** is the first of its own shingles in that order. Now look at the union $A\cup B$: its first shingle in the shuffled order is equally likely to be any of the 7. If it's one of the 3 shared shingles, it comes first in *both* documents and the min-hashes agree. Otherwise they differ. So they agree with probability $3/7 = J$.

<div class="fig" data-fig="c15-minhash"></div>

!!! theorem "Theorem 15.1 (MinHash)"
    Let $\pi$ be a uniformly random permutation of the universe of shingles, and $h_\pi(A) = \min_{a\in A}\pi(a)$. Then

    $$
    \Pr\big[h_\pi(A) = h_\pi(B)\big] = J(A,B).
    $$

??? proof "Proof (optional)"
    **Step 1 · Look at the first element of the union.** Let $x^* = \argmin_{x\in A\cup B}\pi(x)$, the element of $A\cup B$ that comes first in the random order.

    **Step 2 · It is uniform.** $\pi$ is a uniformly random order, so each element of $A\cup B$ is equally likely to be first: $\Pr[x^* = x] = 1/|A\cup B|$ for every $x\in A\cup B$.

    **Step 3 · If $x^*$ is shared, the hashes agree.** If $x^*\in A\cap B$, it is the minimum of both sets (nothing in $A$ or $B$ comes earlier), so $h_\pi(A) = h_\pi(B) = \pi(x^*)$.

    **Step 4 · If not, they differ.** If $x^*$ is in only one set, say $A$, then $h_\pi(A) = \pi(x^*)$, while every element of $B$ comes later, so $h_\pi(B)>\pi(x^*)$.

    **Step 5 · Count.** The hashes agree exactly when $x^*\in A\cap B$, which by Step 2 has probability $|A\cap B|/|A\cup B| = J(A,B)$. $\blacksquare$

**One hash is a coin flip; many hashes give an estimate.** With $k$ independent hash functions (in practice, random hash functions approximate random permutations), the fraction of matching signature entries is an unbiased estimate of $J$ with standard deviation $\le1/(2\sqrt k)$. FineWeb uses $k = 112$: at $J = 0.75$ the standard deviation is $\sqrt{0.75\cdot0.25/112}\approx0.04$.

**Step 4 · LSH: find candidate pairs without comparing all of them.** **Locality-sensitive hashing (LSH)** splits the $k = br$ signature entries into $b$ **bands** of $r$ rows, and hashes each band into a bucket. Two documents become candidates if *any* band matches exactly. For a pair with similarity $s$:

$$
\Pr[\text{candidate}] = 1-(1-s^r)^b,
$$

read from the inside out:

- $s^r$: one band matches (all $r$ of its entries agree, each with probability $s$);
- $(1-s^r)^b$: none of the $b$ bands matches;
- one minus that: at least one band matches.

With FineWeb's $b = 14$ bands of $r = 8$ (112 hashes):

| Similarity $s$ | 0.6 | 0.7 | 0.8 |
|---|---|---|---|
| $\Pr[\text{candidate}]$ | 0.21 | 0.56 | 0.92 |

It's an S-shaped curve: near 0 for low $s$, near 1 for high $s$, with a steep step around $s\approx(1/b)^{1/r}\approx0.72$. FineWeb's setting targets documents that are at least about 75% similar.

<div class="fig" data-fig="c15-lsh-curve"></div>

!!! warning "A surprise from FineWeb: more deduplication can hurt"
    Deduplicating *across* all 96 crawl snapshots at once removed up to 90% of the oldest snapshots and *lowered* model quality. Content that recurs across many crawls tends to be good (popular, maintained pages); removing all but one copy leaves behind a higher share of unique junk. Deduplicating within each snapshot worked better.

!!! question "Check yourself"
    1. Two documents have 10 distinct shingles between them, 6 of which they share. What is their Jaccard similarity, and how often does a single min-hash agree?
    2. You estimate $J$ with $k = 100$ hashes and get 0.62. Roughly how far from the truth could that be?
    3. In LSH, what happens to the S-curve if you use more rows per band $r$ (same $b$)?

    ??? success "Answers"
        1. $J = 6/10 = 0.6$, and a single min-hash agrees with probability 0.6 (Theorem 15.1).
        2. The standard deviation is at most $1/(2\sqrt{100}) = 0.05$, so the truth is likely within about $\pm0.1$ (two standard deviations).
        3. It shifts right: $s^r$ is smaller for every $s<1$, so a band needs more agreement to match. Fewer pairs become candidates, and the threshold $(1/b)^{1/r}$ rises.

## 15.4 Mixtures, curricula and annealing

**Which data, in what proportions, and in what order, matters almost as much as how much.**

- **Mixture weights.** How much code vs web vs math? Teams tune proportions with small proxy models and scaling-law fits ([Ye et al., Data Mixing Laws, 2024](https://arxiv.org/abs/2403.16952)), and upsample high-quality sources.
- **Annealing.** During the final phase of the learning-rate decay ([§5.7](../math/optimization.md#57-learning-rate-schedules)), switch to a higher-quality mixture. Llama 3 annealed the last 40M tokens on upsampled high-quality sources. Since the loss falls fastest during decay, this gives the best data the most influence. With WSD (warmup–stable–decay) schedules, this decay phase is natural.
- **Mid-training**: a phase between pretraining and post-training (long documents for context extension, reasoning data, instruction-formatted data, multiple-choice questions) that prepares the base model for post-training.
- **Context-length schedule.** Train most tokens at a short context (4K–8K), then extend to 32K–128K+ for the last few percent with RoPE rescaling (§11.6). Attention cost makes long-context training expensive per token (see "Counting attention FLOPs" below).

## 15.5 Compute accounting and MFU

**Before spending millions of dollars you want to know how long a run will take. Two numbers decide it: the FLOPs the run needs, and how many of the hardware's FLOPs you actually get.**

The first number is the $6N$ rule from [§7.6](../nn/backprop.md#76-the-cost-of-training-why-6n-flops-per-token): training compute is

$$
C\approx6ND\ \text{FLOPs},
$$

where $N$ is the number of parameters and $D$ the number of training tokens. The 6 is 2 FLOPs per parameter per token for the forward pass (one multiply, one add) plus 4 for the backward pass, which costs about twice the forward (Prop. 7.4).

!!! example "Worked example: a 1B model on 100B tokens"
    - Compute: $C = 6\times10^9\times10^{11} = 6\times10^{20}$ FLOPs.
    - Hardware: 8 H100 GPUs, each with a peak of about $989\times10^{12}$ FLOP/s (dense bf16, §16.3). Suppose you get 40% of that.
    - Useful throughput: $8\times0.4\times989\times10^{12}\approx3.2\times10^{15}$ FLOP/s.
    - Time: $6\times10^{20}/3.2\times10^{15}\approx1.9\times10^5$ s, about **53 hours**.

The "40% of peak" is the second number. It has a name:

!!! definition "Definition 15.1 (Model FLOPs Utilization, MFU)"
    $$
    \text{MFU} = \frac{\text{model FLOPs per token}\times\text{tokens processed per second}}{\text{number of GPUs}\times\text{peak FLOP/s per GPU}}.
    $$

    "Model FLOPs" counts only the FLOPs the algorithm requires (e.g. $6N$ per token), not recomputation. MFU measures how well the whole system turns hardware into training progress ([Chowdhery et al., PaLM, 2022](https://arxiv.org/abs/2204.02311)).

For example, Karpathy's GPT-2 reproduction (§14.6) processes about 1.5M tokens/s on 8 A100s (312 TFLOP/s peak each): $\text{MFU}\approx\frac{6\cdot124\times10^6\cdot1.5\times10^6}{8\cdot312\times10^{12}}\approx45\%$.

Typical large-scale MFU is 35–55%. The rest goes to:

- memory-bound operations (norms, softmax, elementwise ops; §16.3);
- communication between GPUs (§16.4);
- pipeline bubbles (§16.9);
- failures and restarts (§15.6).

!!! example "Worked example (Llama 3 405B)"
    $N = 405\times10^9$, $D = 15.6\times10^{12}$: $C\approx6\cdot405\times10^9\cdot15.6\times10^{12}\approx3.8\times10^{25}$ FLOPs (Meta reports exactly this figure).

    An H100's dense bf16 peak is about $989\times10^{12}$ FLOP/s. At 40% MFU, one GPU does $\approx4\times10^{14}$ useful FLOP/s, so the run needs $\approx9.6\times10^{10}$ GPU-seconds ≈ 26.7M GPU-hours. On 16,384 GPUs that's about 68 days. (Meta reports 38–43% MFU and roughly 31M H100-hours for the 405B model.)

Try your own run, and see where famous runs sit. Each diagonal line is a fixed compute budget: along it, a bigger model sees fewer tokens.

<div class="fig" data-fig="c15-compute"></div>

### Counting attention FLOPs { .optional }

The $6N$ rule counts only the weight matmuls. Attention also multiplies activations by activations ($\mathbf{Q}\mathbf{K}^\top$ and the weighted sum of $\mathbf{V}$), which has no parameters. Kaplan et al. give the refined forward cost per token:

$$
C_\text{forward}\approx 2N + 2\,L\,T\,d,
$$

where $L$ is the number of layers, $T$ the context length and $d$ the model width. (Their accounting: $2N$ for the weight matmuls, $2LTd$ for the score and weighted-sum matmuls with the causal half removed.) The training cost is about 3× that per token.

| Model and context | $2N$ | $2LTd$ | attention share |
|---|---|---|---|
| GPT-3 ($L = 96$, $d = 12{,}288$), $T = 2{,}048$ | $3.5\times10^{11}$ | $4.8\times10^9$ | +1.4% |
| Llama 3 405B ($L = 126$, $d = 16{,}384$), $T = 131{,}072$ | $8.1\times10^{11}$ | $5.4\times10^{11}$ | +67% |

At short contexts the $6N$ rule is accurate. At 128K tokens attention adds two thirds on top, which is why long-context training is kept to the last few percent of a run (§15.4).

!!! question "Check yourself"
    1. You double both the model size and the number of tokens. By what factor does the compute grow?
    2. The same run reaches 50% MFU instead of 40%. What fraction of the original training time does it take?
    3. Why doesn't MFU count the FLOPs spent recomputing activations (§7.7)?

    ??? success "Answers"
        1. $C = 6ND$, so $2\times2 = 4\times$.
        2. Time is inversely proportional to MFU: $40/50 = 0.8$ of the time.
        3. MFU measures useful progress per unit of hardware. Recomputation is overhead you chose to save memory; counting it would make a less efficient setup look better. (The ratio that does count it is called *hardware* FLOPs utilization, HFU.)

## 15.6 What goes wrong

**At thousands of GPUs, failure is the normal case.** During a 54-day snapshot of Llama 3 405B training there were **466 job interruptions**, one every 2.8 hours on average, about 78% from hardware (GPU failures, HBM memory errors, network switches).

| Problem | What you see | What teams do |
|---|---|---|
| **Hardware failures** | the job crashes or hangs | frequent checkpoints and fast automatic restarts; every interruption loses the work since the last checkpoint |
| **Loss spikes** | the loss suddenly jumps | roll back to a checkpoint before the spike, skip the data batches around it, sometimes lower the learning rate ([PaLM](https://arxiv.org/abs/2204.02311) §5.1); prevent with the stability tricks of §8.6 (QK-norm, z-loss, $\beta_2 = 0.95$, clipping) |
| **Silent data corruption** | hardware computes wrong results without any error | monitor for numerical anomalies; check that replicas that should agree actually do |

**Monitor everything**: loss, gradient norm, per-layer activation and weight norms, throughput, and small evaluation benchmarks every few thousand steps.

## 15.7 What a base model is

**A base model continues documents. It has knowledge and skills, but it isn't trying to help you.**

Ask it a question and it may continue with more questions (as if it were in a list of FAQs), or answer in the style of a forum post. You steer it by making the desired output the most likely continuation:

```text
The following is a transcript of a conversation between a helpful, knowledgeable assistant and a user.

User: What causes the seasons on Earth?
Assistant:
```

or with **few-shot** examples showing the format (GPT-3's central finding, [Brown et al., 2020](https://arxiv.org/abs/2005.14165)):

```text
English: cheese -> French: fromage
English: house -> French: maison
English: sea otter -> French:
```

Base models are also **well calibrated** ([§4.10](../math/information-theory.md#410-temperature-label-smoothing-and-entropy-in-practice), [ML5.6](../ml/evaluation.md#ml56-calibration-does-80-mean-80)) and more **diverse** than chat models, which is why they're useful for generating varied synthetic data and as the starting point for every post-training method.

## 15.8 Evaluating base models

**Two kinds of signal: the loss, which is precise and smooth, and benchmarks, which say what the model can actually do.**

- **Held-out loss / perplexity / bits-per-byte** on clean validation text, the most precise signal of pretraining progress ([§4.7](../math/information-theory.md#47-perplexity-and-bits-per-byte), [M8.5](../essentials/information.md#m85-perplexity)).
- **Benchmarks**, usually few-shot:
    - knowledge: MMLU ([Hendrycks et al., 2021](https://arxiv.org/abs/2009.03300)), 57 subjects of multiple-choice questions;
    - commonsense: HellaSwag, ARC, WinoGrande, PIQA;
    - math: GSM8K, MATH;
    - code: HumanEval, MBPP.
- **How multiple-choice is scored** matters. Either compare the model's log-probabilities of each answer's text (normalized by length), or ask for the letter "A/B/C/D". Small models do much better with the first; large ones handle both.
- **Contamination**: if benchmark questions were in the training data, scores are inflated. Decontaminate training data (§15.3), and prefer newer or held-out benchmarks.

Benchmarks saturate quickly (MMLU went from ~44% for GPT-3 to ~90% within four years), so the field keeps moving to harder ones (Ch. 29).

!!! question "Check yourself"
    1. You ask a base model "What is the capital of France?" and it replies "What is the capital of Germany?" Is the model broken?
    2. Why do teams track held-out loss during pretraining, rather than only benchmarks?

    ??? success "Answers"
        1. No. A list of quiz questions is a very likely continuation of a lone question. Rephrase it as a document whose natural continuation is the answer (a Q&A transcript, or few-shot examples).
        2. The loss is available at every checkpoint, smooth and precise, so small improvements are visible. Benchmark scores are noisy (a few hundred questions; [ML5.7](../ml/evaluation.md#ml57-how-much-can-you-trust-a-test-score)), can sit near chance for small models, and saturate.

## Key takeaways

- Pretraining = next-token prediction on trillions of filtered, deduplicated tokens. It produces a base model that continues documents.
- Data quality is a first-order lever: extraction, heuristic and model-based filtering (FineWeb-Edu, DCLM), and MinHash deduplication.
- MinHash: $\Pr[\text{min-hashes agree}] = $ Jaccard similarity. LSH banding finds near-duplicate pairs at web scale.
- Compute $C\approx6ND$. MFU = useful FLOPs / peak FLOPs, typically 35–55%. Llama 3 405B: $3.8\times10^{25}$ FLOPs.
- Real runs face constant hardware failures and occasional loss spikes: checkpoint, monitor, roll back.
- Annealing on high-quality data and mid-training phases bridge pretraining and post-training.

## Exercises

1. Prove that the MinHash estimator with $k$ independent hashes has variance $J(1-J)/k$.
2. For LSH with $b = 14$ bands of $r = 8$, compute the candidate probability for $s = 0.5$, $0.75$, $0.9$.
3. A 70B model is trained on 15T tokens on 8,192 H100s at 45% MFU. How long does it take?
4. Why might deduplicating across all of Common Crawl globally *lower* data quality (FineWeb's finding)?
5. Write a few-shot prompt that gets a base model to classify the sentiment of movie reviews into "positive" or "negative".
6. **Code:** implement MinHash with 128 hash functions (e.g. `hash((seed, shingle))`) on 5-word shingles, and check that the estimated similarity of two overlapping paragraphs matches the exact Jaccard similarity.

??? success "Solutions"
    1. Each agreement indicator is Bernoulli($J$) (Thm 15.1), with variance $J(1-J)$. The average of $k$ independent ones has variance $J(1-J)/k\le1/(4k)$.
    2. $1-(1-s^8)^{14}$: $s = 0.5$: $1-(1-0.0039)^{14}\approx0.053$; $s = 0.75$: $1-(1-0.100)^{14}\approx0.77$; $s = 0.9$: $1-(1-0.430)^{14}\approx0.9996$.
    3. $C = 6\cdot70\times10^9\cdot15\times10^{12} = 6.3\times10^{24}$. Throughput $8192\cdot0.45\cdot989\times10^{12}\approx3.65\times10^{18}$ FLOP/s, so about $1.73\times10^6$ s ≈ 20 days.
    4. Content that recurs across many snapshots tends to be good (popular, maintained pages), and removing all but one copy shifts the remaining mixture toward pages that appear once, which are disproportionately low quality.
    5. Give 3–4 examples of `Review: ... Sentiment: positive/negative`, then the new review and `Sentiment:`, and compare the probabilities of " positive" and " negative".
    6. With 128 hashes, estimates should be within about ±0.05 of the exact value.

## Go deeper

!!! deeper "Optional: for the curious"
    - The probability behind MinHash: an average of $k$ independent coin flips concentrates around its mean, [§3.6 Law of large numbers](../math/probability.md#36-law-of-large-numbers-clt-and-monte-carlo); the full course: [Math in Depth: Random variables](../math-in-depth/probability/random-variables.md).
    - J. Leskovec, A. Rajaraman, J. Ullman, [*Mining of Massive Datasets*](http://www.mmds.org/), Ch. 3: shingling, MinHash and LSH with many worked examples (free book and lecture videos).
    - G. Penedo et al., [The FineWeb Datasets](https://arxiv.org/abs/2406.17557): every pipeline decision with its ablation, the best single read on web data.
    - Llama Team, [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783), §3: data mix, annealing, scaling-law planning and the reliability numbers of a 16K-GPU run.
    - Andrej Karpathy, [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) (4 h): a whole pretraining run on FineWeb-Edu, measuring tokens per second and MFU along the way.

## References

- G. Penedo et al., [The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557) (NeurIPS 2024).
- J. Li et al., [DataComp-LM: In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794) (2024).
- A. Broder, [On the resemblance and containment of documents](https://ieeexplore.ieee.org/document/666900) (1997), the origin of MinHash; J. Leskovec, A. Rajaraman, J. Ullman, [*Mining of Massive Datasets*](http://www.mmds.org/), Ch. 3 (MinHash and LSH).
- K. Lee et al., [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499) (ACL 2022).
- Llama Team, Meta, [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (2024).
- DeepSeek-AI, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) (2024).
- A. Chowdhery et al., [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311) (2022).
