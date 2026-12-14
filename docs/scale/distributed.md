---
seo_title: "Distributed Training & Mixed Precision for LLMs"
description: "The memory budget of training, fp32 to fp8 and why bf16 won, mixed precision, the roofline model, ring all-reduce with proof, and data, ZeRO, tensor and pipeline parallelism."
level: core
time: "75 min"
---

# 16. Distributed Training & Precision

!!! abstract "In this chapter"
    **You'll learn**

    - how much memory training really needs: 16 bytes per parameter, plus activations;
    - how floating-point formats from fp32 to fp8 trade range for precision, and why bf16 won;
    - how mixed precision trains in 16 bits without losing accuracy;
    - the roofline model: when an operation is limited by arithmetic and when by memory bandwidth;
    - how GPUs average gradients with an all-reduce, and why its cost barely depends on the number of GPUs;
    - data parallelism and its sharded form (ZeRO / FSDP), then the tensor, context, pipeline and expert parallelism used at frontier scale.

    **Why it matters:** no frontier model fits on one GPU, not even for one step. Parallelism and precision determine what can be trained at all, how fast, and at what cost.

!!! prereq "Before you start"
    - [M3 · Matrices](../essentials/matrices.md#what-a-matrix-multiplication-costs): a matmul costs $2mnk$ FLOPs, the numerator of the roofline model (§16.3).
    - [M5 · Gradients](../essentials/gradients.md#m55-stochastic-gradient-descent-and-mini-batches): a gradient is an average over a mini-batch, so the batch can be split across GPUs (§16.5).
    - [M5.6 · Adam](../essentials/gradients.md#adam-a-step-size-for-every-parameter): Adam keeps two extra numbers per parameter, the optimizer state counted in §16.1. (Full derivation, optional: [§5.6](../math/optimization.md#56-adaptive-methods-from-adagrad-to-adam).)
    - [Ch. 7 · Backpropagation](../nn/backprop.md#77-memory-activations-and-gradient-checkpointing): activations are stored for the backward pass (§7.7).
    - [Ch. 13 · The Transformer block](../transformer/block.md): the MLP and attention matmuls that get split across GPUs.
    - [Ch. 15 · Pretraining](pretraining.md#155-compute-accounting-and-mfu): compute budgets and MFU.

!!! watch "Watch & read"
    Umar Jamil, *Distributed Data Parallel (DDP) with PyTorch*: how gradients are averaged across GPUs, gradient accumulation and buckets, with code you can run on rented GPUs.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/toUSzwR0EV8" allowfullscreen loading="lazy"></iframe></div>

    More:

    - Hugging Face, [The Ultra-Scale Playbook: Training LLMs on GPU Clusters](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (2025): the best single resource on this chapter, with interactive memory calculators.
    - Google DeepMind, [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) (2025): rooflines and sharding from first principles.
    - H. He, [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html): compute, memory bandwidth and overhead, in one short essay.
    - Karpathy's [Let's reproduce GPT-2](https://www.youtube.com/watch?v=l8pRSuU81PU) covers mixed precision, `torch.compile` and DDP hands-on; Yannic Kilcher's [Turing-NLG, DeepSpeed and the ZeRO optimizer](https://www.youtube.com/watch?v=tC01FRB0M7w) walks through the ZeRO paper's figures.

---

## 16.1 The memory budget

**Before a single activation is stored, training with Adam costs 16 bytes per parameter.**

For a model with $\Psi$ parameters trained with AdamW in mixed precision (the standard setup; [Rajbhandari et al., ZeRO, 2020](https://arxiv.org/abs/1910.02054)):

| Item | Precision | Bytes per parameter | Why it's there |
|---|---|---|---|
| Weights (used in forward/backward) | bf16 | 2 | the matmuls run in 16 bits (§16.2) |
| Gradients | bf16 | 2 | the output of the backward pass |
| Master weights | fp32 | 4 | so that tiny updates aren't rounded away (§16.2) |
| Adam first moment $\mathbf{m}$ | fp32 | 4 | the running average of gradients (momentum) |
| Adam second moment $\mathbf{v}$ | fp32 | 4 | the running average of squared gradients (per-parameter step size) |
| **Total "model states"** | | **16** | |

!!! example "Worked example"
    - A 7B model: $16\times7\times10^9 = 112$ GB of model states.
    - A 70B model: $16\times70\times10^9 = 1.12$ TB.
    - An H100 has 80 GB.

On top of that come **activations**, which grow with batch × sequence length × width × depth (§13.4), plus temporary buffers and fragmentation. A rough estimate for one 4,096-token sequence through a 7B model (32 layers of width 4,096) is about 18 GB without recomputation, even with an attention kernel that never stores the $T\times T$ score matrix ([Korthikanti et al., 2022](https://arxiv.org/abs/2205.05198): about $34$ bytes per token, per layer, per unit of width). So training even a 7B model on one 80 GB GPU requires sharding or offloading.

!!! key "Key idea"
    Everything in this chapter is about splitting these bytes, and the computation, across many GPUs, without making the GPUs wait for each other.

## 16.2 Number formats

**A floating-point number spends its bits on two things: range (the exponent) and precision (the mantissa). Deep learning needs range more.**

A binary floating-point number with sign $s$, exponent $e$ and mantissa (fraction) $m$ represents

$$
(-1)^s\cdot2^{e-\text{bias}}\cdot(1.m)_2,
$$

where:

- the **sign bit** $s$ says positive or negative;
- the **exponent** $e$ picks a power of two, from tiny to huge (the bias lets it be negative): it sets the **range**;
- the **mantissa** $m$ gives the binary digits after the point: it sets the **precision**. The relative spacing between neighboring numbers (the machine epsilon) is $2^{-\#\text{mantissa bits}}$.

!!! example "Worked example: $\pi$ in bf16"
    $3.14159 = 2^1\times1.5708$. bf16 has 7 mantissa bits, so $1.5708$ is rounded to a multiple of $2^{-7}$: $1.5708\times128 = 201.06\to201$, and $201/128 = 1.5703125$. The stored value is $2\times1.5703125 = 3.140625$, off by 0.03%. Every bf16 number carries about 2–3 significant decimal digits.

| Format | Sign / exponent / mantissa | Max value | Machine ε | Use |
|---|---|---|---|---|
| fp32 | 1 / 8 / 23 | $3.4\times10^{38}$ | $1.2\times10^{-7}$ | master weights, optimizer state, reductions |
| tf32 | 1 / 8 / 10 | (fp32 range) | $9.8\times10^{-4}$ | internal matmul format on Ampere+ GPUs |
| fp16 | 1 / 5 / 10 | 65,504 | $9.8\times10^{-4}$ | older mixed precision; needs loss scaling |
| **bf16** | 1 / 8 / 7 | $3.4\times10^{38}$ | $7.8\times10^{-3}$ | standard training and inference format |
| fp8 E4M3 | 1 / 4 / 3 | 448 | 0.125 | forward-pass matmuls (H100+) |
| fp8 E5M2 | 1 / 5 / 2 | 57,344 | 0.25 | gradients (more range, less precision) |

<div class="fig" data-fig="c16-float-bits"></div>

**Why bf16 won.** bf16 (brain float, from Google) keeps fp32's 8 exponent bits, so it has the same range: gradients of $10^{-10}$ and activations of $10^{10}$ are both representable. fp16 has more precision but a tiny range: values below about $6\times10^{-8}$ underflow to 0, and above 65,504 overflow to infinity. Deep-learning values span many orders of magnitude, and range matters more than precision.

| Value | fp16 stores | bf16 stores |
|---|---|---|
| a gradient of $10^{-8}$ | 0 (underflow) | $1.0\times10^{-8}$ |
| an activation of 70,000 | $\infty$ (overflow) | 70,144 |
| $1.001$ | 1.00098 | 1.0 |

### Mixed precision

**Do the heavy arithmetic in 16 bits, but keep anything that accumulates small changes in 32 bits.** [Micikevicius et al. (2018)](https://arxiv.org/abs/1710.03740) made half-precision training work:

1. Keep an **fp32 master copy** of the weights. The update $\eta\cdot\Delta$ is often smaller than bf16's spacing near the weight's value (for a weight of 1.0, bf16 can't represent changes smaller than about 0.004), so updates applied directly in bf16 would be lost to rounding.
2. Run forward and backward matmuls in **half precision** on Tensor Cores (much faster, half the memory traffic), but **accumulate** dot products in fp32 inside the matmul.
3. Keep numerically sensitive ops (softmax, norms, losses, reductions) in fp32. PyTorch's `torch.autocast` does this automatically.
4. With fp16 only: **loss scaling**. Multiply the loss by a factor $S$ (e.g. $2^{16}$) before `backward()` so small gradients don't underflow, then divide the gradients by $S$ before the update. Dynamic loss scaling halves $S$ whenever an overflow (inf/NaN) appears and skips that step, and doubles it after a run of clean steps. bf16 doesn't need it.

### FP8 and FP4 { .optional }

H100s run fp8 matmuls at twice the bf16 rate. Because fp8's range is tiny, each tensor (or each block of a tensor) carries its own scale factor. DeepSeek-V3 trained a 671B MoE model largely in fp8, with scales per $1\times128$ activation tile and per $128\times128$ weight block, and with accumulation promoted to fp32 at regular intervals ([DeepSeek-AI, 2024](https://arxiv.org/abs/2412.19437)). Blackwell GPUs add 4-bit floating-point (FP4) formats, used mainly for inference so far.

!!! question "Check yourself"
    1. Why can bf16 store a gradient of $10^{-8}$ while fp16 can't?
    2. bf16 has *fewer* mantissa bits than fp16. Why is it still the preferred training format?
    3. If you stored everything (weights, gradients, both Adam moments) in bf16 and dropped the master weights, how many bytes per parameter would that be, and what would go wrong?

    ??? success "Answers"
        1. bf16 has fp32's 8 exponent bits, reaching down to about $10^{-38}$. fp16 has 5 exponent bits; its smallest positive number is about $6\times10^{-8}$.
        2. Range matters more than precision for training: with bf16 nothing overflows or underflows, so no loss scaling is needed. The missing precision is made up by fp32 accumulation inside matmuls and fp32 master weights.
        3. $2+2+2+2 = 8$ bytes. But updates smaller than about $0.4\%$ of a weight's size would round away to nothing, so training would stall.

## 16.3 GPUs and the roofline model

**A GPU can do about 300 arithmetic operations in the time it takes to read one byte from its memory. An operation runs at full speed only if it does enough math per byte it reads.**

A GPU has thousands of arithmetic units (grouped into streaming multiprocessors, with **Tensor Cores** for matrix multiply) and **HBM** memory. Roughly, for an NVIDIA H100 SXM:

| Resource | H100 SXM |
|---|---|
| bf16 dense matmul throughput | ≈ 989 TFLOP/s |
| fp8 dense matmul throughput | ≈ 1,979 TFLOP/s |
| HBM capacity / bandwidth | 80 GB / 3.35 TB/s |
| NVLink (GPU↔GPU within a node) | 900 GB/s total: 450 GB/s in each direction |
| InfiniBand (between nodes) | ≈ 50 GB/s per 400 Gb/s NIC, usually 8 NICs per node |

An operation's **arithmetic intensity** $I$ is FLOPs per byte moved to/from memory. The **roofline model** says achievable throughput is

$$
\text{FLOP/s} = \min(\text{peak FLOP/s},\ I\times\text{bandwidth}).
$$

The crossover ("ridge point") for an H100 is $989/3.35\approx295$ FLOPs per byte. Below it an operation is **memory-bound** (waiting for data); above it, **compute-bound** (waiting for arithmetic).

!!! example "Worked example: three operations on an H100"
    | Operation | FLOPs per byte $I$ | Best case | Share of peak |
    |---|---|---|---|
    | residual add $a+b$ in bf16: 1 FLOP, read 4 bytes, write 2 | $1/6\approx0.17$ | $0.17\times3.35\approx0.56$ TFLOP/s | 0.06% |
    | an $8192\times8192$ linear layer on 1 token (decoding) | $\approx1$ | $\approx3.35$ TFLOP/s | 0.3% |
    | the same layer on 256 tokens at once | $\approx241$ | $\approx807$ TFLOP/s | 82% |

    (For a $d\times d$ layer on $B$ tokens: $2d^2B$ FLOPs over $2(d^2+2dB)$ bytes, so $I = B/(1+2B/d)$.)

<div class="fig" data-fig="c16-roofline"></div>

!!! theorem "Proposition 16.1 (Matmul intensity)"
    Multiplying $(m\times k)$ by $(k\times n)$ in bf16 costs $2mkn$ FLOPs and moves at least $2(mk+kn+mn)$ bytes. For square $n\times n$ matrices the intensity is $\frac{2n^3}{6n^2} = \frac n3$ FLOPs/byte, so matmuls are compute-bound for $n\gtrsim900$ on an H100.

**Elementwise ops** (adding a bias, GELU, dropout, residual adds) do about 1 FLOP per element while moving 4+ bytes: intensity below 1. They're entirely **memory-bound**. This is why **kernel fusion** matters: `torch.compile` fuses chains of elementwise ops into one kernel that reads its input once and writes its output once, and FlashAttention fuses the whole attention computation (Ch. 19). It's also why LLM *decoding* at small batch sizes is memory-bound: each step reads all the weights to do only $2$ FLOPs per weight per sequence (Ch. 19).

!!! question "Check yourself"
    1. A kernel does 10 FLOPs per byte on an H100. Is it compute- or memory-bound, and what is its best-case throughput?
    2. Why does fusing a GELU into the matmul before it speed things up, even though it does the same arithmetic?

    ??? success "Answers"
        1. Memory-bound (10 is far below the ridge point of 295). Best case $10\times3.35 = 33.5$ TFLOP/s, about 3% of peak.
        2. Unfused, the matmul writes its output to HBM and the GELU kernel reads it back and writes its own output: two extra trips through memory for a memory-bound op. Fused, the GELU is applied while the result is still in fast on-chip memory.

## 16.4 Collective communication

**Distributed training is built from a handful of group operations. The workhorse is the all-reduce: every GPU ends up with the sum of everyone's tensors.**

The operations, across $p$ GPUs:

- **all-reduce**: every GPU ends with the sum of all GPUs' tensors (used to average gradients);
- **reduce-scatter**: every GPU ends with one $1/p$ slice of the sum;
- **all-gather**: every GPU ends with the concatenation of all GPUs' slices;
- **all-to-all**: every GPU sends a different slice to every other GPU (used by MoE, §16.10).

!!! example "Worked example: two GPUs"
    | Operation | GPU 0 before | GPU 1 before | GPU 0 after | GPU 1 after |
    |---|---|---|---|---|
    | all-reduce | $[1, 2]$ | $[3, 4]$ | $[4, 6]$ | $[4, 6]$ |
    | reduce-scatter | $[1, 2]$ | $[3, 4]$ | $[4]$ | $[6]$ |
    | all-gather | $[4]$ | $[6]$ | $[4, 6]$ | $[4, 6]$ |

    The last two rows together give the first: **an all-reduce is a reduce-scatter followed by an all-gather.**

!!! theorem "Proposition 16.2 (Ring all-reduce is bandwidth-optimal)"
    Arrange $p$ GPUs in a ring. All-reducing $n$ bytes takes $2(p-1)$ steps, in each of which every GPU sends $n/p$ bytes to its neighbor. Each GPU sends $2\frac{p-1}{p}n$ bytes in total, **independent of $p$** for large $p$ (≈ $2n$), and no algorithm can do better than $\approx 2\frac{p-1}{p}n$ per GPU.

??? proof "Proof (optional)"
    **Step 1 · Split.** Cut the tensor into $p$ chunks of $n/p$ bytes.

    **Step 2 · Reduce-scatter around the ring.** In step $j$, GPU $i$ sends chunk $(i-j)\bmod p$ to GPU $i+1$, which adds it to its own copy. Each chunk travels around the ring collecting one more GPU's contribution per step. After $p-1$ steps, each GPU holds one chunk fully summed.

    **Step 3 · All-gather around the ring.** Circulate the summed chunks around the ring for another $p-1$ steps, so every GPU receives every summed chunk.

    **Step 4 · Count.** Each of the $2(p-1)$ steps moves $n/p$ bytes per GPU, so the total is $2(p-1)n/p$.

    **Step 5 · Lower bound.** Each GPU must receive the contributions to the $(p-1)/p$ of the result it doesn't own, at least $\frac{p-1}{p}n$ bytes for the reduction, and then the reduced values of those chunks, another $\frac{p-1}{p}n$. $\blacksquare$

The time is about $2n/\text{bandwidth}$ plus a latency term per step. NCCL implements ring and tree variants.

For a 7B model in bf16, an all-reduce of the 14 GB of gradients moves about $2\times14 = 28$ GB per GPU per step. That takes about 60 ms over NVLink (450 GB/s each way) but about 0.6 s over a single 50 GB/s link. **Where GPUs are connected determines which parallelism you can afford.**

## 16.5 Data parallelism (DDP)

**Every GPU holds a full copy of the model and processes a different slice of the batch; the gradients are averaged before every step.**

Each of $p$ GPUs holds a **full replica** of the model, processes a different slice of the batch, and the gradients are **all-reduced** (averaged) before the identical optimizer step on every GPU. Mathematically it's the same as training with a $p$-times larger batch (§14.6, gradient accumulation across devices): the mini-batch gradient is an average ([M5.5](../essentials/gradients.md#m55-stochastic-gradient-descent-and-mini-batches)), and an average of $p$ averages over equal slices is the average over the whole batch.

PyTorch's `DistributedDataParallel` overlaps communication with computation: gradients are grouped into buckets, and each bucket's all-reduce starts as soon as backward has produced it, while backward continues on earlier layers.

```python
# launch:  torchrun --nproc_per_node=8 train.py
import torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

dist.init_process_group("nccl")
rank = dist.get_rank()
torch.cuda.set_device(rank % torch.cuda.device_count())
model = DDP(GPT(cfg).cuda())           # same init on every rank (broadcast from rank 0)
# each rank reads a DIFFERENT shard of data; loss.backward() now all-reduces gradients
```

**Limitation:** every GPU still holds all 16 bytes per parameter. DDP alone can't train anything over about 5B parameters on 80 GB GPUs.

## 16.6 Sharded data parallelism: ZeRO and FSDP

**DDP stores the same optimizer state, gradients and weights on every GPU. ZeRO stores each piece once, spread across the GPUs, and fetches it when needed.**

ZeRO ([Rajbhandari et al., 2020](https://arxiv.org/abs/1910.02054)) removes the redundancy: with $N_d$ data-parallel GPUs, each keeps only $1/N_d$ of the model states.

| Stage | Sharded across GPUs | Memory per GPU ($\Psi$ params) | Communication vs DDP |
|---|---|---|---|
| DDP | nothing | $16\Psi$ | 1× |
| ZeRO-1 | optimizer states | $4\Psi + 12\Psi/N_d$ | 1× |
| ZeRO-2 | + gradients | $2\Psi + 14\Psi/N_d$ | 1× |
| ZeRO-3 / **FSDP** | + weights | $16\Psi/N_d$ | 1.5× |

Read each formula as "what is still replicated + what is now split". In ZeRO-1, the 4 bytes of bf16 weights and gradients stay on every GPU, and the 12 bytes of fp32 master weights and Adam moments are split $N_d$ ways.

!!! example "Worked example: a 7B model on 8 GPUs"
    - DDP: $16\times7 = 112$ GB per GPU. Doesn't fit.
    - ZeRO-1: $4\times7 + 12\times7/8 = 28 + 10.5 = 38.5$ GB.
    - ZeRO-2: $2\times7 + 14\times7/8 = 14 + 12.25 = 26.25$ GB.
    - ZeRO-3 / FSDP: $112/8 = 14$ GB, leaving room for activations.

<div class="fig" data-fig="c16-memory"></div>

In ZeRO-3 / FSDP, each layer's weights are **all-gathered** just before use (forward and again in backward) and freed afterwards, and gradients are **reduce-scattered** so that each GPU receives only its own slice for its optimizer step. The extra all-gather is the 1.5× communication; it's overlapped with compute by prefetching the next layer. With 64 GPUs, a 70B model's 1.12 TB of states becomes 17.5 GB per GPU. PyTorch implements this as FSDP (`torch.distributed.fsdp.fully_shard`).

!!! question "Check yourself"
    1. Why is ZeRO-1 free in communication, compared with DDP?
    2. What does ZeRO not shard at all, and what can you do about it?
    3. Going from 8 to 64 GPUs with ZeRO-3, by what factor does the per-GPU memory for model states shrink?

    ??? success "Answers"
        1. DDP's all-reduce is a reduce-scatter plus an all-gather (§16.4). ZeRO-1 does exactly those two: reduce-scatter the gradients so each GPU gets the slice it updates, then all-gather the updated weights. Same bytes, different bookkeeping.
        2. Activations: each GPU processes its own micro-batch and keeps its own activations. Use activation checkpointing (§7.7), smaller micro-batches, or split the sequence or the matmuls across GPUs (§16.7–16.8).
        3. By 8: $16\Psi/N_d$ is inversely proportional to $N_d$.

## 16.7 Tensor parallelism

**When one layer's weights and activations are too big for a GPU, split each matrix multiplication itself across several GPUs.**

When even one layer's activations and weights are too big, or the batch per GPU gets too small, split **individual matrix multiplications** across GPUs. Megatron-LM ([Shoeybi et al., 2019](https://arxiv.org/abs/1909.08053)) does this for the MLP with no communication in the middle.

!!! theorem "Proposition 16.3 (Column-then-row parallel MLP)"
    Split $\mathbf{W}_1\in\R^{d_\text{ff}\times d}$ by rows (output features) into $\mathbf{W}_1^{(1)},\dots,\mathbf{W}_1^{(p)}$, and $\mathbf{W}_2\in\R^{d\times d_\text{ff}}$ by the matching columns into $\mathbf{W}_2^{(1)},\dots,\mathbf{W}_2^{(p)}$. Then

    $$
    \mathbf{W}_2\,\phi(\mathbf{W}_1\mathbf{x}) = \sum_{i=1}^p\mathbf{W}_2^{(i)}\,\phi(\mathbf{W}_1^{(i)}\mathbf{x}).
    $$

    GPU $i$ computes one term with only its own slices. A single **all-reduce** at the end sums them.

You can check it in four lines of NumPy, with $d = 4$, $d_\text{ff} = 8$ and $p = 2$ "GPUs":

```python
import numpy as np
relu = lambda z: np.maximum(z, 0)
W1, W2, x = np.random.randn(8, 4), np.random.randn(4, 8), np.random.randn(4)
full  = W2 @ relu(W1 @ x)                                        # one GPU
split = W2[:, :4] @ relu(W1[:4] @ x) + W2[:, 4:] @ relu(W1[4:] @ x)   # GPU 0 + GPU 1
print(np.allclose(full, split))   # True
```

??? proof "Proof (optional)"
    **Step 1 · Stack.** $\mathbf{W}_1\mathbf{x}$ is the stack of the blocks $\mathbf{W}_1^{(i)}\mathbf{x}$.

    **Step 2 · Elementwise.** Because $\phi$ acts elementwise, $\phi(\mathbf{W}_1\mathbf{x})$ is the stack of the blocks $\phi(\mathbf{W}_1^{(i)}\mathbf{x})$.

    **Step 3 · Block product.** Multiplying a column-blocked matrix by a row-blocked vector gives the sum of the block products. $\blacksquare$

    (This is why the nonlinearity must be elementwise. Splitting $\mathbf{W}_1$ the other way would need an all-reduce *before* $\phi$, since $\phi(a+b)\ne\phi(a)+\phi(b)$.)

Attention splits the same way: **assign heads to GPUs** (column-split $\mathbf{W}_Q,\mathbf{W}_K,\mathbf{W}_V$ by head, row-split $\mathbf{W}_O$), so attention needs one all-reduce too. Each block costs two all-reduces in the forward pass and two in the backward pass, on activations of size $B\times T\times d$. That's frequent, latency-sensitive communication, so tensor parallelism (TP) is used **within a node** over NVLink, typically with TP = 8.

**Sequence parallelism** ([Korthikanti et al., 2022](https://arxiv.org/abs/2205.05198)) additionally splits the LayerNorm and dropout regions along the sequence dimension, turning each all-reduce into a reduce-scatter plus an all-gather and removing duplicated activation memory.

## 16.8 Context parallelism { .optional }

For very long sequences (128K+ tokens), even one sequence's activations don't fit on a GPU. **Context parallelism** splits the sequence across GPUs. Each GPU holds a chunk of the queries, keys and values.

- Attention needs every query to see every (earlier) key, so the K/V chunks are passed around a ring of GPUs (**ring attention**, [Liu et al., 2023](https://arxiv.org/abs/2310.01889)).
- Partial results from each chunk are merged exactly with the online-softmax trick (Ch. 19).
- Causal masking makes the work uneven (late chunks attend to more keys). This is fixed by giving each GPU one chunk from the start and one from the end of the sequence.

## 16.9 Pipeline parallelism { .optional }

Split the model **by layers** into $p$ stages on different GPUs (or nodes). Activations flow forward from stage to stage, and gradients flow back. Only activations at stage boundaries cross the network, which is cheap enough for slower inter-node links.

The problem is idle time. A naive schedule keeps only one stage busy at a time. Splitting the batch into $m$ **micro-batches** lets stages work on different micro-batches at once (GPipe, [Huang et al., 2019](https://arxiv.org/abs/1811.06965)).

<div class="fig" data-fig="c16-pipeline"></div>

!!! theorem "Proposition 16.4 (Pipeline bubble)"
    With $p$ stages and $m$ micro-batches (GPipe schedule, all forwards then all backwards), the fraction of idle time is

    $$
    \text{bubble} = \frac{p-1}{m+p-1}.
    $$

??? proof "Proof (optional)"
    **Step 1 · Unit time.** Let each stage take one time unit per micro-batch in the forward pass.

    **Step 2 · Fill and drain.** The last stage starts the first micro-batch at time $p-1$ (it must wait for the $p-1$ stages before it) and finishes the last at $m+p-1$. So the forward phase takes $m+p-1$ units, while each stage does only $m$ units of work.

    **Step 3 · Backward is symmetric**, so the same fraction holds for the whole step. Idle fraction: $\frac{(m+p-1)-m}{m+p-1} = \frac{p-1}{m+p-1}$. $\blacksquare$

With $p = 16$ stages you need $m\gg16$ micro-batches to make the bubble small (e.g. $m = 128$ gives 10.5%).

- **1F1B** schedules ([PipeDream](https://arxiv.org/abs/1806.03377), Megatron) interleave one forward and one backward per micro-batch: same bubble, but far less activation memory, since only $p$ micro-batches are in flight.
- **Interleaved** schedules give each GPU several non-adjacent chunks of layers, shrinking the bubble by that factor at the cost of more communication.
- DeepSeek-V3's **DualPipe** feeds micro-batches from both ends of the pipeline and overlaps computation with communication.

## 16.10 Expert parallelism { .optional }

In a mixture-of-experts model (Ch. 20), each token is routed to a few of many experts. **Expert parallelism** places different experts on different GPUs. Each MoE layer then needs two **all-to-all** exchanges: dispatch each token to the GPUs holding its experts, and combine the results back. All-to-all traffic across nodes is the main bottleneck of MoE training, which is why DeepSeek-V3 restricts each token to experts on at most 4 nodes and wrote custom communication kernels.

## 16.11 Putting it together: 4-D parallelism

**Real runs combine several kinds of parallelism, and put the most communication-hungry kind on the fastest links.**

A GPU's "coordinates" are (data-parallel rank, pipeline stage, tensor-parallel rank, context-parallel rank):

| Axis | Splits | Communication | Placed on |
|---|---|---|---|
| Tensor (TP) | each matmul | 2 all-reduces per block per pass, on activations | within a node (NVLink) |
| Context (CP) | the sequence | ring exchange of K/V | within or across nodes |
| Pipeline (PP) | layers | point-to-point activations between stages | across nodes |
| Data (DP, FSDP) | the batch | gradient reduce-scatter / weight all-gather, once per step | across nodes, outermost |

Llama 3 405B pretraining on 16,384 H100s used **TP = 8, PP = 16, DP = 128** at 8K context, and **TP = 8, CP = 16, PP = 16, DP = 8** for the long-context stage at 128K ([Meta, 2024](https://arxiv.org/abs/2407.21783), Table 4), with the data-parallel axis using FSDP-style sharding. That configuration reached 38–43% MFU. (Check: $8\times16\times128 = 8\times16\times16\times8 = 16{,}384$.)

!!! tip "Rules of thumb"
    1. Use FSDP/ZeRO alone if the model's states fit when sharded across your GPUs and the per-GPU batch is reasonable. It's the simplest option.
    2. Add tensor parallelism (≤ 8, within a node) when per-GPU activations or memory are still too large.
    3. Add pipeline parallelism to span many nodes with large models.
    4. Add context parallelism for long sequences, and expert parallelism for MoE.
    5. Use activation checkpointing (§7.7) to trade about 33% more compute for much less activation memory.

!!! question "Check yourself"
    1. You fine-tune a 13B model on one node of 8 H100s. Which parallelism do you try first?
    2. Why is tensor parallelism kept inside a node, while data parallelism spans nodes?

    ??? success "Answers"
        1. FSDP (ZeRO-3) alone: $16\times13/8 = 26$ GB of model states per GPU, leaving room for activations. Add activation checkpointing if needed. No TP or PP required.
        2. TP communicates activations several times per layer, so it needs NVLink's bandwidth and low latency. DP communicates once per step and overlaps it with the backward pass, so slower inter-node links suffice.

## Key takeaways

- Mixed-precision AdamW costs **16 bytes per parameter** (bf16 weights and gradients, fp32 master weights and two moments), plus activations.
- bf16 has fp32's range with less precision; it doesn't need loss scaling. Keep fp32 master weights and accumulations. FP8 needs fine-grained scaling.
- Roofline: matmuls are compute-bound for large dimensions; elementwise ops are memory-bound, so fuse kernels.
- Ring all-reduce moves about $2n$ bytes per GPU regardless of GPU count.
- DDP replicates; ZeRO/FSDP shards states ($16\Psi/N_d$); TP splits matmuls (column then row, one all-reduce); PP splits layers (bubble $\frac{p-1}{m+p-1}$); CP splits sequences; EP splits experts (all-to-all).

## Exercises

1. How much memory do the model states of a 13B model take with DDP, ZeRO-1, ZeRO-2 and ZeRO-3 on 32 GPUs?
2. Find the largest number below 1.0 and the smallest number above 1.0 in bf16. What does this mean for an update of $10^{-4}$ to a weight of 1.0?
3. For a matmul of $(4096\times4096)$ by $(4096\times B)$ (a linear layer applied to $B$ tokens), compute the arithmetic intensity as a function of $B$. At what $B$ does it become compute-bound on an H100?
4. Show that tensor-parallel attention (heads split across GPUs) needs only one all-reduce in the forward pass.
5. With $p = 8$ pipeline stages, how many micro-batches are needed to keep the bubble under 5%?
6. A 70B model trains with TP = 8, PP = 4, DP = 32. How many GPUs is that, and how many bytes of model states does each GPU hold if DP also uses ZeRO-1?

??? success "Solutions"
    1. $\Psi = 13\times10^9$: DDP $208$ GB; ZeRO-1 $52+156/32 = 56.9$ GB; ZeRO-2 $26+182/32 = 31.7$ GB; ZeRO-3 $208/32 = 6.5$ GB.
    2. bf16 has 7 mantissa bits, so just above 1.0 the spacing is $2^{-7} = 0.0078$, giving 1.0078; just below 1.0 the spacing is $2^{-8}$, giving 0.9961. An update of $10^{-4}$ rounds away to nothing, which is why fp32 master weights are needed.
    3. FLOPs $2\cdot4096^2B$; bytes $\approx2(4096^2+4096B+4096B)$. For $B\ll4096$, intensity $\approx B$ FLOPs/byte, so compute-bound needs $B\gtrsim300$. That's why decoding with small batches is memory-bound (Ch. 19).
    4. Each GPU computes its heads' outputs $\operatorname{head}_h\mathbf{W}_O^{(h)}$ entirely locally (the row-split of $\mathbf{W}_O$ matches the head split), and the full output is the sum over heads (§12.6). One all-reduce computes the sum.
    5. $\frac{7}{m+7}<0.05$ means $m>133$, so $m\ge134$.
    6. $8\cdot4\cdot32 = 1024$ GPUs. TP × PP split the parameters 32 ways: $70\text{B}/32 = 2.19$B parameters per GPU. With ZeRO-1 across the 32 DP ranks: $4\cdot2.19 + 12\cdot2.19/32\approx8.75+0.82\approx9.6$ GB.

## Go deeper

!!! deeper "Optional: for the curious"
    - The optimizer whose state fills most of the memory: [§5.6 Adaptive methods: from AdaGrad to Adam](../math/optimization.md#56-adaptive-methods-from-adagrad-to-adam).
    - Hugging Face, [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): every parallelism axis with measured benchmarks and memory profiles, from 1 GPU to thousands.
    - Google DeepMind, [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): a free book that derives rooflines, sharding and collective costs from first principles (the [GPU chapter](https://jax-ml.github.io/scaling-book/gpus/) has the H100's numbers).
    - PyTorch, [FSDP tutorial video series](https://www.youtube.com/playlist?list=PL_lsbAsL_o2BT6aerEKgIoufVD_fodnuT): FSDP from the people who build it.
    - D. Narayanan et al., [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473): how TP, PP and DP compose at thousands of GPUs.

## References

- S. Rajbhandari et al., [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) (SC 2020).
- P. Micikevicius et al., [Mixed Precision Training](https://arxiv.org/abs/1710.03740) (ICLR 2018); P. Micikevicius et al., [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) (2022).
- M. Shoeybi et al., [Megatron-LM](https://arxiv.org/abs/1909.08053) (2019); D. Narayanan et al., [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473) (SC 2021).
- Y. Huang et al., [GPipe](https://arxiv.org/abs/1811.06965) (NeurIPS 2019).
- V. Korthikanti et al., [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198) (2022).
- H. Liu, M. Zaharia, P. Abbeel, [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889) (2023).
- Y. Zhao et al., [PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/abs/2304.11277) (VLDB 2023).
- Hugging Face, [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (2025).
