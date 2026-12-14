---
seo_title: "Modern LLM Architectures: Llama, Mixture-of-Experts, MLA"
description: "Every change from GPT-2 to Llama 3 and why, a Llama-style model in code, real open-model configs, mixture-of-experts routing and load balancing, and DeepSeek's multi-head latent attention."
level: core
time: "75 min"
---

# 20. Modern Architectures

!!! abstract "In this chapter"
    **You'll learn**

    - the exact list of changes from GPT-2 to Llama 3, and why each one was made;
    - how to read a model's configuration table and count its parameters from it;
    - how a mixture-of-experts (MoE) layer routes each token to a few expert FFNs, and how the load is kept balanced;
    - how GQA, MQA and DeepSeek's multi-head latent attention (MLA) shrink the KV cache, with the arithmetic;
    - local, global and sliding-window attention patterns for long contexts;
    - how text models become multimodal, plus (optional) state-space and hybrid models and multi-token prediction.

    **Why it matters:** this is what frontier and open models actually look like in 2025–2026. When you read a new model card or technical report, this chapter tells you what each line means.

!!! prereq "Before you start"
    - [Ch. 13 · The Transformer block](../transformer/block.md) and [Ch. 14 · GPT from scratch](../transformer/gpt.md): the GPT-2 block that every change below modifies.
    - [Ch. 19 §19.2 · The KV cache](../inference/efficient.md#192-the-kv-cache): what the cache stores and why its size limits serving.
    - [M6 §M6.5 · Softmax](../essentials/probability.md#m65-softmax-and-temperature): the MoE router is a softmax over experts.
    - [M3 §M3.7 · Rank and low-rank matrices](../essentials/matrices.md#m37-rank-and-low-rank-matrices): MLA caches a low-dimensional summary and expands it with a matrix.
    - Helpful, not required: [Ch. 16 §16.10](../scale/distributed.md#1610-expert-parallelism) (how experts are spread across GPUs).

!!! watch "Watch & read"
    Umar Jamil, *LLaMA explained*: RMSNorm, rotary embeddings, the KV cache, grouped-query attention and SwiGLU, one component at a time, with diagrams. It is the visual companion to §20.1.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/Mn_9W1nCFLo" allowfullscreen loading="lazy"></iframe></div>

    - Umar Jamil, [Mistral / Mixtral explained](https://www.youtube.com/watch?v=UiX8K-xBUpE): sliding-window attention and sparse mixture of experts (§20.2, §20.4).
    - Welch Labs, [How DeepSeek rewrote the Transformer](https://www.youtube.com/watch?v=0VLAoVGf_74): a beautifully animated explanation of multi-head latent attention (§20.3).
    - S. Raschka, [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison) (2025): a clear side-by-side of DeepSeek-V3, Llama 4, Qwen3, Gemma 3, gpt-oss and others.
    - Primary sources: Meta, [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (2024) and DeepSeek-AI, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) (2024), the two most detailed open technical reports. Our [`code/llama.py`](https://github.com/kdellis135/llm_deep_dive/blob/main/code/llama.py) is a compact, tested Llama-style model.

---

## 20.1 From GPT-2 to Llama

**The Llama recipe is the GPT-2 block with a handful of proven parts swapped in, plus a bigger vocabulary and far more data.**

The "Llama recipe" (Touvron et al., [2023a](https://arxiv.org/abs/2302.13971), [2023b](https://arxiv.org/abs/2307.09288); Meta, 2024) is a set of changes to the GPT-2 block. Each one was proven elsewhere first, and together they are now nearly universal:

| Component | GPT-2 (2019) | Llama 3 (2024) | Why | Chapter |
|---|---|---|---|---|
| Normalization | LayerNorm | **RMSNorm** | as good, cheaper (no mean, no bias) | §8.3 |
| Positions | learned absolute, added at input | **RoPE** on q, k in every layer | relative positions, extendable context | §11.5 |
| FFN | GELU, $4d$ hidden | **SwiGLU**, $\approx3.5d$ hidden | better loss per parameter | §13.2 |
| Attention | MHA | **GQA** (8 KV heads) | 8× smaller KV cache | §19.2 |
| Biases | everywhere | **none** | no benefit; better stability | |
| Embeddings | tied | untied (large models) | small cost at scale, slightly better | §11.1 |
| Vocabulary | 50,257 | 128,256 | shorter sequences, multilingual | §10.8 |
| Context | 1,024 | 8K → 128K | RoPE base 500K + scaling | §11.6 |
| Data | 10B tokens | 15.6T tokens | overtraining for inference efficiency | §17.4 |

!!! recall "Refresher: RMSNorm"
    LayerNorm subtracts the mean and divides by the standard deviation. RMSNorm skips the mean: it divides each vector $\mathbf{x}\in\R^d$ by its root-mean-square, then multiplies by a learned gain $\mathbf{g}$:

    $$
    \operatorname{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\sqrt{\frac1d\sum_{i=1}^d x_i^2+\epsilon}}\odot\mathbf{g}.
    $$

    For $\mathbf{x} = (3, 4)$: $\sqrt{(9+16)/2}\approx3.54$, so the output is about $(0.85, 1.13)\odot\mathbf{g}$.

RMSNorm in code (note the computation in fp32, for stability under bf16):

```python
--8<-- "code/llama.py:rmsnorm"
```

The complete model, with the KV-cached generation loop of §19.2:

```python
--8<-- "code/llama.py:model"
```

Compare with `gpt.py` (Ch. 14): the structure is identical (embedding → blocks with residual pre-norm attention and FFN → final norm → output projection). Only the components inside changed.

### Real configurations

Every model card has a table like this one. The columns are the number of layers $L$, the width $d$ of the residual stream, the number of query heads $H$ and of key/value heads $H_{kv}$, the FFN's hidden width, the vocabulary size and the context length.

| Model | Params | $L$ | $d$ | $H$ / $H_{kv}$ | FFN hidden | Vocab | Context |
|---|---|---|---|---|---|---|---|
| GPT-2 small | 124M | 12 | 768 | 12 / 12 | 3,072 (GELU) | 50,257 | 1K |
| GPT-3 | 175B | 96 | 12,288 | 96 / 96 | 49,152 | 50,257 | 2K |
| Mistral 7B | 7.2B | 32 | 4,096 | 32 / 8 | 14,336 | 32,000 | 32K (sliding window 4K) |
| Llama 3 8B | 8.0B | 32 | 4,096 | 32 / 8 | 14,336 | 128,256 | 128K (3.1) |
| Llama 3 70B | 70.6B | 80 | 8,192 | 64 / 8 | 28,672 | 128,256 | 128K |
| Llama 3 405B | 405B | 126 | 16,384 | 128 / 8 | 53,248 | 128,256 | 128K |

!!! example "Worked example: where Llama 3 8B's 8 billion parameters are"
    The head dimension is $d/H = 4096/32 = 128$. With 8 KV heads, keys and values are $8\times128 = 1{,}024$ wide.

    | Part | Matrices | Parameters |
    |---|---|---|
    | Attention, per layer | $\mathbf{W}_Q, \mathbf{W}_O$: $4096\times4096$; $\mathbf{W}_K, \mathbf{W}_V$: $4096\times1024$ | $2\cdot4096^2+2\cdot4096\cdot1024 = 41.9$M |
    | SwiGLU FFN, per layer | three matrices of $4096\times14336$ | $3\cdot4096\cdot14336 = 176.2$M |
    | All 32 layers | $32\times(41.9 + 176.2)$M (+ tiny norms) | 6.98B |
    | Embedding + output (untied) | $2\times128{,}256\times4096$ | 1.05B |
    | **Total** | | **8.03B** |

    Two lessons: the FFNs hold about 80% of the layer parameters, and the large vocabulary alone costs a billion parameters.

!!! question "Check yourself"
    1. Which two rows of the Llama recipe are mainly about *inference* cost rather than quality?
    2. In Llama 3 8B, why is $\mathbf{W}_K$ $4096\times1024$ rather than $4096\times4096$?
    3. Llama 3 70B has $d = 8192$ and 64 query heads. What is its head dimension, and how wide are its keys?

    ??? success "Answers"
        1. GQA (an 8× smaller KV cache, §19.2) and training on far more data than compute-optimal (a smaller model reaches the same quality, so it is cheaper to serve, §17.4).
        2. Keys are computed only for the 8 KV heads, each 128 wide: $8\times128 = 1024$. Each group of 4 query heads shares one key head.
        3. $8192/64 = 128$; keys are $8\times128 = 1024$ wide, the same as in the 8B model.

## 20.2 Mixture of experts

**An MoE layer has many FFNs (the "experts") but runs only a few of them for each token.**

A dense model uses every parameter for every token. A **mixture-of-experts (MoE)** model replaces each FFN with $E$ expert FFNs and a **router** that sends each token to only $k$ of them ([Shazeer et al., 2017](https://arxiv.org/abs/1701.06538); [Fedus et al., Switch Transformer, 2022](https://arxiv.org/abs/2101.03961)). Think of a triage desk that sends each patient to two of eight specialists.

<div class="fig" data-fig="c20-moe-routing"></div>

The router is one small matrix followed by a softmax:

$$
\mathbf{p} = \softmax(\mathbf{W}_r\mathbf{x})\in\R^E,\qquad \mathcal{T} = \operatorname{top-}k(\mathbf{p}),\qquad \operatorname{MoE}(\mathbf{x}) = \sum_{e\in\mathcal{T}}\frac{p_e}{\sum_{e'\in\mathcal{T}}p_{e'}}\operatorname{FFN}_e(\mathbf{x}).
$$

- $\mathbf{x}\in\R^d$ is one token's vector in the residual stream.
- $\mathbf{W}_r\in\R^{E\times d}$ is the router: one score per expert. $\mathbf{p}$ turns the scores into probabilities.
- $\mathcal{T}$ is the set of the $k$ experts with the largest $p_e$.
- The output mixes only those $k$ experts' outputs, with their probabilities renormalized to sum to 1. The other $E-k$ experts are not computed at all.

!!! example "Worked example: routing one token"
    Take $E = 4$ experts, $k = 2$, and router scores $\mathbf{W}_r\mathbf{x} = (2.0, 1.0, 0.5, -1.0)$.

    1. Softmax: $\mathbf{p} = (0.609, 0.224, 0.136, 0.030)$.
    2. Top 2: experts 1 and 2, with $0.609 + 0.224 = 0.834$.
    3. Renormalize: weights $0.609/0.834 = 0.731$ and $0.224/0.834 = 0.269$.
    4. Output: $0.731\cdot\operatorname{FFN}_1(\mathbf{x}) + 0.269\cdot\operatorname{FFN}_2(\mathbf{x})$.

    Half the expert parameters did no work for this token.

This decouples **total parameters** (capacity: knowledge, skills) from **active parameters** (compute per token). A model can know much more for the same FLOPs per token.

```python
--8<-- "code/moe.py:moe"
```

The implementation loops over experts and gathers each expert's tokens. Production kernels do the same thing with grouped matmuls, and across GPUs with all-to-all communication (§16.10).

### Load balancing

**Left alone, routers collapse.** A few experts get most tokens, train faster, get chosen even more, and the rest are wasted. The figure above shows the start of it: one popular expert takes far more than its share.

The Switch Transformer adds an auxiliary loss that is small when the load is even:

$$
\mathcal{L}_\text{aux} = E\sum_{e=1}^Ef_e\,P_e,\qquad f_e = \text{fraction of tokens routed to }e,\quad P_e = \text{mean router probability of }e.
$$

!!! example "Worked example: balanced vs skewed"
    With $E = 4$ and routing that matches the probabilities ($f_e = P_e$):

    | Router probabilities $P$ | $\mathcal{L}_\text{aux} = 4\sum_e P_e^2$ |
    |---|---|
    | $(0.25, 0.25, 0.25, 0.25)$ (balanced) | $4\times4\times0.0625 = 1.00$ |
    | $(0.4, 0.3, 0.2, 0.1)$ | $4\times0.30 = 1.20$ |
    | $(0.7, 0.1, 0.1, 0.1)$ (one popular expert) | $4\times0.52 = 2.08$ |

    The more uneven the load, the larger the loss. Proposition 20.1 says 1 is the minimum.

!!! theorem "Proposition 20.1 (The balance loss is minimized by uniform routing)"
    If routing matches the router probabilities ($f_e = P_e$, as in expectation for $k = 1$), then $\mathcal{L}_\text{aux} = E\sum_eP_e^2\ge1$, with equality iff $P_e = 1/E$ for all $e$.

??? proof "Proof (optional)"
    **Step 1 · Substitute $f_e = P_e$.** The loss becomes $E\sum_eP_e^2$.

    **Step 2 · Apply Cauchy–Schwarz** to the vectors $(P_1,\dots,P_E)$ and $(1,\dots,1)$. Since the probabilities sum to 1,

    $$
    1 = \Big(\sum_eP_e\cdot1\Big)^2\le\Big(\sum_eP_e^2\Big)\Big(\sum_e1^2\Big) = E\sum_eP_e^2.
    $$

    **Step 3 · The equality case.** Cauchy–Schwarz is an equality iff the two vectors are parallel, i.e. all $P_e$ are equal, i.e. $P_e = 1/E$. $\blacksquare$

    The fractions $f_e$ come from a discrete top-k and aren't differentiable, so the gradient flows through $P_e$: experts that receive many tokens get their probability pushed down.

Other balancing tools:

- a **capacity factor**: each expert processes at most $c\cdot\frac{kN}{E}$ tokens per batch of $N$ tokens; overflow tokens skip the layer through the residual connection;
- the **router z-loss**, which keeps router logits small (ST-MoE, [Zoph et al., 2022](https://arxiv.org/abs/2202.08906)).

### Modern MoE design

- **Fine-grained experts** ([DeepSeekMoE, Dai et al., 2024](https://arxiv.org/abs/2401.06066)): many small experts (e.g. 256) with more active per token (e.g. 8), instead of a few large ones. There are far more combinations of experts, which allows more specialization.
- **Shared experts**: one or more experts that *every* token uses, which handle common knowledge so the routed experts can specialize.
- **Auxiliary-loss-free balancing** (DeepSeek-V3): add a per-expert bias $b_e$ to the routing scores *only for choosing* the top-k (not for the mixing weights), and after each step nudge $b_e$ down for overloaded experts and up for underloaded ones. This balances the load without a loss term that conflicts with the language-modeling objective. Tick "Balance the load" in the figure to see it.

| Model | Total params | Active params | Experts (routed, active) |
|---|---|---|---|
| Mixtral 8×7B | 46.7B | 12.9B | 8, top-2 |
| DeepSeek-V3 / R1 | 671B | 37B | 256 + 1 shared, top-8 |
| Qwen3-235B-A22B | 235B | 22B | 128, top-8 |
| gpt-oss-120b | 117B | 5.1B | 128, top-4 |

MoE trade-offs:

- **Gains:** much better quality per training FLOP and per inference FLOP.
- **Costs:** **memory** must hold all experts; serving needs expert parallelism and all-to-all communication; small-batch decoding reads many different experts' weights.

Most frontier models are believed to be MoE models; the open ones listed above certainly are.

!!! key "Key idea"
    MoE buys knowledge with memory instead of compute: total parameters grow with the number of experts, while the work per token grows only with $k$.

!!! question "Check yourself"
    1. Mixtral 8×7B has 46.7B parameters, not $8\times7 = 56$B, and runs like a 12.9B model. Why both?
    2. With $E = 8$ and all tokens split evenly between just two experts ($P = f = (0.5, 0.5, 0, \dots, 0)$), what is $\mathcal{L}_\text{aux}$?
    3. Why does DeepSeek-V3 use its balancing bias only to *choose* experts, not to weight their outputs?

    ??? success "Answers"
        1. Only the FFNs are replicated 8 times; attention, norms and embeddings are shared, so the total is less than 56B. Each token runs 2 of the 8 FFNs plus the shared parts, about 12.9B parameters.
        2. $8\times(0.25+0.25) = 4$, four times the balanced minimum.
        3. So that balancing changes *which* experts run but not *how* the model combines them. The function the model computes, and the language-modeling gradient, are left untouched.

## 20.3 Multi-head latent attention (MLA)

**GQA shrinks the KV cache by sharing heads. MLA shrinks it by compressing.**

!!! recall "Refresher: the size of the KV cache"
    During generation, each layer keeps the key and value of every past token (§19.2). Per token and per layer that is $2\times H_{kv}\times d_h$ numbers: keys and values ($2$), for each KV head ($H_{kv}$), each $d_h$ wide. Multiply by the number of layers, the context length and the bytes per number.

Here are the options for one model's shapes, DeepSeek-V3's (61 layers, 128 heads with $d_h = 128$):

| Variant | What each token caches, per layer | Values per token per layer |
|---|---|---|
| MHA (multi-head) | keys and values for all 128 heads | $2\cdot128\cdot128 = 32{,}768$ |
| GQA-8 (grouped-query) | keys and values for 8 shared groups | $2\cdot8\cdot128 = 2{,}048$ |
| MQA (multi-query) | one key and one value shared by all heads | $2\cdot128 = 256$ |
| **MLA** (latent) | one compressed latent (512) + one shared RoPE key (64) | $512+64 = 576$ |

<div class="fig" data-fig="c20-kv-bytes"></div>

DeepSeek-V2's **MLA** ([DeepSeek-AI, 2024](https://arxiv.org/abs/2405.04434)) compresses instead of sharing. For each token, compute a small latent vector

$$
\mathbf{c}^{KV}_t = \mathbf{W}^{DKV}\mathbf{h}_t\in\R^{d_c},\qquad \mathbf{k}_t^{(h)} = \mathbf{W}^{UK}_h\mathbf{c}^{KV}_t,\qquad \mathbf{v}_t^{(h)} = \mathbf{W}^{UV}_h\mathbf{c}^{KV}_t,
$$

and **cache only $\mathbf{c}^{KV}_t$**.

- $\mathbf{h}_t\in\R^d$ is token $t$'s hidden vector.
- $\mathbf{W}^{DKV}$ is a **down**-projection to a small latent of size $d_c$ (512 in DeepSeek-V3).
- $\mathbf{W}^{UK}_h$ and $\mathbf{W}^{UV}_h$ are per-head **up**-projections that rebuild head $h$'s key and value from the shared latent.

So every head still gets its own key and value (unlike MQA), but they are all decoded from one 512-number summary. In the language of [M3 §M3.7](../essentials/matrices.md#m37-rank-and-low-rank-matrices), the map from $\mathbf{h}_t$ to all the keys is a low-rank matrix (rank $\le d_c$).

**KV cache arithmetic** for DeepSeek-V3 (128 heads, $d_h = 128$, $d_c = 512$, RoPE part 64): MLA caches $512+64 = 576$ values per token per layer. Full MHA would cache $2\times128\times128 = 32{,}768$, which is **57× more**. GQA with 8 groups would cache $2\times8\times128 = 2{,}048$. DeepSeek reports MLA matching or beating MHA quality.

### Absorbing the up-projections { .optional }

Rebuilding every key from its latent at every step would cost compute. MLA avoids it with a little algebra.

1. **The score needs only a dot product.** For one head, $\mathbf{q}^\top\mathbf{k} = \mathbf{q}^\top\mathbf{W}^{UK}_h\mathbf{c} = (\mathbf{W}^{UK\top}_h\mathbf{q})^\top\mathbf{c}$.
2. **So move the matrix to the query side.** At inference, the up-projection for keys can be **absorbed** into the query projection: compute $\mathbf{W}^{UK\top}_h\mathbf{q}$ once per query, and attention runs directly against the cached latents.
3. **The same trick works for values.** $\mathbf{W}^{UV}_h$ can be absorbed into the output projection $\mathbf{W}_O$.

RoPE complicates this, because a position-dependent rotation between $\mathbf{W}^{UK}$ and $\mathbf{q}$ blocks the absorption. MLA therefore uses a **decoupled RoPE key**: a small extra key component (64 dimensions) that carries the rotation and is cached separately, shared across heads.

## 20.4 Attention patterns for long context

**Most layers don't need to see the whole context.** A layer that looks only at the last $w$ tokens has a KV cache of $w$ tokens, whatever the context length.

<div class="fig" data-fig="c20-attention-masks"></div>

- **Interleaved local and global layers**: most layers use sliding-window attention over the last $w$ tokens (cheap, small cache), and every few layers one uses full attention. Gemma 3 uses 5 local layers (window 1,024) per global layer. gpt-oss alternates dense and banded-window layers.
- **Chunked attention and NoPE layers**: Llama 4 combines chunked local attention with RoPE in most layers and full attention without positional encoding in some layers ("iRoPE"), aiming at very long contexts.
- **Attention sinks as parameters**: gpt-oss adds a learned per-head "sink" logit to the softmax, formalizing the no-op behavior of §12.7.

!!! example "Worked example: Gemma 3's cache at 128K tokens"
    At a context of 131,072 tokens, a local layer (window 1,024) keeps 1,024 tokens: 128× less than a global layer. With 5 local layers per global one, the average layer keeps

    $$
    \frac{5\times1{,}024 + 1\times131{,}072}{6} \approx 22{,}700 \text{ tokens},
    $$

    about 17% of full attention in every layer, a 5.8× smaller cache. The global layers keep long-range recall possible.

!!! question "Check yourself"
    1. How can MLA's cache be smaller than GQA-8's and still give each of the 128 heads its own key?
    2. Why does a sliding-window layer's KV cache stop growing once the context passes $w$ tokens?
    3. A model uses only sliding-window layers ($w = 4{,}096$, 32 layers). Can token 100,000 be influenced by token 1?

    ??? success "Answers"
        1. The cache holds one shared 576-number latent per token; each head's key is rebuilt from it by that head's own up-projection $\mathbf{W}^{UK}_h$.
        2. No query will ever look further back than $w$ tokens, so older keys and values can be dropped.
        3. Only indirectly: each layer moves information at most $w-1$ positions, so 32 layers reach about $32\times4{,}095\approx131{,}000$ positions back. In practice such multi-hop paths are weak, which is why models keep some global layers for exact long-range recall.

## 20.5 Beyond attention: state-space and hybrid models { .optional }

**Recurrent architectures keep a fixed-size state instead of a growing cache.** Attention's KV cache grows with context, and its prefill cost grows as $T^2$.

- **Linear attention** (§12.8): $\mathbf{S}_t = \mathbf{S}_{t-1}+\phi(\mathbf{k}_t)\mathbf{v}_t^\top$, $\mathbf{y}_t = \mathbf{S}_t^\top\phi(\mathbf{q}_t)$. The state $\mathbf{S}_t$ is a fixed-size matrix; $\phi$ is a feature map applied to queries and keys.
- **State-space models (SSMs)**: from control theory, $\mathbf{h}_t = \bar{\mathbf{A}}\mathbf{h}_{t-1}+\bar{\mathbf{B}}x_t$, $y_t = \mathbf{C}\mathbf{h}_t$. Here $\mathbf{h}_t$ is the hidden state, $x_t$ the input and $y_t$ the output at step $t$. With fixed matrices this is a linear time-invariant system that can be computed as a long convolution during training (S4, [Gu et al., 2022](https://arxiv.org/abs/2111.00396)).
- **Mamba** ([Gu & Dao, 2023](https://arxiv.org/abs/2312.00752)) makes the SSM **selective**: $\bar{\mathbf{B}}_t$, $\mathbf{C}_t$ and the step size $\Delta_t$ depend on the current input, so the model can choose what to remember and what to forget, like an LSTM's gates. Training uses a parallel scan; inference is a constant-cost recurrence. Mamba-2 ([Dao & Gu, 2024](https://arxiv.org/abs/2405.21060)) shows that selective SSMs and linear attention are two views of the same structured matrix family.
- **Gated delta rules** (DeltaNet, [Yang et al., 2024](https://arxiv.org/abs/2406.06484)): update the linear-attention state with an error-correcting rule $\mathbf{S}_t = \mathbf{S}_{t-1}(\mathbf{I}-\beta_t\mathbf{k}_t\mathbf{k}_t^\top)+\beta_t\mathbf{k}_t\mathbf{v}_t^\top$ (plus a forget gate), which overwrites old associations instead of only adding. $\beta_t\in[0,1]$ is a learned, input-dependent write strength.

Pure recurrent models struggle with exact recall from long contexts (copying, retrieving a fact from 50K tokens back), because a fixed-size state must compress everything.

**Hybrids** keep a few full-attention layers among many recurrent ones and get most of both: Jamba (Mamba + attention + MoE), and Qwen3-Next and other 2025 models (gated DeltaNet + attention, roughly 3:1).

## 20.6 Multi-token prediction { .optional }

**Train the model to look two tokens ahead, not one.**

DeepSeek-V3 trains with an extra **multi-token prediction (MTP)** module ([Gloeckle et al., 2024](https://arxiv.org/abs/2404.19737) proposed the idea): besides predicting $x_{t+1}$, a small additional block predicts $x_{t+2}$ from the main model's hidden state and the embedding of $x_{t+1}$.

- **In training**, the extra loss densifies the training signal and encourages representations that plan ahead.
- **At inference** the MTP module can be dropped, or used as the draft model for speculative decoding (§19.6), with reported acceptance rates of 85–90% for the second token.

## 20.7 Multimodal models

**Other inputs become sequences of vectors in the same residual stream as text.**

- **Images**: a vision encoder (a Vision Transformer, ViT, [Dosovitskiy et al., 2021](https://arxiv.org/abs/2010.11929)) splits the image into patches (e.g. 14×14 pixels), embeds each patch as a vector, and runs Transformer layers over them. A small **projector** maps these patch vectors into the LLM's embedding space, and they're inserted into the token sequence like word embeddings (LLaVA, [Liu et al., 2023](https://arxiv.org/abs/2304.08485)). Training starts by aligning the projector, then fine-tunes on image-text instruction data.
- **Early fusion**: images are tokenized into discrete codes from the start and the model is trained on interleaved text and image tokens (Chameleon; Llama 4 uses early fusion).
- **Audio**: speech encoders (e.g. Whisper's) produce frame embeddings; audio tokenizers (neural codecs) allow speech *output*.

!!! example "Worked example: what an image costs"
    A 336 × 336-pixel image cut into 14 × 14 patches gives $24\times24 = 576$ patch vectors, which is exactly how many "image tokens" LLaVA-1.5 feeds its LLM ([Liu et al., 2023b](https://arxiv.org/abs/2310.03744)).

An image typically costs hundreds to thousands of tokens, which is why image inputs are billed as tokens and count against the context window.

!!! llm "What about Claude, GPT and Gemini?"
    Frontier labs don't publish architectures. Public information is limited to what model cards and documentation state: context window sizes, modalities, and capabilities such as tool use and extended thinking. It's widely believed that frontier models use MoE and the techniques in this chapter, but specific claims about any closed model's internals are speculation. What you *can* rely on is that everything they do is built from the components of Parts III–VI, trained with the methods of Ch. 15–17 and 21–22.

## Key takeaways

- Llama recipe = GPT-2 + RMSNorm + RoPE + SwiGLU + GQA − biases, with a bigger vocabulary and far more data.
- MoE decouples total parameters from active parameters. Top-k routing, load balancing ($E\sum f_eP_e\ge1$, equality at uniform), fine-grained and shared experts, auxiliary-loss-free bias balancing.
- MLA caches a compressed latent (576 values/token/layer in DeepSeek-V3, 57× less than MHA) and absorbs the up-projections into the query and output projections.
- Local/global interleaving and sliding windows cut long-context cost. SSMs (Mamba) and gated linear attention give constant-size state; hybrids keep a few attention layers for exact recall.
- MTP adds a lookahead training signal and a built-in speculative drafter. Multimodal models project patches or audio frames into the token stream.

## Exercises

1. Count the parameters of Mistral 7B from the configuration table (no biases, untied embeddings, RMSNorm).
2. For Mixtral 8×7B ($L = 32$, $d = 4096$, expert FFN hidden 14,336, 8 experts, top-2, GQA 32/8, $V = 32{,}000$), verify the total (46.7B) and active (12.9B) parameter counts.
3. Prove that with top-$k$ routing and renormalized weights, the MoE output is a convex combination of the chosen experts' outputs.
4. Compute the KV cache per token (all layers) for DeepSeek-V3 with MLA ($L = 61$, 576 values per layer, bf16), and compare it with Llama 3 405B with GQA.
5. Show that absorbing $\mathbf{W}^{UK}_h$ into the query makes the score computation cost $O(d_c)$ per (query, key) pair instead of $O(d_h)$ after reconstructing keys. When is that a win?
6. Why do pure SSMs struggle with tasks like "repeat the 3rd sentence of this 20-page document", and why does adding even a few attention layers fix it?

??? success "Solutions"
    1. Per layer: attention $2\cdot4096^2+2\cdot4096\cdot1024 = 41.9$M; FFN $3\cdot4096\cdot14336 = 176.2$M; norms 8K. ×32 = 6.98B. Embeddings + output: $2\cdot32000\cdot4096 = 262$M. Total ≈ 7.24B.
    2. Experts per layer: $8\cdot176.2$M $= 1.41$B; ×32 = 45.1B. Attention ×32 = 1.34B. Embeddings 0.26B. Total ≈ 46.7B. Active: $2\cdot176.2$M$\cdot32 = 11.3$B + 1.34B + 0.26B ≈ 12.9B.
    3. The weights $p_e/\sum_{e'\in\mathcal{T}}p_{e'}$ are positive and sum to 1 over $\mathcal{T}$.
    4. MLA: $61\cdot576\cdot2 = 70{,}272$ bytes ≈ 69 KB per token. Llama 3 405B: $2\cdot126\cdot8\cdot128\cdot2 = 516{,}096$ bytes ≈ 504 KB per token, over 7× more, for a model with fewer total parameters.
    5. Reconstructing all keys costs $O(d_cd_h)$ per cached token per head; absorption replaces it with a one-off $O(d_cd_h)$ per query and $O(d_c)$ per pair. It wins at long contexts where cached tokens far outnumber queries, i.e. decoding.
    6. A fixed-size state must compress 20 pages into a few MB of numbers, and exact text can't survive arbitrary compression. An attention layer can look up any cached position exactly, so a few such layers provide exact retrieval while the recurrent layers do cheap local processing.

## Go deeper

!!! deeper "Optional: for the curious"
    - The linear algebra behind MLA: rank and low-rank factorization in [Ch. 1 §1.5](../math/linear-algebra.md#15-span-independence-basis-rank) and the best low-rank approximation in [§1.9](../math/linear-algebra.md#19-the-singular-value-decomposition-svd) (Math Reference); the full course lesson is [Math in Depth: the SVD](../math-in-depth/linear-algebra/svd.md).
    - Hugging Face, [Mixture of Experts Explained](https://huggingface.co/blog/moe): the history of MoE, from 1991 to Mixtral, with training and serving details.
    - M. Grootendorst, [A Visual Guide to Mixture of Experts](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts) and [A Visual Guide to Mamba and State Space Models](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mamba-and-state): dozens of diagrams for §20.2 and §20.5.
    - DeepSeek-AI, [DeepSeek-V2](https://arxiv.org/abs/2405.04434), §2.1: the original MLA derivation, with the cache comparison table that the figure in §20.3 follows.
    - How experts are spread across GPUs: [§16.10](../scale/distributed.md#1610-expert-parallelism).

## References

- H. Touvron et al., [LLaMA](https://arxiv.org/abs/2302.13971) (2023) and [Llama 2](https://arxiv.org/abs/2307.09288) (2023); Llama Team, [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (2024).
- A. Jiang et al., [Mistral 7B](https://arxiv.org/abs/2310.06825) (2023) and [Mixtral of Experts](https://arxiv.org/abs/2401.04088) (2024).
- W. Fedus, B. Zoph, N. Shazeer, [Switch Transformers](https://arxiv.org/abs/2101.03961) (JMLR 2022).
- DeepSeek-AI, [DeepSeek-V2](https://arxiv.org/abs/2405.04434) (2024) and [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) (2024).
- A. Gu & T. Dao, [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) (2023).
- Gemma Team, [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786) (2025).
- OpenAI, [gpt-oss-120b & gpt-oss-20b Model Card](https://arxiv.org/abs/2508.10925) (2025).
- Qwen Team, [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) (2025).
- H. Liu et al., [Improved Baselines with Visual Instruction Tuning](https://arxiv.org/abs/2310.03744) (LLaVA-1.5, CVPR 2024).
