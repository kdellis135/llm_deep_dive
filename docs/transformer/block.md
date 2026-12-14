---
seo_title: "The Transformer Block: SwiGLU, Norms & Parameter Count"
description: "Anatomy of a pre-norm decoder block, the feed-forward network and SwiGLU, an exact GPT-2 parameter count, block FLOPs and memory, the residual stream and the logit lens."
level: core
time: "60 min"
---

# 13. The Transformer Block

!!! abstract "In this chapter"
    **You'll learn**

    - the anatomy of a pre-norm decoder block, "communicate, then compute", with the shape of every tensor
    - the feed-forward network (FFN) and its gated **SwiGLU** variant
    - an exact parameter count of GPT-2 small, down to the last parameter, and the rule $N\approx12Ld^2$
    - the FLOPs and activation memory of a block
    - the **residual stream** as a shared bus, and the **logit lens** that reads it (on real GPT-2)
    - the encoder/decoder family tree, and why decoder-only won

    **Why it matters:** an LLM is this block repeated $L$ times between an embedding and an output head. Once you understand one block, you understand the whole network's structure; everything else is width, depth and data.

!!! prereq "Before you start"
    - [M3. Matrices](../essentials/matrices.md): a layer $\mathbf{y} = \mathbf{W}\mathbf{x}+\mathbf{b}$, its parameter count, and `(B, T, C)` tensors.
    - [M7.4 Standardization](../essentials/statistics.md#m74-standardization-z-scores-and-layernorm): subtract the mean, divide by the standard deviation. LayerNorm does exactly this per token.
    - [Ch. 6 §6.4](../nn/mlp.md#64-the-multilayer-perceptron): a multilayer perceptron and its activation functions.
    - [Ch. 8 §8.3–8.4](../nn/training.md#83-normalization-layers): normalization layers and residual connections, and why they make deep networks trainable.
    - [Ch. 12](attention.md): multi-head attention.

!!! watch "Watch"
    Andrej Karpathy, *Let's build GPT: from scratch, in code, spelled out* (1 h 56 min). From "multi-headed self-attention" onward, he assembles exactly this block.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/kCc8FmEb1nY" allowfullscreen loading="lazy"></iframe></div>

    More:

    - 3Blue1Brown, [How might LLMs store facts](https://www.youtube.com/watch?v=9-Jl0dxWQs8) (Deep Learning Ch. 7): the MLP half of the block.
    - StatQuest, [Decoder-Only Transformers, ChatGPT's specific Transformer, Clearly Explained](https://www.youtube.com/watch?v=bQ5BoolX9Ag): the whole decoder, slowly, with pictures.
    - J. Alammar, [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/), and B. Bycroft's [LLM Visualization](https://bbycroft.net/llm), which shows every tensor of a GPT block in 3-D.

    **MIT lectures:** 15.773 [Transformers II](https://www.youtube.com/watch?v=v-lHsawHyaI) · 6.7960 [L08 Transformers](https://www.youtube.com/watch?v=Q1HOKrNeh2M).

---

## 13.1 Anatomy of a block

**A block does two things in turn: attention lets the tokens exchange information ("communicate"), then an MLP processes each token on its own ("compute"). Both *add* their result to a running vector, the residual stream.**

Click any box to see what it does and its parameter count:

<div class="fig" data-fig="c13-block"></div>

A GPT-style (pre-norm, decoder-only) block maps the residual stream $\mathbf{X}\in\R^{T\times d}$ to a new one of the same shape:

$$
\begin{aligned}
\mathbf{X}' &= \mathbf{X} + \operatorname{MHA}\big(\operatorname{LN}_1(\mathbf{X})\big) &&\text{communicate: tokens exchange information}\\
\mathbf{X}'' &= \mathbf{X}' + \operatorname{FFN}\big(\operatorname{LN}_2(\mathbf{X}')\big) &&\text{compute: each token processes what it gathered}
\end{aligned}
$$

- $\operatorname{LN}$ is LayerNorm (box below), $\operatorname{MHA}$ is multi-head attention (§12.6), $\operatorname{FFN}$ the feed-forward network (§13.2).
- "Pre-norm" means the normalization sits *inside* each branch, before the sub-layer, so the stream itself is never normalized.

!!! recall "Refresher: LayerNorm is standardization, per token"
    For one token's vector $\mathbf{x}\in\R^d$: subtract its mean, divide by its standard deviation, then apply a learned scale $\boldsymbol{\gamma}$ and shift $\boldsymbol{\beta}$ (each $\in\R^d$):

    $$
    \operatorname{LN}(\mathbf{x}) = \boldsymbol{\gamma}\odot\frac{\mathbf{x}-\mu}{\sqrt{\sigma^2+\epsilon}}+\boldsymbol{\beta}.
    $$

    Example: $\mathbf{x} = (2, 4, 6, 8)$ has $\mu = 5$, $\sigma^2 = 5$, so the normalized vector is $(-1.342, -0.447, 0.447, 1.342)$ before $\boldsymbol{\gamma},\boldsymbol{\beta}$. ($\epsilon = 10^{-5}$ only guards against dividing by zero.) See [M7.4](../essentials/statistics.md#m74-standardization-z-scores-and-layernorm) and [§8.3](../nn/training.md#83-normalization-layers).

The code is as short as the equations:

```python
--8<-- "code/gpt.py:block"
```

**Why this shape trains well.** Each of the two sub-layers *reads* a normalized copy of the stream and *adds* its result back. Neither overwrites the stream. That gives the identity gradient path of Proposition 8.4 through all $2L$ sub-layers, and it's why pre-norm Transformers train stably at depth (§8.4).

The full model is: embeddings → $L$ blocks → final LayerNorm → output projection to $V$ logits.

$$
\mathbf{H}^{(0)} = \mathbf{E}[\mathbf{x}]+\mathbf{P}_{1:T},\qquad \mathbf{H}^{(\ell)} = \operatorname{Block}_\ell(\mathbf{H}^{(\ell-1)}),\qquad \mathbf{Z} = \operatorname{LN}_f(\mathbf{H}^{(L)})\,\mathbf{E}^\top\in\R^{T\times V}.
$$

Here $\mathbf{E}[\mathbf{x}]$ are the token embeddings, $\mathbf{P}_{1:T}$ the position embeddings (Ch. 11), and $\mathbf{Z}$ the logits: one score per vocabulary token at every position, using the tied embedding $\mathbf{E}^\top$ as the output layer.

## 13.2 The feed-forward network

**The FFN is a small 2-layer MLP applied to every position separately: widen to $4d$, apply GELU, project back to $d$.**

$$
\operatorname{FFN}(\mathbf{x}) = \mathbf{W}_2\,\operatorname{GELU}(\mathbf{W}_1\mathbf{x}+\mathbf{b}_1)+\mathbf{b}_2,\qquad\mathbf{W}_1\in\R^{4d\times d},\ \mathbf{W}_2\in\R^{d\times4d}.
$$

- $\mathbf{x}\in\R^d$ is one token's normalized vector; the same weights are used at every position.
- GELU is a smooth ReLU ([§6.3](../nn/mlp.md#63-activation-functions)). For GPT-2 small: $768\to3072\to768$.

```python
--8<-- "code/gpt.py:mlp"
```

Attention moves information between positions. The FFN transforms it:

- rows of $\mathbf{W}_1$ act as "keys" that detect features in the gathered information;
- columns of $\mathbf{W}_2$ act as "values" that write associated outputs back.

This is the key-value memory view (Geva et al., §6.7), and the reason the 3Blue1Brown video above calls the MLPs the place where facts are stored.

### Gated FFNs: SwiGLU

**Modern LLMs replace the FFN by a gated version: two parallel up-projections, one of which decides how much of the other gets through.**

[Shazeer, GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) (2020) introduced the **gated linear unit** form used today:

$$
\operatorname{SwiGLU}(\mathbf{x}) = \mathbf{W}_2\big(\operatorname{SiLU}(\mathbf{W}_1\mathbf{x})\odot\mathbf{W}_3\mathbf{x}\big),\qquad \mathbf{W}_1,\mathbf{W}_3\in\R^{d_\text{ff}\times d},\ \mathbf{W}_2\in\R^{d\times d_\text{ff}}.
$$

- $\operatorname{SiLU}(z) = z\,\sigma(z)$, a smooth ReLU-like curve; $\odot$ is elementwise multiplication.
- $d_\text{ff}$ is the hidden width.

```python
--8<-- "code/llama.py:swiglu"
```

!!! theorem "Proposition 13.1 (The $\frac83d$ hidden size)"
    A SwiGLU FFN with hidden size $d_\text{ff} = \frac83d$ has the same number of parameters as a standard FFN with hidden size $4d$.

??? proof "Why this is true (optional)"
    **Step 1 · Standard FFN.** Two matrices of size $4d\times d$: $8d^2$ parameters.

    **Step 2 · SwiGLU.** Three matrices of size $d_\text{ff}\times d$: $3d\,d_\text{ff}$.

    **Step 3 · Equate.** $3d\,d_\text{ff} = 8d^2$ gives $d_\text{ff} = \frac83d$. $\blacksquare$

    In practice the size is rounded up to a multiple of 256 or so for hardware efficiency, and often enlarged. Llama 2 7B: $d = 4096$, $\frac83d\approx10{,}923\to11{,}008$. Llama 3 8B uses $14{,}336 = 3.5d$.

**Why gating helps.**

- The product $\operatorname{SiLU}(\mathbf{w}_1^\top\mathbf{x})\cdot(\mathbf{w}_3^\top\mathbf{x})$ is a *multiplicative* interaction between two learned features of the input: one decides *whether* to pass a signal, the other *what* signal.
- That's more expressive per parameter than a single activation, and SwiGLU consistently gives lower loss at equal compute. Nearly every modern LLM uses SwiGLU or GeGLU.
- Shazeer's paper ends with the much-quoted line: "We offer no explanation as to why these architectures seem to work; we attribute their success, as all else, to divine benevolence."

## 13.3 Counting every parameter of GPT-2 small

**Two-thirds of every block is the FFN, and in a small model the embedding is a third of everything.**

Configuration: $V = 50{,}257$, $T_\max = 1024$, $L = 12$, $d = 768$, $H = 12$, biases on, embeddings tied. Switch to the bigger GPT-2 sizes and watch the embedding's share shrink:

<div class="fig" data-fig="c13-params"></div>

| Component | Shape | Parameters |
|---|---|---|
| token embedding `wte` (tied with output) | $50257\times768$ | 38,597,376 |
| position embedding `wpe` | $1024\times768$ | 786,432 |
| **per block:** `ln_1` (γ, β) | $2\times768$ | 1,536 |
| `attn.c_attn` ($\mathbf{W}_{QKV}$ + bias) | $768\times2304+2304$ | 1,771,776 |
| `attn.c_proj` ($\mathbf{W}_O$ + bias) | $768\times768+768$ | 590,592 |
| `ln_2` | $2\times768$ | 1,536 |
| `mlp.c_fc` | $768\times3072+3072$ | 2,362,368 |
| `mlp.c_proj` | $3072\times768+768$ | 2,360,064 |
| **block total** | $12d^2+13d$ | 7,087,872 |
| 12 blocks | | 85,054,464 |
| final `ln_f` | $2\times768$ | 1,536 |
| **total** | | **124,439,808** |

!!! theorem "Proposition 13.2 (Parameters per block)"
    A GPT-2 block has $12d^2+13d$ parameters: $4d^2+4d$ for attention, $8d^2+5d$ for the FFN, and $4d$ for the two LayerNorms. For large $d$ this is $\approx12d^2$, and a model with $L$ layers has $N\approx12Ld^2$ non-embedding parameters.

??? proof "Why this is true (optional)"
    **Step 1 · Attention.** $\mathbf{W}_{QKV}$ is $3d^2+3d$ (weights + biases) and $\mathbf{W}_O$ is $d^2+d$: $4d^2+4d$.

    **Step 2 · FFN.** $\mathbf{W}_1$: $4d^2+4d$. $\mathbf{W}_2$: $4d^2+d$. Together $8d^2+5d$.

    **Step 3 · Norms.** Two LayerNorms with $\boldsymbol{\gamma},\boldsymbol{\beta}$ each: $2\times2d = 4d$.

    **Step 4 · Add.** $12d^2+(3+1+4+1+4)d = 12d^2+13d$. $\blacksquare$

The test suite instantiates `GPT(GPTConfig())` and checks the count.

!!! example "Worked example: does $N\approx12Ld^2$ really work?"
    - GPT-2 small: $12\cdot12\cdot768^2 = 84.9$M, vs the exact 85.05M in blocks. ✓
    - GPT-3 175B: $L = 96$, $d = 12{,}288$, so $12\cdot96\cdot12288^2\approx1.74\times10^{11}$. ✓

    This is the formula used in scaling-law calculations (Ch. 17).

!!! question "Check yourself"
    1. What fraction of a GPT-2 block's parameters is in the FFN, roughly?
    2. Doubling $d$ (same $L$) multiplies the non-embedding parameter count by how much?

    ??? success "Answers"
        1. $8d^2/12d^2 = 2/3$.
        2. By 4, since $N\approx12Ld^2$ is quadratic in $d$.

## 13.4 Compute and memory of a block

**Forward FLOPs per token are about twice the parameter count, plus an attention term that grows with the context length.**

**FLOPs per token, forward** (using $2$ FLOPs per multiply-add, Fact 1.6):

- the weight matmuls cost $2\times12d^2 = 24d^2$ per block;
- attention scores and the weighted sum cost $4Td$ per block ($T$ = context length; halved on average with a causal mask).

Across $L$ layers, the forward pass costs $\approx2N + 4LTd$ FLOPs per token, and training is 3× that (§7.6). Kaplan et al. ([2020](https://arxiv.org/abs/2001.08361), Table 1) use exactly this accounting.

!!! example "Worked example: GPT-2 small at $T = 1024$"
    $2N = 2\cdot84.9\text{M} = 170$M, and $4LTd = 4\cdot12\cdot1024\cdot768 = 37.7$M. So about **208M FLOPs per token** forward, and about 623M per token for training.

**Activation memory per block** for training (what must be kept for the backward pass), from [Korthikanti et al., 2022](https://arxiv.org/abs/2205.05198), in 16-bit precision without recomputation, with batch size $B$:

$$
\text{bytes per block}\approx T\,B\,d\,\Big(34 + 5\frac{HT}{d}\Big).
$$

- The $34$ covers the $O(Td)$ activations (inputs to each matmul, norms, GELU).
- The $5HT/d$ term is the $T\times T$ attention scores, softmax output and dropout mask. It's **quadratic in $T$**, and FlashAttention removes it (Ch. 19).
- For $d = 4096$, $H = 32$, $B = 1$: about 0.96 GB per block at $T = 2048$, but 176 GB at $T = 32{,}768$. That's why fused attention and selective recomputation are standard.

## 13.5 The residual stream view

**Think of the residual stream as a shared bus: every block reads from it and adds its own contribution to it. Nothing is ever erased.**

Because blocks only add to the stream, the final hidden state is a **sum** of contributions:

$$
\mathbf{h}^{(L)}_t = \mathbf{h}^{(0)}_t + \sum_{\ell=1}^L\Big(\operatorname{attn}_\ell(\cdot)_t+\operatorname{ffn}_\ell(\cdot)_t\Big),
$$

where $\mathbf{h}^{(\ell)}_t$ is the stream at position $t$ after block $\ell$. The logits are (nearly) linear in this sum: $\mathbf{z}_t = \mathbf{E}\,\operatorname{LN}_f(\mathbf{h}^{(L)}_t)$. You can therefore ask what each component *contributes* to the final prediction, or decode the stream halfway through. Here is that for the real GPT-2 small:

<div class="fig" data-fig="c13-lens"></div>

- The **logit lens** ([nostalgebraist, 2020](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)): apply the final LayerNorm and unembedding to an *intermediate* stream $\mathbf{h}^{(\ell)}_t$. In the figure, " Thursday" appears only after block 10 (probability 0.98); before that the model's best guess is a generic " etc". The model refines its guess layer by layer.
- The **tuned lens** ([Belrose et al., 2023](https://arxiv.org/abs/2303.08112)) learns a small correction per layer for a more faithful reading.
- **Direct logit attribution**: project each head's or MLP's output onto the unembedding direction of a token to see how much it pushed that token up or down.

These tools are the starting point of mechanistic interpretability (Ch. 24).

!!! question "Check yourself"
    1. Block 7 adds a vector to the stream. Can block 3 read it?
    2. Why can you decode the stream after block 6 with the *final* LayerNorm and unembedding at all?

    ??? success "Answers"
        1. No: block 3 runs earlier. Information only flows upward through the layers (and, through attention, from earlier to later positions).
        2. Because every block writes into the same $d$-dimensional space by addition, intermediate streams live in the same space as the final one. The reading is approximate (that's what the tuned lens corrects), but it works surprisingly often.

## 13.6 Variations on the block { .optional }

| Variation | Formula / change | Who uses it |
|---|---|---|
| Post-norm | $\operatorname{LN}(\mathbf{x}+\operatorname{sublayer}(\mathbf{x}))$ | original Transformer, BERT |
| Parallel block | $\mathbf{x}+\operatorname{MHA}(\operatorname{LN}(\mathbf{x}))+\operatorname{FFN}(\operatorname{LN}(\mathbf{x}))$ | GPT-J, PaLM |
| Llama-style | RMSNorm, no biases, RoPE, SwiGLU, GQA | Llama, Mistral, Qwen (Ch. 20) |
| Extra norms | QK-norm, "sandwich" norms | Gemma 2/3, OLMo 2 |
| Mixture of experts | many FFN "experts", a router picks a few per token | Mixtral, DeepSeek-V3 (Ch. 20) |

- **Post-norm** (original Transformer, BERT): harder to train deep (§8.4).
- **Parallel block** (GPT-J, PaLM): attention and FFN read the same normalized input, so their input matmuls can be fused. About 15% faster training at large scale with a small quality cost at small scale ([Chowdhery et al., 2022](https://arxiv.org/abs/2204.02311)).
- **Llama-style** (Ch. 20): RMSNorm instead of LayerNorm, no biases, RoPE inside attention, SwiGLU FFN, grouped-query attention.
- **Extra norms**: QK-norm inside attention, and "sandwich" norms after each sub-layer as well as before (Gemma 2/3, OLMo 2), for stability at scale.
- **Mixture of experts** (Ch. 20): the FFN is replaced by many FFN "experts", of which a router selects a few per token.

## 13.7 Encoders, decoders, and why decoder-only won

**The same block, with or without the causal mask, gives three families of models.**

| Family | Attention | Objective | Examples |
|---|---|---|---|
| Encoder-only | bidirectional (no mask) | masked LM: predict ~15% masked tokens | BERT, RoBERTa; embedding models (Ch. 26) |
| Encoder–decoder | bidirectional encoder + causal decoder with cross-attention | span corruption, translation | original Transformer, T5, BART, Whisper |
| **Decoder-only** | causal | next-token prediction | GPT, Llama, Claude, Gemini, DeepSeek, Qwen |

Decoder-only won for general-purpose LLMs because:

1. next-token prediction uses *every* token as a training signal (BERT trains on only the ~15% masked ones);
2. one architecture handles both understanding and generation, with every task framed as text continuation;
3. prompts and responses share one KV cache;
4. it scales predictably.

Encoders remain the standard for embeddings and classification.

## Key takeaways

- Block = `x + attn(LN(x))` then `x + ffn(LN(x))`: communicate across positions, then compute per position, always *adding* to the residual stream.
- FFN: $d\to4d\to d$ with GELU. SwiGLU uses three matrices with $d_\text{ff}\approx\frac83d$ for equal parameters and better loss.
- Parameters per block $\approx12d^2$ (2/3 in the FFN). GPT-2 small has exactly 124,439,808 parameters with tied embeddings.
- Forward FLOPs per token ≈ $2N + 4LTd$. Activation memory has a $T^2$ term that fused attention removes.
- The residual stream is a sum of component outputs. The logit lens reads intermediate predictions.
- Decoder-only with causal attention is the architecture of every frontier LLM.

## Exercises

1. Compute the parameter count of GPT-2 medium ($L = 24$, $d = 1024$) and GPT-2 XL ($L = 48$, $d = 1600$), with $V = 50{,}257$, $T_\max = 1024$, tied embeddings.
2. For Llama 3 8B ($d = 4096$, $L = 32$, $H = 32$, $H_{kv} = 8$, $d_h = 128$, $d_\text{ff} = 14336$, $V = 128{,}256$, untied, no biases, RMSNorm), count parameters per block and in total.
3. Show that with the parallel block, the first matmuls of attention and the FFN can be done as one matmul. What are the shapes?
4. Why does the FFN act on each position independently? What would break if it mixed positions?
5. Using Korthikanti's formula, compare the activation memory per block for $T = 2048$ and $T = 32{,}768$ at $B = 1$, $d = 4096$, $H = 32$.
6. **Code:** implement the logit lens for the trained char-level GPT from Ch. 14: for a fixed prompt, decode the most likely next character from the stream after each block.

??? success "Solutions"
    1. Medium: $24(12\cdot1024^2+13\cdot1024)+50257\cdot1024+1024\cdot1024+2\cdot1024\approx354.8$M (usually quoted as 350M). XL: $48(12\cdot1600^2+13\cdot1600)+50257\cdot1600+1024\cdot1600+3200\approx1.558$B (quoted as 1.5B).
    2. Attention: $\mathbf{W}_Q$ $4096^2$, $\mathbf{W}_K,\mathbf{W}_V$ $4096\times1024$ each, $\mathbf{W}_O$ $4096^2$: $41.9$M. SwiGLU: $3\times4096\times14336 = 176.2$M. Norms $2\times4096$. Per block ≈ 218.1M; ×32 = 6.98B; embeddings + output $2\times128256\times4096 = 1.05$B; total ≈ 8.03B.
    3. Concatenate $[\mathbf{W}_{QKV};\mathbf{W}_1]$ into one $(3d+4d)\times d$ matrix applied to $\operatorname{LN}(\mathbf{x})$, then split the output.
    4. Mixing positions in the FFN would need a causal structure again (to avoid seeing the future) and would duplicate attention's role. Keeping it per position makes it a large, parallel, token-wise computation.
    5. $T = 2048$: $2048\cdot4096\cdot(34+5\cdot32\cdot2048/4096) = 2048\cdot4096\cdot114\approx0.96$ GB. $T = 32768$: $32768\cdot4096\cdot(34+1280)\approx176$ GB. Without fused attention, long context is impossible.
    6. Apply `model.transformer.ln_f` and `model.lm_head` to the hidden state after each block.

## Go deeper

!!! deeper "Optional: for the curious"
    - The math: what a matmul costs ([§1.4](../math/linear-algebra.md#14-matrix-multiplication-is-composition)), and the gradient of LayerNorm ([§7.5](../nn/backprop.md#layernorm-backward)).
    - N. Elhage et al., [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html): the residual stream as a communication channel, made precise.
    - L. Weng, [The Transformer Family, Version 2.0](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/): a catalog of block variants with references.
    - S. Raschka, [Build a Large Language Model (From Scratch)](https://github.com/rasbt/LLMs-from-scratch), Ch. 4: the same GPT block built step by step in a book with notebooks.

## References

- A. Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017).
- A. Radford et al., [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2, 2019).
- N. Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) (2020).
- J. Kaplan et al., [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) (2020), §2.1 (parameter and FLOP accounting).
- V. Korthikanti et al., [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198) (2022).
- N. Elhage et al., [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html) (2021).
- nostalgebraist, [interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens) (2020).
- J. Devlin et al., [BERT](https://arxiv.org/abs/1810.04805) (2019); C. Raffel et al., [T5](https://arxiv.org/abs/1910.10683) (2020).
