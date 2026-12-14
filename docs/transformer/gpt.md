---
seo_title: "Build GPT-2 from Scratch in PyTorch"
description: "A complete ~200-line GPT-2 implementation with the shape of every tensor, initialization, sanity checks, a training loop with AdamW, loading OpenAI's weights, and reproducing GPT-2 124M."
level: core
time: "75 min"
---

# 14. GPT from Scratch

!!! abstract "In this chapter"
    **You'll learn**

    - how every piece built so far fits into one complete, ~200-line GPT-2 implementation
    - the shape of every tensor on the forward pass, from `(B, T)` ids to `(B, T, V)` logits
    - initialization and the five sanity checks that catch most bugs
    - a working training loop with AdamW, clipping and sampling, and what healthy and broken loss curves look like
    - how to load OpenAI's pretrained GPT-2 weights into your own code
    - what it takes to reproduce GPT-2 (124M) on a modern GPU node: gradient accumulation, mixed precision, `torch.compile`, FlashAttention

    **Why it matters:** this is the moment the theory turns into a working language model. Every frontier LLM is a scaled-up, modernized version of this file (Ch. 20 shows exactly which lines change).

!!! prereq "Before you start"
    - [Ch. 9](../nn/language-modeling.md) to [Ch. 13](block.md): tokens, embeddings and positions, attention, and the block. This chapter only assembles them.
    - [M8.3 Cross-entropy](../essentials/information.md#m83-cross-entropy-the-llm-training-loss): the training loss, and why a uniform guess over $V$ tokens costs $\ln V$.
    - [M5.5–M5.6](../essentials/gradients.md#m55-stochastic-gradient-descent-and-mini-batches): mini-batches, momentum and Adam.
    - [Ch. 8 §8.2](../nn/training.md#82-initialization-from-a-variance-argument): why initialization scales matter.
    - Comfort reading PyTorch `nn.Module` code.

!!! watch "Watch (two essential videos)"
    Andrej Karpathy, *Let's reproduce GPT-2 (124M)* (4 h): the same model taken to a real training run with every performance trick. Watch his [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY) (2 h) first if you haven't.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/l8pRSuU81PU" allowfullscreen loading="lazy"></iframe></div>

    More:

    - Code: [nanoGPT](https://github.com/karpathy/nanoGPT), [build-nanogpt](https://github.com/karpathy/build-nanogpt), [llm.c](https://github.com/karpathy/llm.c), [nanochat](https://github.com/karpathy/nanochat). Our [`code/gpt.py`](https://github.com/kdellis135/llm_deep_dive/blob/main/code/gpt.py) follows nanoGPT's structure and naming so you can read both side by side.
    - Umar Jamil, [Coding a Transformer from scratch on PyTorch](https://www.youtube.com/watch?v=ISNdQcPhsts): a slower, line-by-line build, if Karpathy moves too fast.

    **MIT lectures:** 15.773 [LLMs and RAG](https://www.youtube.com/watch?v=KGDe1QvfKJ8) · 6.7960 [L21 Language models](https://www.youtube.com/watch?v=9GWd3SAWLbA).

---

## 14.1 The forward pass, tensor by tensor

**A GPT turns a `(B, T)` grid of token ids into a `(B, T, V)` grid of next-token scores. Every step in between keeps the shape `(B, T, C)`, except inside attention and the MLP.**

Here $B$ is the number of sequences in the batch, $T$ their length, $C = d$ the model width and $V$ the vocabulary size ([M3.6](../essentials/matrices.md#the-b-t-c-convention)). Step through the pass; switch to GPT-2 small to see real sizes and how much memory each tensor takes:

<div class="fig" data-fig="c14-forward"></div>

For GPT-2 small ($V = 50257$, $d = C = 768$, $L = 12$, $H = 12$, $d_h = 64$):

| Step | Operation | Output shape |
|---|---|---|
| 1 | token ids `idx` | `(B, T)` integers |
| 2 | token embedding `wte(idx)` | `(B, T, 768)` |
| 3 | + position embedding `wpe(arange(T))` (broadcast over B) | `(B, T, 768)` |
| 4 | **block ×12**: `x = x + attn(ln_1(x))` | `(B, T, 768)` |
| 4a | inside attn: `c_attn(x)` then split | 3 × `(B, T, 768)` |
| 4b | reshape to heads | `(B, 12, T, 64)` each |
| 4c | scores $\mathbf{Q}\mathbf{K}^\top/8$ + mask, softmax | `(B, 12, T, T)` |
| 4d | weights @ $\mathbf{V}$, merge heads, `c_proj` | `(B, T, 768)` |
| 4e | `x = x + mlp(ln_2(x))`: `c_fc` → GELU → `c_proj` | `(B, T, 3072)` → `(B, T, 768)` |
| 5 | final `ln_f` | `(B, T, 768)` |
| 6 | `lm_head` (tied to `wte`) | `(B, T, 50257)` logits |
| 7 | cross-entropy vs targets (shifted by one) | scalar |

!!! tip "The biggest tensor is at the very end"
    At $B = 4$, $T = 1024$ the logits are $4\times1024\times50257$ numbers: 0.82 GB in fp32, more than all of the model's weights (124M × 4 bytes = 0.50 GB). That is why fused "cross-entropy from hidden states" kernels exist.

## 14.2 The code

**Five small classes: a config, attention, MLP, block, and the model. You have seen every line's math already.**

The configuration:

```python
--8<-- "code/gpt.py:config"
```

Causal self-attention. It's the multi-head attention of §12.6, using PyTorch's fused `scaled_dot_product_attention`, which runs a FlashAttention kernel when one is available (Ch. 19):

```python
--8<-- "code/gpt.py:attn"
```

The MLP and the block are as in Ch. 13:

```python
--8<-- "code/gpt.py:mlp"
```

```python
--8<-- "code/gpt.py:block"
```

The model: embeddings, blocks, final norm, tied output head, GPT-2 initialization, the loss, and generation.

```python
--8<-- "code/gpt.py:gpt"
```

Details worth noticing:

- **Weight tying** happens by assigning the *same* `Parameter` object to `lm_head.weight` and `wte.weight`. PyTorch then accumulates both uses' gradients into one tensor (branches accumulate, §7.2).
- **`_init_weights`**: $\mathcal{N}(0,0.02^2)$ everywhere, zeros for biases, and $0.02/\sqrt{2L}$ for the two residual output projections per block (Prop. 8.3).
- **The loss** flattens `(B, T, V)` logits to `(B·T, V)` and targets to `(B·T,)`: every position is one classification example (§9.9).
- **`generate`** crops the context to the last `block_size` tokens, uses only the logits at the last position, applies temperature and optional top-k, and samples (Ch. 18). It reruns the full context each step. The KV cache in Ch. 19–20 removes that waste.

## 14.3 Sanity checks before training

**Five cheap checks catch most bugs before you spend any GPU time.** The test suite runs each of these, and you should run them on any new model:

1. **Parameter count.** `GPT(GPTConfig())` has 124,439,808 parameters (§13.3). A wrong count means a wrong architecture.
2. **Output shape.** Logits are `(B, T, V)`.
3. **Initial loss ≈ $\ln V$.** At initialization the logits are small, the prediction is close to uniform, and the loss should be $\approx\ln V$ ([M8.3](../essentials/information.md#m83-cross-entropy-the-llm-training-loss)): 10.82 for GPT-2's vocabulary; the test uses $V = 50$, so $\ln50\approx3.91$. Much higher means overconfident initial logits (§8.2).
4. **Causality.** Changing a later token must not change earlier logits (Prop. 12.2).
5. **Overfit a tiny batch.** The loss should go to near zero. If it can't, there's a bug in the model or the loop.

## 14.4 The training loop

**Every LLM training script is the same five-line loop: batch, forward, zero the gradients, backward, step.**

```python
--8<-- "code/gpt.py:train"
```

This trains a 2-layer, 64-wide model on a few lines of Shakespeare, character by character. The structure is that of every LLM training script:

1. **Sample a batch** of random windows; the targets are the inputs shifted by one.
2. **Forward** to get the loss.
3. **`zero_grad`** (set to `None`, which is cheaper than filling with zeros), then **`backward`**.
4. **Clip** the global gradient norm to 1.0 (§5.8).
5. **`step`**: AdamW with $\beta = (0.9, 0.95)$ and weight decay 0.1 (§5.6).

It starts at $\ln V\approx3.6$ ($V = 35$ characters) and, in 300 steps, the loss falls below 1.0 (checked in the tests). It memorizes this tiny text; with real data you'd track a held-out validation loss. Here are real runs of exactly this function, and what happens when you break it:

<div class="fig" data-fig="c14-loss"></div>

!!! lab "Lab: Shakespeare"
    Download [tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) (1 MB), set `TEXT` to its contents, use `n_layer=6, n_head=6, n_embd=384, block_size=256, dropout=0.2`, hold out 10% for validation, and train for 5,000 steps on a GPU (or a smaller model on a laptop). nanoGPT reaches a validation loss of about **1.47** and generates convincingly Shakespeare-shaped text.

!!! question "Check yourself"
    1. A new model with $V = 32{,}000$ starts training at loss 25. What does that tell you?
    2. Why are the targets the inputs "shifted by one"?
    3. In the figure, the run with learning rate $3\times10^{-5}$ is still at 2.7 after 300 steps. Is the model broken?

    ??? success "Answers"
        1. Uniform guessing costs $\ln 32000\approx10.4$. A loss of 25 means the initial logits are far too large and confidently wrong: check the initialization of the output layer and embeddings (the "init std 1.0" run in the figure starts at 59.6).
        2. Position $t$ must predict token $t+1$, so the target sequence is the input sequence moved one place left: `x = data[i:i+T]`, `y = data[i+1:i+T+1]`.
        3. Not broken, just too slow: the loss is falling steadily. The default learning rate, 100× larger, gets below 2.7 in under 10 steps.

## 14.5 Loading OpenAI's pretrained GPT-2 weights

**Because our module names match GPT-2's checkpoint names, OpenAI's trained 124M model loads straight into our code.**

One twist: OpenAI's checkpoint uses a `Conv1D` layer that stores weights **transposed** relative to `nn.Linear`, so four kinds of matrices must be transposed (this is nanoGPT's `from_pretrained`):

```python
from transformers import GPT2LMHeadModel       # pip install transformers
from gpt import GPT, GPTConfig
import torch

def load_gpt2(name="gpt2"):
    hf = GPT2LMHeadModel.from_pretrained(name).state_dict()
    model = GPT(GPTConfig())                    # 124M config: matches "gpt2"
    sd = model.state_dict()
    transposed = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
    for k in sd:
        if k.endswith(".attn.bias") or k not in hf:  # skip masks and the tied lm_head alias
            continue
        w = hf[k]
        with torch.no_grad():
            sd[k].copy_(w.t() if k.endswith(transposed) else w)
    return model
```

!!! warning "Mind the dot in `\".attn.bias\"`"
    `"attn.c_attn.bias"` also ends with `"attn.bias"`. Without the leading dot, the test meant to skip attention-mask buffers silently skips the 12 query/key/value biases, and the loaded model's logits are off by up to ~180 on our test prompt. We checked: with the dot, the loaded model matches an independent NumPy implementation of GPT-2 to within $10^{-4}$.

With the weights loaded, `model.generate` on the GPT-2 tokenizer's encoding of "Hello, I'm a language model," produces fluent (if rambling) English, and "The Eiffel Tower is located in the city of" gets " Paris" as its most likely next token (6.4%, a small model's modest confidence). (This snippet needs network access and `transformers`, so it isn't part of the offline test suite.)

## 14.6 Reproducing GPT-2 (124M) for real

**The model is the same; what changes is the data, the batch size, and a handful of engineering tricks that make it 100× faster.**

Karpathy's [build-nanogpt](https://github.com/karpathy/build-nanogpt) trains this exact architecture from scratch and beats OpenAI's released GPT-2 124M on the HellaSwag benchmark. The recipe:

| Setting | Value | Why |
|---|---|---|
| Data | FineWeb-Edu, 10B-token sample | high-quality educational web text (Ch. 15) |
| Tokens per step | $2^{19} = 524{,}288$ (≈0.5M, GPT-3's choice for this size) | via **gradient accumulation** |
| Micro-batch | $B = 64$, $T = 1024$ per GPU | as large as memory allows |
| Optimizer | AdamW, $\beta = (0.9, 0.95)$, $\epsilon = 10^{-8}$, wd 0.1 on 2-D weights only | §5.6 |
| LR | peak $6\times10^{-4}$, linear warmup 715 steps, cosine to 10% | §5.7 |
| Steps | 19,073 (≈ 10B tokens, 1 epoch) | |
| Grad clip | 1.0 | |
| Result | val loss ≈ 3.0–3.3; HellaSwag ≈ 30% (GPT-2 124M: 29.4%) | |

**Gradient accumulation** gets a 0.5M-token batch from micro-batches that fit in memory. Gradients add up across `backward()` calls (`+=` again), so divide each micro-batch's loss by the number of micro-steps to get the *mean*:

```python
grad_accum_steps = total_batch_tokens // (B * T * world_size)   # e.g. 524288 // (64*1024*8) = 1
for step in range(max_steps):
    optimizer.zero_grad(set_to_none=True)
    for micro in range(grad_accum_steps):
        x, y = loader.next_batch()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):   # mixed precision (Ch. 16)
            _, loss = model(x, y)
        (loss / grad_accum_steps).backward()        # accumulate the MEAN gradient
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    for g in optimizer.param_groups:
        g["lr"] = lr_at(step, 6e-4, 715, max_steps)  # warmup + cosine (Ch. 5)
    optimizer.step()
```

**Performance tricks**, each explained in Karpathy's video and in Ch. 16 and 19, in order of impact on an A100/H100:

| # | Trick | What it does |
|---|---|---|
| 1 | **TF32 matmuls** (`torch.set_float32_matmul_precision("high")`) and **bf16 autocast** | run on Tensor Cores at 8–16× fp32 throughput |
| 2 | **`torch.compile(model)`** | fuses elementwise ops into fewer kernels, cutting memory traffic |
| 3 | **FlashAttention** via `F.scaled_dot_product_attention(is_causal=True)` | never materializes the $T\times T$ matrix |
| 4 | **"Nice numbers"**: pad the vocabulary from 50,257 to **50,304** ($= 2^7\cdot393$) | matmul dimensions divide evenly into GPU tiles; the padded tokens are never targets, so the network learns to give them near-zero probability. Several percent of speedup alone |
| 5 | **Fused AdamW** (`torch.optim.AdamW(..., fused=True)`) | one kernel for the whole optimizer step |
| 6 | **Distributed data parallel** across 8 GPUs (Ch. 16) | 8× the tokens per second |

In the video, these take one A100 from about 16K tokens/second (plain fp32) to about 170K, and 8 GPUs reach about 1.5M tokens/second, so the 10B-token run takes about 2 hours. In C/CUDA, [llm.c](https://github.com/karpathy/llm.c/discussions/481) reproduces GPT-2 124M in about 90 minutes on one 8×H100 node, for about \$20.

!!! llm "From GPT-2 to ChatGPT, for \$100"
    Karpathy's [nanochat](https://github.com/karpathy/nanochat) (2025) extends this into the full pipeline of a chat model in ~8,000 lines: train a tokenizer, pretrain a ~560M-parameter model, "midtrain" on conversations and multiple-choice data, SFT, optional RL on math problems, then serve it in a ChatGPT-style web UI, all in about 4 hours on one 8×H100 node. Parts IV–VI of this site explain each stage.

!!! question "Check yourself"
    1. Each GPU fits $B = 16$, $T = 1024$, and you have 4 GPUs. How many accumulation steps reach $2^{19}$ tokens per optimizer step?
    2. Why divide the loss by `grad_accum_steps` before `backward()`?

    ??? success "Answers"
        1. $524{,}288 / (16\cdot1024\cdot4) = 8$.
        2. `.grad` *adds* across `backward()` calls. Dividing each micro-batch loss by the number of micro-steps makes the sum equal to the gradient of the *mean* loss over the full batch (Exercise 4).

## Key takeaways

- A GPT is: embeddings (+ positions) → $L$ pre-norm blocks → final norm → tied output projection → cross-entropy on shifted targets.
- Shapes: `(B, T)` → `(B, T, C)` → heads `(B, H, T, d_h)` and scores `(B, H, T, T)` → `(B, T, C)` → `(B, T, V)`.
- Check before training: parameter count, logits shape, initial loss ≈ $\ln V$, causality, overfitting one batch.
- The training loop is: batch, forward, zero_grad, backward, clip, step, with AdamW, warmup + cosine.
- Real training uses gradient accumulation to reach large batches, bf16 autocast, `torch.compile`, FlashAttention, padded dimensions, and data parallelism.

## Exercises

1. Run `python code/gpt.py`. Then change `n_layer` to 1 and to 4. How do the final loss and the sample change?
2. Remove the causal mask (`is_causal=False`) and train the char-level model. Why does the training loss collapse toward 0, and why are the samples garbage?
3. Remove weight tying. How many parameters does GPT-2 small gain? Does the char-level training change?
4. Prove that `(loss / k).backward()` called on $k$ micro-batches of equal size gives the same gradient as one `backward()` on the concatenated batch with mean loss.
5. Why does padding the vocabulary to 50,304 not change what the model can learn?
6. **Code:** load the pretrained GPT-2 weights (§14.5), compute its loss on a paragraph of Wikipedia text, and convert it to perplexity and bits-per-byte (§4.7).

??? success "Solutions"
    1. On this 350-character text all three memorize it within 300 steps (see the "depth" runs in the figure: final losses 0.06–0.08, with 1 layer slightly ahead early on). Deeper models matter on real data, where they reach lower validation loss and more coherent samples.
    2. Without the mask, position $t$ can see $x_{t+1}$, the very token it should predict, and learns to copy it. At generation time the future isn't available, so the learned shortcut is useless (§12.4 shows a real run: training loss 0.05, loss with the mask 7.7).
    3. $50257\times768 = 38{,}597{,}376$ parameters. With a 35-character vocabulary the difference is negligible.
    4. Gradients are linear: $\nabla\frac1{kB}\sum_{i=1}^{kB}\ell_i = \sum_{j=1}^k\frac1k\nabla\Big(\frac1B\sum_{i\in\text{micro}_j}\ell_i\Big)$, and `.grad` accumulates the sum over the $k$ backward calls.
    5. The extra 47 tokens never appear in the data, so their only effect is 47 extra logits that training pushes down. The probabilities of real tokens are unaffected once those logits are very negative.
    6. Expect roughly 3–3.6 nats/token (perplexity ≈ 20–37). For reference, the GPT-2 paper reports perplexity 29.4 on WikiText-2 and 37.5 on WikiText-103 for the 124M model.

## Go deeper

!!! deeper "Optional: for the curious"
    - The math used here, in full: cross-entropy and perplexity ([§4.6–4.7](../math/information-theory.md#47-perplexity-and-bits-per-byte)), Adam and AdamW ([§5.6](../math/optimization.md#56-adaptive-methods-from-adagrad-to-adam)), learning-rate schedules ([§5.7](../math/optimization.md#57-learning-rate-schedules)).
    - S. Raschka, [Build a Large Language Model (From Scratch)](https://github.com/rasbt/LLMs-from-scratch): a book-length version of this chapter, with notebooks for pretraining and loading GPT-2 weights.
    - Stanford [CS336: Language Modeling from Scratch](https://stanford-cs336.github.io/spring2025/): the university course that builds and trains a Transformer LM end to end, with assignments.
    - Andrej Karpathy, [llm.c discussion #481](https://github.com/karpathy/llm.c/discussions/481): every hyperparameter and timing of a GPT-2 reproduction.

## References

- A. Radford et al., [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) (GPT-1, 2018) and [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2, 2019).
- T. Brown et al., [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (GPT-3, 2020), Table 2.1 (batch sizes and learning rates by model size).
- A. Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT), [build-nanogpt](https://github.com/karpathy/build-nanogpt), [llm.c](https://github.com/karpathy/llm.c), [nanochat](https://github.com/karpathy/nanochat).
- G. Penedo et al., [The FineWeb Datasets](https://arxiv.org/abs/2406.17557) (2024).
- R. Zellers et al., [HellaSwag](https://arxiv.org/abs/1905.07830) (ACL 2019).
