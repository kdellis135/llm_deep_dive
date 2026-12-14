---
seo_title: "Fine-Tuning LLMs in Practice: LoRA and QLoRA"
description: "When to fine-tune vs prompt or retrieve, the memory cost of full fine-tuning, LoRA math with a tested implementation, QLoRA and NF4, data preparation, hyperparameters and distillation."
level: core
time: "70 min"
---

# 23. Fine-Tuning in Practice

!!! abstract "In this chapter"
    **You'll learn**

    - to decide between prompting, retrieval and fine-tuning for a given problem;
    - to estimate the memory of full fine-tuning (about 16 bytes per parameter);
    - how LoRA works: the low-rank update, its initialization, gradients, scaling and merging, with a tested implementation;
    - how QLoRA fits large fine-tunes on one GPU (NF4, double quantization, paged optimizers);
    - to prepare data, choose hyperparameters and evaluate a fine-tune;
    - distillation, and how fine-tuned models are served.

    **Why it matters:** fine-tuning is how you adapt a general model to your domain, format, style or latency budget. It's also widely misused: most "the model doesn't know our product" problems are retrieval problems, not fine-tuning problems. This chapter gives you the judgment and the mechanics.

!!! prereq "Before you start"
    - [M3 §M3.7 · Rank and low-rank matrices](../essentials/matrices.md#m37-rank-and-low-rank-matrices): a low-rank matrix is a tall-thin matrix times a short-wide one. That is all LoRA is.
    - [M3 §M3.6 · A neural-network layer](../essentials/matrices.md#m36-a-neural-network-layer-and-batches): a layer $\mathbf{y} = \mathbf{W}\mathbf{x}$ and the shape of $\mathbf{W}$.
    - [Ch. 16 §16.1 · The memory budget](../scale/distributed.md#161-the-memory-budget): where training's 16 bytes per parameter come from.
    - [Ch. 19 §19.5 · Quantization](../inference/efficient.md#195-quantization): absmax scaling, which QLoRA builds on.
    - [Ch. 21 §21.2 · SFT](post-training.md#212-supervised-fine-tuning-sft): most fine-tuning is supervised fine-tuning with a loss mask; DPO (§21.7) for preferences.
    - For the full math (optional): rank in [§1.5](../math/linear-algebra.md#15-span-independence-basis-rank) and the SVD in [§1.9](../math/linear-algebra.md#19-the-singular-value-decomposition-svd).

!!! watch "Watch & read"
    Umar Jamil, *LoRA: Low-Rank Adaptation of Large Language Models, explained visually + PyTorch code from scratch*: the picture of §23.4, then the code.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/PXWYUTMt-AU" allowfullscreen loading="lazy"></iframe></div>

    - E. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (2021) and T. Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (2023): the two papers behind this chapter, both readable.
    - S. Raschka, [Practical Tips for Finetuning LLMs Using LoRA](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms) (2023), with hundreds of controlled experiments.
    - Hugging Face [PEFT](https://huggingface.co/docs/peft) and [TRL](https://huggingface.co/docs/trl) documentation.
    - **MIT lectures:** 15.773 [Parameter-efficient fine-tuning](https://www.youtube.com/watch?v=d-tngNnaG4U) · 6.7960 [L18 Transfer learning I](https://www.youtube.com/watch?v=tNfuZ9Imt3M) · [L19 Transfer learning II](https://www.youtube.com/watch?v=RUdQMHV-7KM).

---

## 23.1 Should you fine-tune?

**Fine-tune to change behavior. Retrieve to supply knowledge. Prompt first.**

Work up this ladder, and stop at the first rung that meets your quality, cost and latency targets:

1. **Prompting** (Ch. 25): clear instructions, examples, structured output. Minutes to iterate.
2. **Retrieval-augmented generation** (Ch. 26): give the model the facts it needs at query time.
3. **Fine-tuning**: change the model's behavior by training.

| Goal | Best tool | Why |
|---|---|---|
| Model must know facts that change, or many private documents | **RAG** | facts stay current and citable; fine-tuning teaches facts unreliably and can increase hallucination ([Gekhman et al., 2024](https://arxiv.org/abs/2405.05904)) |
| Consistent format, style, tone or persona | fine-tuning (or a good prompt) | behaviors are what SFT teaches well (§21.2) |
| A narrow task done by a much smaller, cheaper, faster model | fine-tuning / **distillation** | a small tuned model can match a large general one on one task |
| A specialized skill or domain language (legal drafting, a DSL, a rare language) | fine-tuning, often with continued pretraining | needs many examples |
| Better judgment from preference data | preference fine-tuning (DPO) or RL fine-tuning | §21.7, §22.3 |

Fine-tuning has real costs: data collection, training infrastructure, an evaluation suite, model hosting, and a model that's frozen at a base version while the providers' general models keep improving. A fine-tuned small model can be overtaken by the next general model release.

!!! question "Check yourself"
    1. A legal team wants answers that cite the firm's 20,000 internal memos. Fine-tune or retrieve?
    2. A product needs every answer as strict JSON in a house style, and prompting gets it right 95% of the time. What is the next step?
    3. Why can fine-tuning a model on new facts make it hallucinate *more*?

    ??? success "Answers"
        1. Retrieve (RAG): the memos are knowledge, they change, and answers must cite them.
        2. First structured output / constrained decoding (§18.7) and a better prompt; if behavior is still unreliable, a small fine-tune on correct examples teaches the format well.
        3. Training it to state facts it didn't know teaches it to answer confidently beyond its knowledge (Gekhman et al.).

## 23.2 Full fine-tuning

**Updating every weight costs the full training memory: about 16 bytes per parameter.**

Updating every weight needs the full training memory of §16.1:

| Per parameter | Bytes |
|---|---|
| weights (bf16) | 2 |
| gradients (bf16) | 2 |
| fp32 master copy of the weights | 4 |
| Adam first moment $m$ (fp32) | 4 |
| Adam second moment $v$ (fp32) | 4 |
| **Total** | **16** |

So about **16 bytes per parameter** plus activations: about 112 GB for a 7B model, 128 GB for Llama 3 8B. That's multi-GPU territory with FSDP.

It gives the most capacity to change the model, and also the most **catastrophic forgetting**: a model fine-tuned hard on one task can lose general abilities it had before. Use low learning rates (around $10^{-5}$), few epochs, and mix in general data if forgetting matters.

## 23.3 Parameter-efficient fine-tuning (PEFT)

**Freeze the pretrained weights and train a small number of new parameters.**

| Method | What is trained | Trade-off |
|---|---|---|
| **Adapters** ([Houlsby et al., 2019](https://arxiv.org/abs/1902.00751)) | small bottleneck MLPs inserted in each block | add inference latency |
| **Prompt / prefix tuning** ([Lester et al., 2021](https://arxiv.org/abs/2104.08691); [Li & Liang, 2021](https://arxiv.org/abs/2101.00190)) | "virtual token" embeddings prepended to the input (or to each layer's keys and values) | very few parameters, but weaker |
| **LoRA** | a low-rank update to existing weight matrices | no added latency after merging; **the standard choice** |

## 23.4 LoRA

**LoRA freezes the weight matrix $\mathbf{W}_0$ and learns a small low-rank correction $\mathbf{B}\mathbf{A}$ next to it.**

<div class="fig" data-fig="c23-lora-diagram"></div>

For a frozen pretrained weight $\mathbf{W}_0\in\R^{d_\text{out}\times d_\text{in}}$, LoRA ([Hu et al., 2021](https://arxiv.org/abs/2106.09685)) learns

$$
\mathbf{W} = \mathbf{W}_0 + \frac{\alpha}{r}\,\mathbf{B}\mathbf{A},\qquad \mathbf{B}\in\R^{d_\text{out}\times r},\ \mathbf{A}\in\R^{r\times d_\text{in}},\ r\ll\min(d_\text{in},d_\text{out}),
$$

so the forward pass is $\mathbf{h} = \mathbf{W}_0\mathbf{x}+\frac\alpha r\mathbf{B}(\mathbf{A}\mathbf{x})$. The update $\mathbf{B}\mathbf{A}$ has rank at most $r$ (Thm 1.8).

- $r$, the **rank**, is the width of the bottleneck: $\mathbf{A}$ squeezes the $d_\text{in}$-dimensional input to $r$ numbers, $\mathbf{B}$ expands them back to $d_\text{out}$.
- $\alpha$ is a fixed scale; $\alpha/r$ multiplies the update (more below).
- Only $\mathbf{A}$ and $\mathbf{B}$ are trained.

```python
--8<-- "code/lora.py:lora"
```

<div class="widget" data-widget="lora"></div>

**Parameter count.** $r(d_\text{in}+d_\text{out})$ instead of $d_\text{in}d_\text{out}$. For a $4096\times4096$ matrix with $r = 16$: 131,072 vs 16.8M, **0.78%**. The paper fine-tuned GPT-3 175B with 10,000× fewer trainable parameters and 3× less GPU memory, matching full fine-tuning quality. The memory saving comes from not storing gradients and Adam states for the frozen weights. Only the forward/backward activations and the frozen bf16 weights remain.

### Initialization

$\mathbf{A}$ is random (Kaiming-uniform, like `nn.Linear`) and $\mathbf{B} = \mathbf{0}$. So at step 0, $\mathbf{B}\mathbf{A} = \mathbf{0}$ and the model is **exactly** the pretrained model (checked in the tests). Training starts from the pretrained function, not from a random perturbation of it. Tick "At initialization" in the figure above.

### Gradients

With $\mathbf{g} = \partial\mathcal{L}/\partial\mathbf{h}$ and $s = \alpha/r$, by Theorem 2.6:

$$
\nabla_\mathbf{B}\mathcal{L} = s\,\mathbf{g}\,(\mathbf{A}\mathbf{x})^\top,\qquad \nabla_\mathbf{A}\mathcal{L} = s\,\mathbf{B}^\top\mathbf{g}\,\mathbf{x}^\top.
$$

At initialization $\mathbf{B} = \mathbf{0}$, so $\nabla_\mathbf{A}\mathcal{L} = \mathbf{0}$: in the first step only $\mathbf{B}$ moves, and $\mathbf{A}$ starts learning once $\mathbf{B}\ne\mathbf{0}$. (If both were zero, neither would ever move; if both were random, the model would start perturbed.)

??? proof "Where these gradients come from (optional)"
    **Step 1 · Name the bottleneck.** Let $\mathbf{u} = \mathbf{A}\mathbf{x}\in\R^r$, so $\mathbf{h} = \mathbf{W}_0\mathbf{x} + s\,\mathbf{B}\mathbf{u}$.

    **Step 2 · $\mathbf{B}$ is an ordinary linear layer with input $s\mathbf{u}$.** For any layer $\mathbf{h} = \mathbf{W}\mathbf{z}$, the weight gradient is (output gradient) × (input)$^\top$ (Thm 2.6). Here that gives $\nabla_\mathbf{B}\mathcal{L} = s\,\mathbf{g}\,\mathbf{u}^\top = s\,\mathbf{g}\,(\mathbf{A}\mathbf{x})^\top$.

    **Step 3 · Pass the gradient back to $\mathbf{u}$.** $\partial\mathcal{L}/\partial\mathbf{u} = s\,\mathbf{B}^\top\mathbf{g}$.

    **Step 4 · $\mathbf{A}$ is a linear layer with input $\mathbf{x}$.** So $\nabla_\mathbf{A}\mathcal{L} = (\partial\mathcal{L}/\partial\mathbf{u})\,\mathbf{x}^\top = s\,\mathbf{B}^\top\mathbf{g}\,\mathbf{x}^\top$. $\blacksquare$

### Why low rank suffices { .optional }

Fine-tuning updates appear to have low **intrinsic dimension**: Aghajanyan et al. ([2021](https://arxiv.org/abs/2012.13255)) showed that optimizing a random projection of just a few hundred parameters can reach 90% of full fine-tuning performance on many tasks, and larger pretrained models have *lower* intrinsic dimension. Hu et al. found that the learned $\Delta\mathbf{W}$ has a few dominant singular values, and that it amplifies directions already present in $\mathbf{W}_0$ but not emphasized.

### Scaling α/r

The factor makes the update's scale less sensitive to $r$, so a learning rate tuned for one rank roughly carries over to another. Common practice is $\alpha = 2r$ or $\alpha = r$. For example $r = 16$, $\alpha = 32$ gives $s = 2$. **rsLoRA** ([Kalajdzievski, 2023](https://arxiv.org/abs/2312.03732)) argues for $\alpha/\sqrt r$ so that large ranks keep learning.

### Merging

After training, fold the update into the weight: $\mathbf{W}\leftarrow\mathbf{W}_0+\frac\alpha r\mathbf{B}\mathbf{A}$. Inference then has **zero extra cost** (tested: merged and unmerged outputs agree). Alternatively, keep adapters separate to serve many fine-tunes over one base model (§23.10).

### Where to apply LoRA

The original paper used only $\mathbf{W}_Q$ and $\mathbf{W}_V$. QLoRA and later studies found that applying it to **all linear layers** (attention and MLP) matters more than the rank. `add_lora` in our code wraps the layers you name:

```python
from llama import Llama, LlamaConfig
from lora import add_lora

model = Llama(LlamaConfig(vocab_size=1000, dim=256, n_layers=4, n_heads=8, n_kv_heads=2, ffn_dim=688))
add_lora(model, target_names=("wq", "wk", "wv", "wo", "w1", "w2", "w3"), r=16, alpha=32)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
```

(Make sure to freeze the embeddings and norms too, or train them deliberately.)

### What LoRA trades off

Biderman et al., [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673) (2024): on tasks far from pretraining (e.g. continued pretraining on code), LoRA underperforms full fine-tuning, but it also preserves the base model's other abilities better. For instruction and style tuning, LoRA is usually on par.

!!! question "Check yourself"
    1. How many trainable parameters does LoRA with $r = 8$ add to a $4096\times1024$ matrix ($d_\text{in} = 4096$, $d_\text{out} = 1024$)?
    2. Why is the model exactly the pretrained one at step 0, and why does only $\mathbf{B}$ change in the first step?
    3. After merging, how much slower is inference than with the base model?

    ??? success "Answers"
        1. $8\times(4096+1024) = 40{,}960$, versus $4{,}194{,}304$ for the full matrix (0.98%).
        2. $\mathbf{B} = \mathbf{0}$ makes $\mathbf{B}\mathbf{A} = \mathbf{0}$; and $\nabla_\mathbf{A}\mathcal{L} = s\mathbf{B}^\top\mathbf{g}\mathbf{x}^\top = \mathbf{0}$ while $\mathbf{B} = \mathbf{0}$.
        3. Not at all: the merged matrix has the same shape as $\mathbf{W}_0$.

## 23.5 QLoRA

**Store the frozen model in 4 bits; train 16-bit LoRA adapters on top.**

QLoRA ([Dettmers et al., 2023](https://arxiv.org/abs/2305.14314)) stores the frozen base model in **4 bits** and trains LoRA adapters in bf16 on top. Gradients flow *through* the dequantized 4-bit weights into the adapters. It made fine-tuning a 65B model possible on **one 48 GB GPU**, matching 16-bit LoRA quality. Three ingredients:

1. **NF4 (4-bit NormalFloat).** Pretrained weights are roughly normally distributed. NF4 places its 16 levels at the **quantiles** of $\mathcal{N}(0,1)$ (rescaled to $[-1,1]$, with an exact zero), so each level is used about equally often. That's information-theoretically optimal for normal data. Each block of 64 weights has its own absmax scale.
2. **Double quantization.** The per-block fp32 scales themselves cost $32/64 = 0.5$ bits per parameter. Quantizing them to 8 bits (in blocks of 256) cuts that to about $8/64 + 32/(64\cdot256)\approx0.127$ bits per parameter.
3. **Paged optimizers.** Optimizer states move to CPU memory automatically during memory spikes (long sequences), using unified memory, to avoid out-of-memory crashes.

<div class="fig" data-fig="c23-nf4"></div>

Memory for a 7B model: about 3.5–4 GB for the 4-bit weights, plus adapters, their optimizer states and activations, which fits a 16–24 GB consumer GPU. The figure below adds it all up for two real model sizes.

<div class="fig" data-fig="c23-memory"></div>

!!! key "Key idea"
    Full fine-tuning pays 16 bytes for every parameter. LoRA pays 2 bytes per frozen parameter plus 16 per adapter parameter; QLoRA pays about half a byte per frozen parameter. The frozen weights dominate, so quantizing them is what makes big models fit.

!!! question "Check yourself"
    1. Why does NF4 spend more of its 16 levels near zero than a uniform 4-bit grid?
    2. With 4-bit weights and one fp32 scale per 64 weights, how many bits does each weight really cost? With double quantization?
    3. Roughly how much memory do the 4-bit weights of a 70B model take?

    ??? success "Answers"
        1. Weights are roughly normal, so most of them are near zero; quantile-spaced levels put the resolution where the weights are, and each level is used about equally often.
        2. $4 + 32/64 = 4.5$ bits; with double quantization about $4 + 0.127 = 4.127$ bits.
        3. $70\times10^9\times4.127/8\approx36$ GB.

## 23.6 Preparing data

**Data quality decides the outcome far more than hyperparameters.**

- **Format.** Chat-formatted JSONL, one conversation per line, matching the chat template you'll use at inference:

    ```json
    {"messages": [{"role": "system", "content": "You are a support agent for Acme..."},
                  {"role": "user", "content": "How do I reset my router?"},
                  {"role": "assistant", "content": "Here are the steps: ..."}]}
    ```

- **Size.** For style and format: a few hundred to a few thousand high-quality examples. For a new skill: thousands to tens of thousands.
- **Quality.** Every response should be one you'd be happy for the model to give. Inconsistent or wrong examples teach inconsistency. Review a random sample by hand.
- **Coverage.** Include edge cases, refusals or "I don't know" answers where appropriate, multi-turn examples if you need multi-turn behavior, and the real distribution of inputs (length, language, typos).
- **Splits.** Hold out a validation and a test set, deduplicated against training, before you start. Decontaminate any benchmark you plan to report.
- **Synthetic data.** Generate candidates with a strong model, then filter (by rules, a grader model, or humans). Check the model provider's terms of use before training on its outputs.

## 23.7 Hyperparameters that work

**Good defaults exist; start from them.**

| Setting | Full fine-tuning | LoRA / QLoRA |
|---|---|---|
| Learning rate | $5\times10^{-6}$ – $2\times10^{-5}$ | $1\times10^{-4}$ – $3\times10^{-4}$ |
| Schedule | warmup 3–10%, cosine or linear decay | same |
| Epochs | 1–3 | 1–3 (watch validation loss) |
| Rank $r$, $\alpha$ | n/a | $r = 8$–64, $\alpha = r$ or $2r$ |
| Target modules | all | all linear layers |
| Batch size | 32–128 sequences (with accumulation) | same |
| Loss | response tokens only (§21.2) | same |

Signs of overfitting: validation loss rising while training loss falls; outputs that copy phrases from training examples; loss of general abilities. Fix with fewer epochs, a lower learning rate, more diverse data, or a smaller rank.

A complete supervised fine-tuning script with Hugging Face TRL and PEFT (illustrative; library APIs change, so check the current docs):

```python
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

dataset = load_dataset("json", data_files={"train": "train.jsonl", "validation": "val.jsonl"})
peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                         target_modules="all-linear", task_type="CAUSAL_LM")
args = SFTConfig(
    output_dir="out", num_train_epochs=2, learning_rate=2e-4, lr_scheduler_type="cosine",
    warmup_ratio=0.05, per_device_train_batch_size=4, gradient_accumulation_steps=8,
    bf16=True, logging_steps=10, eval_strategy="steps", eval_steps=100,
    assistant_only_loss=True,          # loss on assistant turns only
)
trainer = SFTTrainer(model="Qwen/Qwen2.5-1.5B-Instruct", args=args, peft_config=peft_config,
                     train_dataset=dataset["train"], eval_dataset=dataset["validation"])
trainer.train()
```

Here `per_device_train_batch_size=4` with `gradient_accumulation_steps=8` gives an effective batch of 32 sequences per GPU.

## 23.8 Evaluating a fine-tune

**Beat the best prompt, and check that nothing else broke.**

1. **Task metric on the held-out test set**: exact match, F1, pass rate of unit tests, or a rubric scored by humans or an LLM judge (Ch. 29). Compare against the base model with your best prompt, which is the baseline fine-tuning must beat.
2. **Regression suite**: a sample of general capabilities (instruction following, safety, reasoning) to detect forgetting.
3. **Qualitative review** of outputs on real inputs, especially failures.

## 23.9 Distillation

**Train a small *student* to imitate a large *teacher*.**

| Kind | How | Notes |
|---|---|---|
| **Sequence-level distillation** (most common with API models) | generate teacher responses for many prompts and run SFT on them | how DeepSeek-R1's small reasoning models were made (§22.5) |
| **Logit distillation** | minimize $\KL(p_\text{teacher}\Vert p_\text{student})$ over the full next-token distribution at each position, often with a temperature ([Hinton et al., 2015](https://arxiv.org/abs/1503.02531)) | carries much more information per example ("dark knowledge": which wrong answers are nearly right), but requires the teacher's logits, so it's mostly done in-house (e.g. Gemma and Llama 3.2's small models were distilled from larger ones) |
| **On-policy distillation** | the student generates and the teacher scores the student's own tokens (reverse KL) | fixes the train/test mismatch of imitating teacher-written text ([Agarwal et al., 2024](https://arxiv.org/abs/2306.13649)) |

## 23.10 Serving fine-tuned models

**Merge for simplicity, or keep adapters separate to serve many fine-tunes on one base model.**

- **Merged weights**: simplest; one model per fine-tune.
- **Multi-LoRA serving**: keep one base model in GPU memory and many small adapters, batching requests for different adapters together ([S-LoRA](https://arxiv.org/abs/2311.03285), [Punica](https://arxiv.org/abs/2310.18547)). vLLM and SGLang support this. A 16-rank adapter for a 7B model is only tens of MB.
- **Quantize after merging** (GPTQ/AWQ, §19.5) for cheaper deployment, and re-evaluate afterwards.
- **Hosted fine-tuning**: several API providers offer fine-tuning of their models (supervised, preference, or RL fine-tuning with graders). Availability and supported models change frequently, so check the current documentation.

## Key takeaways

- Prompt first, retrieve for knowledge, fine-tune for behavior, format, style, narrow tasks and smaller models.
- Full fine-tuning: ~16 bytes/parameter, most capacity, most forgetting.
- LoRA: $\mathbf{W}_0+\frac\alpha r\mathbf{B}\mathbf{A}$ with $\mathbf{B} = 0$ at init (exact identity at start), $r(d_\text{in}+d_\text{out})$ parameters, mergeable for zero inference overhead. Apply to all linear layers; learning rate around $2\times10^{-4}$.
- QLoRA: frozen NF4 4-bit base + bf16 LoRA, double quantization and paged optimizers. Fine-tune big models on one GPU.
- Data quality and a held-out evaluation decide success. Distillation turns a large model's outputs into a small model's skills.

## Exercises

1. Compute LoRA's trainable parameters for Llama 3 8B with $r = 16$ applied to all seven linear layers in every block ($d = 4096$, KV dim 1024, FFN 14336, 32 layers).
2. Show that if $\mathbf{A}$ were initialized to zero (and $\mathbf{B}$ randomly), training would also work. Why do implementations zero $\mathbf{B}$ instead? (Hint: think about which matrix receives the input $\mathbf{x}$.)
3. Prove that the LoRA update $\mathbf{B}\mathbf{A}$ can represent any matrix of rank $\le r$, and that its column space is spanned by the columns of $\mathbf{B}$.
4. Estimate the memory for QLoRA fine-tuning of a 70B model: 4-bit weights with double quantization, LoRA with $r = 16$ on all linear layers, Adam states in fp32 for the adapters (ignore activations).
5. A team wants their support bot to know their product documentation, which changes weekly. Should they fine-tune? What would you build instead?
6. **Code:** fine-tune a 0.5–1.5B instruct model with LoRA on 500 examples of a narrow task (e.g. extracting fields from emails into JSON). Compare against the base model with a few-shot prompt.

??? success "Solutions"
    1. Per layer: $\mathbf{W}_Q$ and $\mathbf{W}_O$: $16(4096+4096)$ each; $\mathbf{W}_K,\mathbf{W}_V$: $16(4096+1024)$ each; $\mathbf{W}_1,\mathbf{W}_3$: $16(4096+14336)$ each; $\mathbf{W}_2$: $16(14336+4096)$. Sum $= 16\cdot(16384+10240+55296) = 1{,}310{,}720$; ×32 ≈ 41.9M (0.52% of 8B).
    2. With $\mathbf{A} = \mathbf{0}$ the product is also 0 at init, and $\nabla_\mathbf{A} = s\mathbf{B}^\top\mathbf{g}\mathbf{x}^\top\ne0$, so it trains. Convention aside, zeroing $\mathbf{B}$ lets $\mathbf{A}$ act as a fixed random projection of the input at first while $\mathbf{B}$ learns the output side; empirically both work, and the original paper chose $\mathbf{B} = 0$.
    3. Any rank-$\le r$ matrix has a factorization $\mathbf{U}_r\boldsymbol\Sigma_r\mathbf{V}_r^\top$ (truncated SVD, Thm 1.11): set $\mathbf{B} = \mathbf{U}_r\boldsymbol\Sigma_r$, $\mathbf{A} = \mathbf{V}_r^\top$. Every column of $\mathbf{B}\mathbf{A}$ is $\mathbf{B}$ times a column of $\mathbf{A}$, so it lies in the span of $\mathbf{B}$'s columns.
    4. Weights: $70\times10^9\times4.127/8\approx36$ GB. LoRA on all linear layers at $r = 16$ is roughly 0.3% of parameters ≈ 0.2B: bf16 weights 0.4 GB + fp32 Adam states (8 bytes) 1.6 GB + gradients 0.4 GB. Total ≈ 39 GB before activations, so it fits a 48 GB GPU with modest batch sizes. (This treats every weight as 4-bit. In practice the embedding and output layers often stay in bf16, which adds about 3 GB for Llama 3 70B's large vocabulary; the figure in §23.5 includes it.)
    5. No. Build RAG over the documentation (Ch. 26), re-indexed on each change; optionally fine-tune for tone and format later.
    6. Typically the fine-tuned small model matches or beats few-shot prompting of the same model in accuracy and format reliability, and needs much shorter prompts.

## Go deeper

!!! deeper "Optional: for the curious"
    - Why a rank-$r$ matrix factors as $\mathbf{B}\mathbf{A}$, and what the best rank-$r$ approximation is: [Ch. 1 §1.5](../math/linear-algebra.md#15-span-independence-basis-rank) and [The best low-rank approximation](../math/linear-algebra.md#the-best-low-rank-approximation) (Math Reference); the full lesson is [Math in Depth: the SVD](../math-in-depth/linear-algebra/svd.md).
    - J. Schulman and Thinking Machines, [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) (2025): when LoRA matches full fine-tuning (including for RL), and the learning rates that make it work.
    - Hugging Face, [Making LLMs even more accessible with bitsandbytes, 4-bit quantization and QLoRA](https://huggingface.co/blog/4bit-transformers-bitsandbytes): QLoRA in practice, with code.
    - S.-Y. Liu et al., [DoRA](https://arxiv.org/abs/2402.09353): splits each weight into magnitude and direction and applies LoRA to the direction, closing part of the gap to full fine-tuning.

## References

- E. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (ICLR 2022).
- T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer, [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (NeurIPS 2023).
- A. Aghajanyan, L. Zettlemoyer, S. Gupta, [Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning](https://arxiv.org/abs/2012.13255) (ACL 2021).
- D. Biderman et al., [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673) (TMLR 2024).
- S.-Y. Liu et al., [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353) (ICML 2024).
- Z. Gekhman et al., [Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?](https://arxiv.org/abs/2405.05904) (EMNLP 2024).
- C. Zhou et al., [LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206) (NeurIPS 2023).
