---
seo_title: "Tokenization & BPE: How LLMs Read Text"
description: "Why LLMs use subword tokens: Unicode and UTF-8, byte-pair encoding (BPE) with a complete implementation, GPT-4's pre-tokenization regex, chat templates, WordPiece and SentencePiece."
level: core
time: "60 min"
---

# 10. Tokenization

!!! abstract "In this chapter"
    **You'll learn**

    - why LLMs read **subword tokens**, not characters or words
    - how text becomes bytes: Unicode code points and UTF-8, down to the bits
    - how **byte-pair encoding (BPE)** learns a vocabulary, and how it encodes and decodes, with a complete implementation
    - what the pre-tokenization regex, special tokens and **chat templates** do
    - how vocabulary size trades sequence length against parameters, with real numbers
    - which LLM oddities (spelling, arithmetic, the "token tax") are really tokenization effects

    **Why it matters:** the tokenizer decides what the model can "see". It's why LLMs struggle to count the r's in "strawberry", why non-English text costs more, and why you're billed per token. It is also the one part of an LLM that is trained separately and then frozen.

!!! prereq "Before you start"
    - [Ch. 9 Language Modeling Basics](../nn/language-modeling.md): a language model predicts the next item from a fixed vocabulary, and an [embedding](../nn/language-modeling.md#95-word-embeddings) turns each item's id into a vector.
    - Basic Python strings and bytes (`"é".encode("utf-8")`). No other math is needed in this chapter.

<div class="fig" data-fig="c10-tokens"></div>

!!! watch "Watch"
    Andrej Karpathy, *Let's build the GPT Tokenizer* (2 h 13 min). This chapter follows it closely, and our `bpe.py` follows his [minbpe](https://github.com/karpathy/minbpe).

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/zduSFxRajkE" allowfullscreen loading="lazy"></iframe></div>

    More:

    - Hugging Face, [Byte Pair Encoding tokenization](https://www.youtube.com/watch?v=HEikzVL-lZU) (a short video) and the matching [LLM course section](https://huggingface.co/learn/llm-course/chapter6/5), with code: BPE in five minutes if two hours is too much today.
    - Andrej Karpathy, [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI): its first part shows tokenization in the context of the whole pipeline.
    - Play: [Tiktokenizer](https://tiktokenizer.vercel.app/) shows how real tokenizers split any text you type.

    **MIT lectures:** 15.773 [Text vectorization](https://www.youtube.com/watch?v=duBLxHjaecQ).

---

## 10.1 Characters, words or subwords?

**The model needs a finite list of symbols, its vocabulary $\mathcal{V}$. Choosing the symbols trades vocabulary size against sequence length.**

Take Article 1 of the Universal Declaration of Human Rights in English (170 characters). Here is how long it is in each unit, counted with real tokenizers:

| Unit | Vocabulary size | Length of the sentence | Problems |
|---|---|---|---|
| Bytes / characters | tiny (256 bytes) | 170 | sequences ≈ 4–5× longer; attention cost grows like $T^2$; spelling must be learned from scratch |
| Words | huge (millions), still incomplete | 30 words | unknown words (OOV), typos, "run"/"runs"/"running" unrelated, no sharing across languages |
| **Subwords** (GPT-4's `cl100k_base`) | 100,277 | **33** | splits are statistical, not linguistic |

Subword tokenization keeps frequent words whole (`" the"`, `" model"`) and breaks rare words into reusable pieces (`" token"` + `"ization"`).

!!! key "Key idea"
    With a byte-level base vocabulary, **no input is ever out-of-vocabulary**: in the worst case a string falls back to its individual bytes.

## 10.2 Unicode and UTF-8

**Computers store bytes, not letters. Before a tokenizer can do anything, text must become a sequence of bytes, and UTF-8 is the rule for doing that.**

It happens in two steps:

1. **Characters → code points.** Unicode gives every character a number, its **code point**, from 0 to 0x10FFFF (about 150,000 are assigned). Python's `ord("猫")` is 29,483, written U+732B.
2. **Code points → bytes.** Using the code points themselves as the vocabulary would be too large and too sparse, so each code point is encoded into **1 to 4 bytes** with **UTF-8**.

Type your own text in the figure to see both steps:

<div class="fig" data-fig="c10-utf8"></div>

UTF-8 is a variable-length code. The leading bits of each byte say what kind of byte it is:

| Code point range | Bytes | Bit pattern (`x` = bits of the code point) |
|---|---|---|
| U+0000 – U+007F (ASCII) | 1 | `0xxxxxxx` |
| U+0080 – U+07FF | 2 | `110xxxxx 10xxxxxx` |
| U+0800 – U+FFFF | 3 | `1110xxxx 10xxxxxx 10xxxxxx` |
| U+10000 – U+10FFFF | 4 | `11110xxx 10xxxxxx 10xxxxxx 10xxxxxx` |

!!! example "Worked example: encoding é by hand"
    `"é"` is U+00E9 = 233. That is above 0x7F and below 0x800, so it takes **2 bytes**.

    | Step | Result |
    |---|---|
    | 233 in binary, padded to the 11 free bits | `00011 101001` |
    | fill the pattern `110xxxxx 10xxxxxx` | `11000011 10101001` |
    | in hex | `C3 A9` |

    The same rule gives `"a"` → `61`, `"猫"` (U+732B) → `E7 8C AB`, `"🐈"` (U+1F408) → `F0 9F 90 88`. Check in Python: `"é".encode("utf-8")` is `b'\xc3\xa9'`.

Why UTF-8 won:

- **Backward compatible** with ASCII: English text is unchanged, one byte per character.
- **Self-synchronizing**: continuation bytes always start with `10`, so you can find character boundaries anywhere in a stream.
- **Dominant on the web**, so training data already comes in it.

The cost: Chinese, Japanese and Hindi characters take 3 bytes each. A byte-level tokenizer starts from these 256 possible byte values and learns to merge them.

## 10.3 Byte-pair encoding

**BPE builds a vocabulary by repeatedly gluing together the pair of symbols that occurs most often, like a compression algorithm.**

BPE began as a compression algorithm ([Gage, 1994](https://www.derczynski.com/papers/archive/BPE_Gage.pdf)) and was adapted for neural machine translation by [Sennrich, Haddow & Birch (2016)](https://arxiv.org/abs/1508.07909). GPT-2 made it byte-level ([Radford et al., 2019](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)).

!!! definition "Algorithm 10.1 (BPE training)"
    1. Start with the training text as a sequence of byte ids (0–255). The vocabulary is the 256 single bytes.
    2. Count every adjacent pair of ids.
    3. Take the most frequent pair $(a, b)$, create a new id $k$ (256, 257, …), record the merge $(a, b)\to k$, and replace every occurrence of $a\,b$ with $k$.
    4. Repeat steps 2–3 until the vocabulary reaches the target size.

    The output is an **ordered list of merges**. The vocabulary size is $256+\#\text{merges}$.

!!! example "Worked example: three merges on `aaabdaaabac`"
    The bytes are `a`=97, `b`=98, and so on. Each merge picks the most frequent pair:

    ```text
    merge 1: (97, 97)   -> 256 b'aa'    (4x)     aaabdaaabac -> [256]a b d [256]a b a c
    merge 2: (256, 97)  -> 257 b'aaa'   (2x)     -> [257] b d [257] b a c
    merge 3: (257, 98)  -> 258 b'aaab'  (2x)     -> [258] d [258] a c        11 bytes -> 5 tokens
    ```

    After three merges, 11 bytes are 5 tokens, and the vocabulary has $256+3 = 259$ entries.

Try it on your own text. Each click performs one merge; watch frequent words turn into single tokens:

<div class="widget" data-widget="bpe"></div>

The two helpers do all the work. `get_stats` counts pairs and `merge` replaces one pair everywhere:

```python
--8<-- "code/bpe.py:helpers"
```

!!! question "Check yourself"
    1. How many bytes does `"naïve"` take in UTF-8?
    2. A BPE tokenizer was trained with 49,744 merges. How big is its vocabulary?
    3. Why can a byte-level BPE tokenizer encode an emoji it never saw in training?

    ??? success "Answers"
        1. 6: `n`, `a`, `v`, `e` take 1 byte each and `ï` (U+00EF) takes 2.
        2. $256 + 49{,}744 = 50{,}000$.
        3. Every emoji is 4 UTF-8 bytes, and all 256 bytes are in the base vocabulary. In the worst case it is 4 tokens.

## 10.4 Encoding and decoding

**Decoding is a table lookup. Encoding must replay the training merges in the order they were learned.**

**Decoding** (ids → text):

1. Look up each id's bytes and concatenate them.
2. Decode the bytes as UTF-8. A sequence of ids may end in the middle of a multi-byte character, so use `errors="replace"`, which inserts � instead of crashing.

**Encoding** (text → ids):

1. Turn the text into bytes.
2. Find the adjacent pair whose merge was learned **earliest** (lowest merge index) and merge it.
3. Repeat until no learned merge applies.

The full tokenizer:

```python
--8<-- "code/bpe.py:tokenizer"
```

!!! warning "Tokenization is not unique, and that matters"
    - The string `" tokenization"` *could* be represented by many id sequences: all bytes, `" token"+"ization"`, ….
    - The encoder always produces one **canonical** sequence, and the model only ever sees canonical ones during training.
    - If you build token sequences by hand (for example, splitting a prompt in the middle of a word), you can feed the model a non-canonical sequence it has never seen, with odd results.
    - This is why APIs warn against prompts that end with a trailing space: `" "` would normally be merged with the following word, so a prompt ending in a lone space token is out of distribution. [Token healing](https://github.com/guidance-ai/guidance) works around this.

## 10.5 Pre-tokenization: the regex split

**Before BPE runs, a regular expression cuts the text into chunks, and merges may only happen inside a chunk.**

Without it, plain BPE learns tokens like `"dog."`, `"dog!"` and `"dog?"`, wasting vocabulary on combinations of words and punctuation. GPT-2 introduced the regex split. Our tokenizer uses GPT-4's pattern (`cl100k_base`):

```text
'(?i:[sdmt]|ll|ve|re)          contractions: 's 't 'm 'd 'll 've 're (case-insensitive)
|[^\r\n\p{L}\p{N}]?+\p{L}+     a word, optionally preceded by one non-letter (usually a space)
|\p{N}{1,3}                    numbers, in groups of at most 3 digits
| ?[^\s\p{L}\p{N}]++[\r\n]*    punctuation runs (with an optional leading space)
|\s*[\r\n]                     newlines (with preceding whitespace)
|\s+(?!\S)                     whitespace runs, except the last space before a word
|\s+                           any remaining whitespace
```

Applied to a real string:

```text
"Hello world! It's 2024, and I've got 1234567 tokens.\n\n    def f(x):"
→ ['Hello', ' world', '!', ' It', "'s", ' ', '202', '4', ',', ' and', ' I', "'ve", ' got', ' ',
   '123', '456', '7', ' tokens', '.\n\n', '   ', ' def', ' f', '(x', '):']
```

Three things to notice:

- **The space attaches to the start of the next word** (`' world'`), so `"world"` and `" world"` are different tokens.
- **Numbers split into chunks of at most three digits** (`'123'`, `'456'`, `'7'`).
- **Indentation becomes runs of spaces**, which GPT-4 handles far better than GPT-2 (important for code; see the "Code" example in the first figure).

## 10.6 Special tokens and chat templates

**Some tokens never come from ordinary text. They mark structure: where a document ends, or who is speaking.**

- `<|endoftext|>` (id 50256 in GPT-2) separates documents during pretraining.
- Chat models add **role markers**. A **chat template** serializes a whole conversation into one token sequence using them.

For example, in the ChatML style:

```text
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is 2+2?<|im_end|>
<|im_start|>assistant
4<|im_end|>
```

Llama 3 uses `<|start_header_id|>user<|end_header_id|>` … `<|eot_id|>` instead ([Meta's prompt-format page](https://www.llama.com/docs/model-cards-and-prompt-formats/meta-llama-3/)). Switch between the two in the figure, and see where the model takes over:

<div class="fig" data-fig="c10-chat"></div>

What this means in practice:

- The model learns what the roles mean from these tokens in post-training (Ch. 21).
- **Using the wrong template** for an open-weights model is a common, silent cause of bad outputs. Use the tokenizer's `apply_chat_template(...)` from Hugging Face ([docs](https://huggingface.co/docs/transformers/main/en/chat_templating)) instead of building the string yourself.
- **Special tokens are reserved.** A tokenizer should never produce them from user-supplied text, or users could forge role boundaries (a prompt-injection vector, Ch. 27).

## 10.7 Other subword algorithms { .optional }

BPE is not the only way to build a subword vocabulary. The other two you will meet:

| Algorithm | How it chooses the vocabulary | Used by |
|---|---|---|
| **BPE** | grow: merge the most *frequent* pair | GPT-2/3/4, Llama 3 |
| **WordPiece** | grow: merge the pair that most increases likelihood | BERT |
| **Unigram LM** | shrink: start large, prune the least useful tokens | T5, many SentencePiece models |

- **WordPiece** (BERT; [Schuster & Nakajima, 2012](https://research.google/pubs/japanese-and-korean-voice-search/)): like BPE, but chooses the merge that most increases the training data's likelihood under a unigram model, i.e. it scores pairs by $\frac{\text{count}(ab)}{\text{count}(a)\,\text{count}(b)}$ rather than by raw count.
- **Unigram LM** ([Kudo, 2018](https://arxiv.org/abs/1804.10959)): start from a large candidate vocabulary and *prune*.
    - Each token has a probability; a segmentation's probability is the product of its tokens'.
    - Fit the probabilities with EM, then repeatedly drop the tokens whose removal hurts the likelihood least.
    - At encoding time, choose the most probable segmentation with the Viterbi algorithm (dynamic programming). It can also *sample* segmentations, a regularizer for training.
- **SentencePiece** ([Kudo & Richardson, 2018](https://arxiv.org/abs/1808.06226)) is a *library* that runs BPE or Unigram directly on raw Unicode text, with spaces replaced by `▁` so that decoding is lossless, and **byte fallback** for unseen characters. Llama 1–2, Mistral, T5 and Gemma use it.
- OpenAI's [tiktoken](https://github.com/openai/tiktoken) is a fast byte-level BPE *encoder* (no training), used by the GPT models and adopted by Llama 3.

## 10.8 Vocabulary size in real models

**The trend is toward bigger vocabularies, because they make sequences shorter, especially outside English.**

| Model | Tokenizer | Vocabulary size |
|---|---|---|
| GPT-2 / GPT-3 | byte-level BPE | 50,257 |
| Llama 1 / 2, Mistral 7B | SentencePiece BPE | 32,000 |
| GPT-4 (`cl100k_base`) | byte-level BPE (tiktoken) | ≈100,000 |
| Llama 3 | tiktoken-based BPE | 128,256 |
| GPT-4o (`o200k_base`) | byte-level BPE | ≈200,000 |
| Gemma 1 / 2 | SentencePiece | 256,000 |
| Gemma 3 | SentencePiece | ≈262,000 |

Here is the same sentence (Article 1 of the Universal Declaration of Human Rights) in seven languages, counted with three real tokenizers. The left end of each line is the raw UTF-8 byte count:

<div class="fig" data-fig="c10-vocab"></div>

The trade-off:

- **Bigger $V$ ⇒ shorter sequences.** More text fits in the context window, attention is cheaper, and generation needs fewer steps. Llama 3's 128K tokenizer improves English compression from 3.17 to 3.94 characters per token over Llama 2's 32K one, about 20% fewer tokens for the same text ([Meta, 2024](https://arxiv.org/abs/2407.21783)).
- **Bigger $V$ ⇒ bigger embedding and output matrices** ($V\times d$ each) and a costlier softmax. For a small model this is a large share of the parameters: in GPT-2 small, the $50{,}257\times768$ embedding is 38.6M of 124M parameters (31%). Rare tokens also get few training updates.
- Tao et al., [Scaling Laws with Vocabulary](https://arxiv.org/abs/2407.13623) (2024), argue the optimal vocabulary grows with model size, and that many models use vocabularies that are too small.

!!! tip "Rule of thumb for English"
    One token ≈ 4 characters ≈ 0.75 words. In the figure: 170 characters → 33 tokens, about 5 characters per token, since this sentence uses only common words. Code and non-English text use more tokens per word.

## 10.9 Tokenization is the root of many LLM oddities

**Many "the model is dumb" moments are really "the model never saw the letters" moments.** Karpathy's list, each of which you can now explain (all tokens below are real, from `tiktoken`):

| Oddity | What the model actually sees |
|---|---|
| **Spelling and counting letters** ("how many r's in strawberry?") | `" strawberry"` is **one** token in GPT-2, GPT-4 and GPT-4o. Without the space it is `"str"`, `"aw"`, `"berry"` (GPT-4). Knowing a token's spelling is a fact the model must memorize. |
| **Arithmetic** | GPT-2 splits digits inconsistently: `"1999"` is one token, `"1234"` is `"12"`+`"34"`, `"3456"` is `"345"`+`"6"`. GPT-4 groups ≤3 digits left to right; Llama 1–2 split every digit. |
| **Non-English "token tax"** | Article 1 in Hindi is 294 GPT-2 tokens vs 33 in English. A sentence can take several times more tokens than its English translation ([Petrov et al., 2023](https://arxiv.org/abs/2305.15425)): slower, costlier, and less of it fits in the context. |
| **Trailing whitespace** | a prompt ending in `" "` or half a word is non-canonical (§10.4). |
| **Glitch tokens** | `" SolidGoldMagikarp"` is a single GPT-2 token (id 43453), see below. |
| **Code** | GPT-2 spends one token per indentation space; GPT-4 spends one per run. |

**The glitch-token story.** `" SolidGoldMagikarp"` was a Reddit username, frequent in GPT-2's *tokenizer* training data but almost absent from the *model's* training data. Its embedding was barely trained, and prompts containing it produced bizarre behavior ([Rumbelow & Watkins, 2023](https://www.lesswrong.com/posts/aPeJE8bSo6rAFoLqg/solidgoldmagikarp-plus-prompt-generation)). Lesson: train the tokenizer on data like the model's training data. (In GPT-4's `cl100k_base` it is five ordinary tokens.)

!!! llm "Why you are billed per token"
    - Compute per request is roughly proportional to tokens processed (prefill) plus tokens generated (decode). So APIs price by input and output tokens.
    - Output tokens are usually several times more expensive: decode is memory-bound and sequential (Ch. 19).
    - Different model families have different tokenizers, so the same text can be a different number of tokens.
    - Count tokens with the provider's tokenizer or token-counting endpoint, not by dividing characters by four (Ch. 28).

!!! question "Check yourself"
    1. Why are `"world"` and `" world"` different tokens?
    2. A Hindi prompt costs 5× more tokens than its English translation with one tokenizer and 1.6× with another. What changed between the two tokenizers?
    3. Why can't a model just "look at" the letters of `" strawberry"`?

    ??? success "Answers"
        1. The pre-tokenization regex attaches a leading space to the following word, so `" world"` is its own chunk, and BPE learned it as a separate token from the sentence-initial `"world"`.
        2. The vocabulary: the second has many more tokens for Devanagari text. In the figure, Hindi Article 1 is 180 tokens with `cl100k_base` (5.5× English) but 54 with `o200k_base` (1.6×); GPT-2, which mostly falls back to byte fragments, needs 294.
        3. Its input is one id, turned into one embedding vector. The letters are not in the input at all; the model can only know them if training taught it the spelling of that token.

## Key takeaways

- LLMs read **byte-level subword tokens**: frequent strings are single tokens, rare strings decompose, and nothing is out-of-vocabulary.
- UTF-8 maps code points to 1–4 bytes. The base vocabulary is the 256 bytes.
- BPE training repeatedly merges the most frequent adjacent pair. Encoding applies the learned merges in order. Decoding concatenates bytes.
- A pre-tokenization regex stops merges from crossing word, number and punctuation boundaries. Spaces attach to the following word.
- Special tokens and chat templates turn conversations into one sequence. Use the model's own template.
- Bigger vocabularies mean shorter sequences but bigger embedding/output matrices. Many LLM quirks (spelling, arithmetic, language cost) are tokenization effects.

## Exercises

1. Encode `"naïve 🤖"` to UTF-8 by hand. How many bytes is it?
2. Run BPE by hand on `"low lower lowest"` (treat spaces as ordinary characters, no regex) for 3 merges.
3. Why does BPE encoding apply merges in training order instead of greedily merging the most frequent pair in the *new* text?
4. Using `tiktoken` (`pip install tiktoken`), compare the token counts of the same paragraph in English and in another language you know, with `cl100k_base` and `o200k_base`.
5. A model has $d = 4096$. How many parameters do its embedding and (untied) output matrices have with $V = 32{,}000$ and with $V = 128{,}256$?
6. **Code:** train `BPETokenizer` on a few MB of text to a 1,024-token vocabulary. Print the 20 longest tokens. What do they tell you about the training text?

??? success "Solutions"
    1. `n a` → `6E 61`; `ï` (U+00EF) → `C3 AF`; `v e` → `76 65`; space → `20`; `🤖` (U+1F916) → `F0 9F A4 96`. Total: 2+2+2+1+4 = 11 bytes.
    2. Pair counts: `lo` 3, `ow` 3, `we` 2, `er` 1, … The most frequent is `lo` (first seen): merge 1 `l o → lo`. Then `lo w` 3 times: merge 2 `lo w → low`. Now `␣ low` and `low e` both occur twice. Our code breaks ties by first occurrence, so merge 3 is `␣ low → ␣low` (a different implementation might pick `lowe`, which is why tie-breaking must be fixed for reproducibility).
    3. The model was trained on sequences produced by the training-time merge order. Encoding must give the same segmentation for the same string regardless of the surrounding text, or the model will see unfamiliar token sequences.
    4. Typically English is the cheapest, and the gap is smaller with `o200k_base`, whose larger vocabulary covers more non-English text.
    5. Each matrix is $V\times d$: $32{,}000\times4096\approx131$M, or $128{,}256\times4096\approx525$M; double for embedding plus output. For an 8B model, that's about 13% of all parameters.
    6. Long tokens are frequent strings in the training text: common words, names, code keywords, repeated boilerplate.

## Go deeper

!!! deeper "Optional: for the curious"
    - Andrej Karpathy, [minbpe](https://github.com/karpathy/minbpe): the reference implementation with exercises, including training a GPT-4-compatible tokenizer.
    - Hugging Face, [LLM course, Chapter 6](https://huggingface.co/learn/llm-course/chapter6/1): BPE, WordPiece and Unigram side by side, with the `tokenizers` library.
    - D. Jurafsky & J. H. Martin, [*Speech and Language Processing*](https://web.stanford.edu/~jurafsky/slp3/), Ch. 2: words, Unicode and subword tokenization in a textbook setting.
    - Google, [SentencePiece](https://github.com/google/sentencepiece): the library behind Llama 1–2, T5 and Gemma tokenizers, with its design notes.

## References

- R. Sennrich, B. Haddow, A. Birch, [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) (ACL 2016).
- A. Radford et al., [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2, 2019), §2.2.
- T. Kudo, [Subword Regularization](https://arxiv.org/abs/1804.10959) (ACL 2018); T. Kudo & J. Richardson, [SentencePiece](https://arxiv.org/abs/1808.06226) (EMNLP 2018).
- A. Karpathy, [minbpe](https://github.com/karpathy/minbpe).
- OpenAI, [tiktoken](https://github.com/openai/tiktoken).
- Llama Team, Meta, [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (2024), the tokenizer paragraph.
- Gemma Team, Google, [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786) (2025), the tokenizer paragraph.
- A. Petrov et al., [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425) (NeurIPS 2023).
- C. Tao et al., [Scaling Laws with Vocabulary](https://arxiv.org/abs/2407.13623) (NeurIPS 2024).
