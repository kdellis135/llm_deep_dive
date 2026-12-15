---
seo_title: "Embeddings & RAG: Retrieval-Augmented Generation"
description: "How RAG works: contrastive embedding training, BM25, dense retrieval with HNSW and IVF, hybrid search with reciprocal rank fusion, reranking, chunking, and evaluating retrieval."
level: core
time: "75 min"
---

# 26. Embeddings & RAG

!!! abstract "In this chapter"
    **You'll learn**

    - why retrieval-augmented generation (RAG) is the standard way to give an LLM private, current or citable knowledge;
    - how an embedding model turns text into vectors, and how dense retrieval finds the closest ones quickly (HNSW, IVF, product quantization);
    - how BM25 scores exact word matches, one term at a time;
    - how to combine retrievers with reciprocal rank fusion, then rerank the best candidates;
    - how to chunk documents and generate grounded answers with citations;
    - how to measure retrieval (recall@k, MRR, nDCG) separately from generation (faithfulness);
    - optionally, how embedding models are trained with the contrastive InfoNCE loss.

    **Why it matters:** most business uses of LLMs need knowledge the model doesn't have: documentation, tickets, contracts, code, policies. RAG provides it without retraining, with sources you can cite and update the same day.

!!! prereq "Before you start"
    - [M2.5 · Cosine similarity](../essentials/vectors.md#m25-cosine-similarity): comparing two vectors by their angle; for unit vectors it's just the dot product.
    - [ML7.5 · Embeddings](../ml/unsupervised.md#ml75-embeddings-learned-coordinates): an embedding is a learned vector whose geometry encodes meaning.
    - [§13.7 · Encoders](../transformer/block.md#137-encoders-decoders-and-why-decoder-only-won): what an encoder model is, since most embedding models are one.
    - [ML5.3 · Precision and recall](../ml/evaluation.md#ml53-precision-recall-and-f1): the two ways a search can fail, used in §26.8.
    - [Ch. 25 · Prompt & context engineering](prompting.md): where documents go in a long prompt (§25.3) and why the context is a budget (§25.4).
    - For the optional InfoNCE section only: [M8.3 · Cross-entropy](../essentials/information.md#m83-cross-entropy-the-llm-training-loss).

!!! watch "Watch & read"
    Douwe Kiela, one of the authors of the original RAG paper, on *Retrieval Augmented Language Models* (Stanford CS25, 2023, 79 min): a tour of why and how language models retrieve.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/mE7IDf2SmJg" allowfullscreen loading="lazy"></iframe></div>

    More:

    - **MIT lectures:** 15.773 [LLMs and RAG](https://www.youtube.com/watch?v=KGDe1QvfKJ8), a lecture-level introduction · 6.7960 [L12 Similarity-based representation learning](https://www.youtube.com/watch?v=yUh1fEGGdl4), the contrastive learning behind embedding models.
    - Anthropic, [Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) (2024): a practical study of what improves retrieval, with measured numbers.
    - P. Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) (2020), the paper that named RAG; C. Manning, P. Raghavan, H. Schütze, [*Introduction to Information Retrieval*](https://nlp.stanford.edu/IR-book/) (free online), the classic textbook; S. Robertson & H. Zaragoza, [The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf) (2009).

---

## 26.1 Why retrieve?

**An LLM knows what it saw in training and nothing more. RAG hands it the relevant pages at question time.**

The knowledge stored in a model's weights (its *parametric* knowledge) has three problems:

| Problem | Example |
|---|---|
| **Frozen** at training time | it doesn't know your pricing changed last week |
| **Incomplete** for niche or private topics | it has never seen your internal wiki |
| **Unattributable** | it can't tell you where a fact came from, and it may confidently invent one |

**RAG** retrieves relevant passages at query time and puts them in the context, so the model answers from evidence. It has two phases: indexing, done once offline, and retrieval plus generation, done for every question.

```mermaid
flowchart LR
  subgraph Offline["Indexing (offline)"]
    D[Documents] --> C[Chunk] --> E[Embed + index BM25] --> I[(Index)]
  end
  subgraph Online["Query time"]
    Q[User question] --> R[Retrieve top-k: dense + BM25] --> F[Fuse + rerank] --> G["LLM: answer from sources, with citations"]
  end
  I --> R
```

!!! example "One question, end to end"
    A customer asks: *"How long do EU refunds take?"*

    1. **Retrieve.** Search the help-center index and get the 5 most relevant chunks. One of them says *"Refunds go back to the original payment method and usually arrive within 5 to 10 business days."*
    2. **Generate.** Send the 5 chunks, each with an id, followed by the question, to the LLM with the instruction "answer only from these sources and cite them".
    3. **Answer.** *"Usually within 5 to 10 business days, back to the original payment method [chunk 12]."* If no chunk had covered it, the model would say so instead of guessing.

Compared with fine-tuning a model on your documents (§23.1):

| | RAG | Fine-tuning for knowledge |
|---|---|---|
| Update a fact | re-index the document | train again |
| Cite the source | yes, the chunk id | no |
| Per-user access control | filter what each user can retrieve | no: every user gets the same weights |
| Say "not in the sources" | yes | hard: the model can't tell what it learned from where |

## 26.2 Embedding models

**An embedding model turns a text into a point in space, placed so that texts with similar meaning point in similar directions.**

Retrieval then becomes geometry: embed the question, and fetch the documents whose vectors point closest to it.

!!! example "Worked example: three documents, one query"
    Pretend embeddings have only 3 dimensions, which happen to mean *billing*, *account* and *outage* (real ones have hundreds, and their dimensions have no names).

    | Text | Vector | Cosine with the query |
    |---|---|---|
    | Query: "Can I get my money back?" | $(0.9,\ 0.1,\ 0.0)$ | |
    | Refund policy | $(0.8,\ 0.0,\ 0.1)$ | $\frac{0.72}{0.906\times0.806} = 0.986$ |
    | Reset two-factor auth | $(0.1,\ 0.9,\ 0.0)$ | $\frac{0.18}{0.906\times0.906} = 0.220$ |
    | 502 errors | $(0.0,\ 0.1,\ 0.9)$ | $\frac{0.01}{0.906\times0.906} = 0.012$ |

    The refund policy points almost exactly the same way as the query, so it's retrieved first. No word is shared between "money back" and "refund policy": the match is on meaning.

Formally, an **embedding model** maps a text $t$ to a vector $\mathbf{e}(t)\in\R^d$, where $d$ is typically 384–4096, such that semantically similar texts have high cosine similarity.

- Most are Transformer **encoders** (§13.7) or LLMs. They produce one vector per token, then **pool** them into one vector (the mean, or the last token's vector) and normalize it to length 1.
- Using the same encoder for queries and documents is a **bi-encoder**. Each document's vector doesn't depend on the query, so documents can be embedded once, offline.

Drag the query around and watch which documents fall inside the retrieval cone:

<div class="fig" data-fig="c26-embedding-map"></div>

Three practical notes:

- **Matryoshka** training ([Kusupati et al., 2022](https://arxiv.org/abs/2205.13147)) makes prefixes of the embedding (the first 256 of 1024 dimensions, say) usable on their own, trading accuracy for storage.
- **Instruction prefixes.** Many models expect inputs marked as "query: …" or "passage: …". Read the model card.
- **Choosing a model.** Compare models on the [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard), but always validate on *your* data, because leaderboard rankings transfer imperfectly across domains.

### Contrastive training: the InfoNCE loss { .optional }

**An embedding model learns from pairs: a question and the passage that answers it. Training pulls each pair together and pushes everything else apart.**

The training data is pairs $(q_i, d_i^+)$ of a query and a relevant passage: question–answer pairs, title–body, anchor text–page, or synthetic queries written by an LLM.

Take a batch of $B$ such pairs. For query $q_1$, ask: *which of the $B$ passages in this batch is mine?* That's a $B$-way classification, and the classifier's "logits" are similarities. This is the **InfoNCE** loss:

$$
\mathcal{L} = -\frac1B\sum_{i=1}^B\log\frac{\exp(s(q_i,d_i^+)/\tau)}{\sum_{j=1}^B\exp(s(q_i,d_j^+)/\tau)},
$$

where:

- $s(q,d) = \mathbf{e}(q)^\top\mathbf{e}(d)$ is the similarity of two unit vectors (their cosine);
- the fraction is a softmax over the $B$ passages, so it's the probability the model gives to the right passage $d_i^+$;
- $\tau$ is a temperature (§18.3), typically 0.01–0.05; a small $\tau$ sharpens the softmax.

The other $B-1$ passages in the batch serve as **in-batch negatives**, for free. That's why embedding models are trained with very large batches. **Hard negatives** (passages that look relevant but aren't, mined with BM25 or an earlier model) are added to sharpen the distinctions.

!!! example "Worked example: easy and hard negatives"
    One query, three passages in the batch, $\tau = 0.1$ (larger than usual, so the numbers are readable).

    | Similarities $s$ (right passage first) | Softmax probabilities | Loss $-\log p_1$ |
    |---|---|---|
    | $(0.82,\ 0.31,\ 0.25)$: easy negatives | $(0.991,\ 0.006,\ 0.003)$ | $0.009$ |
    | $(0.82,\ 0.78,\ 0.25)$: one hard negative | $(0.598,\ 0.400,\ 0.002)$ | $0.515$ |

    Easy negatives teach almost nothing: the loss is already near zero. The hard negative produces a large loss, and so a large gradient: it's where the model learns fine distinctions.

It's exactly softmax cross-entropy (Thm 4.9) over similarity logits, with gradient $\mathbf{p}-\mathbf{y}$ (Thm 2.8): pull the positive pair together, push the negatives apart in proportion to how confusable they are. In PyTorch it is two lines:

```python
# q, d: (B, dim) unit-normalized embeddings of B queries and their B passages
logits = q @ d.T / tau                               # (B, B): query i vs every passage
loss = F.cross_entropy(logits, torch.arange(B))      # the right passage for query i is passage i
```

!!! theorem "Fact 26.1 (InfoNCE bounds mutual information)"
    For the InfoNCE loss over $N$ candidates (one positive), $I(Q;D)\ge\log N-\mathcal{L}$ ([van den Oord et al., 2018](https://arxiv.org/abs/1807.03748)). Minimizing the loss maximizes a lower bound on the mutual information (§4.8) between the query and its relevant document, which is why larger batches (larger $N$) allow tighter bounds and better embeddings.

!!! question "Check yourself"
    1. Two documents have cosine 0.95 and 0.30 with the query. Which is retrieved first? Does it matter if the query vector is twice as long?
    2. Why can a bi-encoder embed all the documents once, before any question arrives?
    3. (InfoNCE) In the worked example, why does the hard negative produce a much larger loss than the easy ones?

    ??? success "Answers"
        1. The 0.95 document. Length doesn't matter: cosine only measures direction, which is why you can drag the query in the figure further out without changing the ranking.
        2. A bi-encoder embeds each text on its own, so a document's vector never depends on the query.
        3. Its similarity (0.78) is close to the positive's (0.82), so the softmax gives it a large share of the probability (0.400) and the right passage only 0.598. The loss $-\log 0.598 = 0.515$ is large, and so is the push to separate them.

## 26.3 Lexical retrieval: BM25

**Dense embeddings capture meaning but can miss exact terms: product codes, error messages, names, rare jargon. Lexical retrieval matches the words themselves.**

A user who pastes the error `ERR_SSL_PROTOCOL_ERROR` wants the page that contains exactly that string. An embedding may place the question near every page about "connection errors". **BM25** is the standard lexical scorer. Its idea in one sentence: a document's score is a sum over the query's words, and each word contributes *(how rare the word is) × (how often it appears in this document, with diminishing returns, adjusted for the document's length)*.

For query terms $t\in Q$ and a document $D$:

$$
\operatorname{BM25}(D,Q) = \sum_{t\in Q}\operatorname{IDF}(t)\cdot\frac{f(t,D)\,(k_1+1)}{f(t,D)+k_1\big(1-b+b\frac{|D|}{\text{avgdl}}\big)},\qquad \operatorname{IDF}(t) = \ln\Big(1+\frac{N-n_t+0.5}{n_t+0.5}\Big).
$$

where $f(t,D)$ is how many times $t$ appears in $D$, $|D|$ is the document's length in words, avgdl is the average document length, $N$ is the number of documents, and $n_t$ is the number of documents that contain $t$. Each piece has a job:

- **IDF**: rare terms (small $n_t$) are more informative. It's essentially $\log\frac{1}{p(t)}$, the information content of the term (§4.1).
- **Term-frequency saturation**: the second factor grows with the term count $f$, but approaches $k_1+1$ as $f\to\infty$. The 10th occurrence of a word adds much less than the 1st. With $k_1\approx1.2$–2, a few mentions get most of the credit.
- **Length normalization** ($b\approx0.75$): long documents contain more term occurrences by chance, so their counts are discounted relative to the average document length.

!!! example "Worked example: 1,000 documents, $k_1 = 1.5$, $b = 0.75$"
    **IDF.** A term in 1 document scores $\ln(1 + 999.5/1.5) = 6.50$. A term in 20 documents scores $3.89$. A term in 990 documents (like "the") scores $0.01$: it barely counts.

    **Term frequency**, in a document of average length:

    | Mentions $f$ | 1 | 2 | 3 | 5 | 10 | $\infty$ |
    |---|---|---|---|---|---|---|
    | Factor | 1.00 | 1.43 | 1.67 | 1.92 | 2.17 | 2.50 |

    **Length.** One mention scores 1.29 in a document half the average length, 1.00 in an average one, and 0.69 in one twice as long.

    So a term found in 20 documents, mentioned 3 times in an average-length document, adds $3.89\times1.67 = 6.48$ to that document's score.

<div class="fig" data-fig="c26-bm25"></div>

```python
--8<-- "code/rag.py:bm25"
```

## 26.4 Dense retrieval and vector indexes

**With unit-normalized embeddings, cosine similarity is a dot product, and retrieval is a matrix–vector product followed by top-k.**

If `doc_vecs` has shape $(N, d)$ (one row per chunk) and `query_vec` has shape $(d,)$, then `doc_vecs @ query_vec` has shape $(N,)$: one similarity per chunk.

```python
--8<-- "code/rag.py:dense"
```

(The `embed` function here is a toy hashing embedding so the tests run offline. Swap in a real embedding model.)

**Exact search** costs $O(Nd)$ per query: for a million chunks of dimension 1024, about $10^9$ multiply–adds. That's fine for up to a few million vectors on a GPU, or a few hundred thousand on a CPU. Beyond that, **approximate nearest neighbor (ANN)** indexes trade a little recall for orders-of-magnitude speed:

| Index | How it works | Trade-off |
|---|---|---|
| **HNSW** ([Malkov & Yashunin, 2016](https://arxiv.org/abs/1603.09320)) | a multi-layer proximity graph. Search greedily walks toward the query from a sparse top layer down to dense lower layers, visiting roughly $O(\log N)$ nodes. | high recall, but memory-heavy. The default in most vector databases. |
| **IVF** (inverted file) | cluster the vectors with k-means; at query time, search only the few clusters closest to the query | fast; recall depends on how many clusters you search |
| **Product quantization (PQ)** ([Jégou et al., 2011](https://ieeexplore.ieee.org/document/5432202)) | split each vector into $m$ sub-vectors, quantize each to one of 256 learned centroids (1 byte), and compute approximate distances from lookup tables | a 1024-dimensional fp32 vector (4 KB) becomes, say, 64 bytes: 64× smaller, distances approximate |

Libraries and databases: [FAISS](https://github.com/facebookresearch/faiss), pgvector (Postgres), and dedicated vector databases. Most support **metadata filters** (tenant, date, permissions), which matter as much as the vector search.

## 26.5 Hybrid search, fusion and reranking

**Dense and lexical retrievers fail differently, so combining them is a reliable win.**

Their scores are on different scales (a BM25 score of 6.48, a cosine of 0.83), so adding them makes no sense. Fuse **ranks** instead of scores, with **reciprocal rank fusion** ([Cormack et al., 2009](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)):

$$
\operatorname{RRF}(d) = \sum_{\text{rankers }r}\frac{1}{k+\operatorname{rank}_r(d)},\qquad k = 60.
$$

Each ranker gives document $d$ a rank (1 = best); a document missing from a ranker's list gets nothing from it. The constant $k$ keeps the top few ranks from dominating.

!!! example "Worked example: fusing two lists"
    BM25 returns $[D3, D1, D7]$ and dense search returns $[D1, D9, D3]$.

    | Document | From BM25 | From dense | RRF score |
    |---|---|---|---|
    | D1 | $1/62$ (rank 2) | $1/61$ (rank 1) | **0.03252** |
    | D3 | $1/61$ (rank 1) | $1/63$ (rank 3) | **0.03227** |
    | D9 | – | $1/62$ (rank 2) | 0.01613 |
    | D7 | $1/63$ (rank 3) | – | 0.01587 |

    The fused order is D1, D3, D9, D7: documents that both retrievers like rise to the top.

```python
--8<-- "code/rag.py:rrf"
```

**Reranking.** Bi-encoders embed queries and documents separately, so they can't model fine-grained interactions between them. A **cross-encoder reranker** reads the query and a candidate passage *together* and outputs a relevance score:

| | Bi-encoder (retriever) | Cross-encoder (reranker) |
|---|---|---|
| Reads | the query and each document separately | the query and one document together |
| Cost | documents embedded once; a query is one embedding plus a search | one full model pass per (query, candidate) pair |
| Accuracy | good | much better |
| Run it on | the whole corpus | the top 50–200 candidates from the first stage |

An LLM can also act as a reranker.

**Contextual retrieval.** Chunks lose their context: "Revenue grew 3% over the previous quarter" doesn't say which company or quarter. Anthropic's [contextual retrieval](https://www.anthropic.com/news/contextual-retrieval) prepends to each chunk a short LLM-written explanation of where it sits in its document (for example, "This chunk is from ACME's Q2 2023 filing…") before embedding and indexing it.

- In their experiments, contextual embeddings cut failed retrievals (top-20) by 35%; adding contextual BM25 brought it to 49%; adding reranking, 67%.
- Prompt caching (Ch. 28) makes generating the contexts cheap, since the whole document is the shared prefix for all of its chunks.

!!! question "Check yourself"
    1. A user searches for `ERR_SSL_PROTOCOL_ERROR in Chrome`. Which retriever is more likely to find the right page, and why?
    2. In BM25, a word appears in 990 of 1,000 documents. How much does it contribute to any document's score?
    3. Why does RRF fuse ranks instead of adding the BM25 score and the cosine?

    ??? success "Answers"
        1. BM25: the exact, rare token is a strong lexical match with a high IDF. A dense retriever may rank generic pages about connection errors just as high. A hybrid gets both.
        2. Almost nothing: its IDF is $\ln(1 + 10.5/990.5) = 0.01$.
        3. The two scores are on unrelated scales (BM25 is unbounded, cosine is in $[-1, 1]$), so their sum would be dominated by whichever is larger. Ranks are comparable across retrievers.

## 26.6 Chunking

**Chunks must be small enough to be specific (and for many to fit in the context), large enough to carry meaning, and must not cut a fact in half.**

The simplest chunker slides a fixed-size window over the words, with some overlap between neighbouring windows:

```python
--8<-- "code/rag.py:chunk"
```

Try it on a help-center page. The highlighted sentence is the fact a user will ask about:

<div class="fig" data-fig="c26-chunking"></div>

Guidelines:

- **Size**: a few hundred tokens is a common starting point. Tune it on your evaluation set.
- **Overlap** (10–20%) so facts that straddle a boundary appear whole in at least one chunk (the tests check that chunks cover every word).
- **Respect structure**: split on headings, paragraphs, functions (for code), table rows, rather than raw character counts. Keep the heading path with each chunk ("Billing › Refunds › EU customers").
- **Small-to-big**: retrieve with small chunks for precision, then pass the surrounding section (the "parent") to the LLM for context.
- **Metadata**: source, URL, date, author, access permissions, for filtering and citation.

## 26.7 Generating grounded answers

**Put the retrieved chunks in the prompt with identifiers, put the question last (§25.3), and tell the model to use only the sources, cite them, and say when the answer isn't there.**

The Claude API has a built-in **citations** feature: pass documents as `document` blocks with citations enabled, and the response's text blocks carry structured citations pointing to the exact cited passages (§28.9).

```python
import anthropic
from rag import BM25, chunk_text, embed, dense_search, reciprocal_rank_fusion

client = anthropic.Anthropic()

def answer(question, chunks, k=5):
    bm = BM25(chunks)
    lexical = list(bm.scores(question).argsort()[::-1][:20])
    dense, _ = dense_search(embed([question])[0], embed(chunks), k=20)
    top = reciprocal_rank_fusion([lexical, list(dense)])[:k]

    docs = [{"type": "document",
             "source": {"type": "text", "media_type": "text/plain", "data": chunks[i]},
             "title": f"chunk {i}",
             "citations": {"enabled": True}} for i in top]
    response = client.messages.create(
        model="claude-opus-5-5",
        max_tokens=4096,
        system="Answer using only the provided documents. If they don't contain the answer, say so.",
        messages=[{"role": "user", "content": docs + [{"type": "text", "text": question}]}],
    )
    for block in response.content:
        if block.type == "text":
            print(block.text, [c.cited_text for c in (block.citations or [])])
```

**Common failure modes**, and where each one comes from:

| Symptom | Where it broke | What to do |
|---|---|---|
| The right chunk wasn't retrieved | retrieval | measure recall (§26.8); try hybrid search, reranking, better chunks |
| It was retrieved but ignored or misread | generation | measure faithfulness; improve the prompt, put the question last |
| The question needs information spread across many chunks | the retrieval design | agentic retrieval or larger contexts (§26.9) |
| The sources conflict or are stale | the corpus | add dates; tell the model how to resolve conflicts |

## 26.8 Evaluating RAG

**Evaluate retrieval and generation separately, so you know which to fix.**

Build a gold set of questions with their relevant passages: sample real user questions, and have domain experts label them (or bootstrap with an LLM and verify).

**Retrieval metrics.** Picture one query, *"How long do EU refunds take?"*, and its ranked results $d_1, d_2, \dots$ (best first). Three documents are relevant: the retriever placed them at ranks 1 and 4, and missed the third entirely. Let $R$ be the set of relevant documents (here $|R| = 3$). Then:

$$
\text{Recall@}k = \frac{|R\cap\{d_1..d_k\}|}{|R|},\qquad \text{Precision@}k = \frac{|R\cap\{d_1..d_k\}|}{k},
$$

$$
\text{MRR} = \frac{1}{|\mathcal{Q}|}\sum_{q\in\mathcal{Q}}\frac{1}{\operatorname{rank}_q(\text{first relevant})},
$$

$$
\text{nDCG@}k = \frac{\text{DCG@}k}{\text{IDCG@}k},\qquad \text{DCG@}k = \sum_{i=1}^k\frac{2^{\text{rel}_i}-1}{\log_2(i+1)},
$$

where:

- recall@k asks *how much of what matters did we find in the top $k$?*; precision@k asks *how much of the top $k$ matters?*;
- the **reciprocal rank** $1/\operatorname{rank}$ rewards putting the first relevant result high; MRR averages it over the set of queries $\mathcal{Q}$;
- $\text{rel}_i$ is the relevance of the result at rank $i$ (with binary relevance, $2^{\text{rel}_i}-1$ is 1 for relevant, 0 otherwise); the $\log_2(i+1)$ discount makes lower ranks count less;
- IDCG is the DCG of the ideal ordering, so nDCG is between 0 and 1.

!!! example "Worked example: relevant at ranks 1 and 4, one missed, $k = 5$"
    - **Recall@5** $= 2/3 = 0.667$, and **precision@5** $= 2/5 = 0.4$.
    - **Reciprocal rank** $= 1/1 = 1$. Over three queries with reciprocal ranks $1$, $1/3$ and $1/2$, MRR $= 0.611$.
    - **DCG@5** $= \frac{1}{\log_2 2}+\frac{1}{\log_2 5} = 1 + 0.431 = 1.431$. The ideal list has all 3 relevant documents at ranks 1–3: **IDCG@5** $= 1 + 0.631 + 0.5 = 2.131$. So **nDCG@5** $= 1.431/2.131 = 0.671$.

Click results to change which ones are relevant, and move the cut-off:

<div class="fig" data-fig="c26-metrics"></div>

Recall@k is usually the most important number for RAG: if the answer isn't in the top $k$, the generator can't use it.

**Generation metrics:**

- *faithfulness*: is every claim supported by the retrieved sources?
- *answer relevance*: does it answer the question?
- *correctness* against a reference answer;
- *citation accuracy*: do the citations point to passages that support the claims?

These are usually scored by an LLM judge with a rubric, calibrated against human labels (Ch. 29). Frameworks such as RAGAS package these metrics.

!!! question "Check yourself"
    1. Your RAG assistant gives wrong answers, yet recall@5 on your gold set is 0.95. Where is the problem most likely?
    2. In the worked example, the relevant document at rank 4 moves up to rank 2. Which of recall@5, reciprocal rank and nDCG@5 change?

    ??? success "Answers"
        1. In generation: the right chunks are retrieved but ignored, misread or contradicted by other chunks. Measure faithfulness and read the failing answers next to their chunks.
        2. Only nDCG@5: it rises to $(1 + 1/\log_2 3)/2.131 = 1.631/2.131 = 0.765$. Recall@5 is still 2/3, and the reciprocal rank is still 1 (rank 1 was already relevant).

## 26.9 Beyond basic RAG

**When one retrieve-then-answer pass isn't enough:**

- **Query rewriting**: rewrite conversational follow-ups ("what about for EU customers?") into standalone queries, or expand them into several queries.
- **HyDE** ([Gao et al., 2022](https://arxiv.org/abs/2212.10496)): have the LLM write a hypothetical answer and embed *that* for search, since answers look more like documents than questions do.
- **Agentic retrieval**: give the model search as a **tool** (Ch. 27) and let it decide what to search, read results, refine and search again. Multi-hop questions ("which of our customers in Germany use the feature that was deprecated in v3?") need this. It's how modern research assistants and coding agents work: grep and file reads are retrieval tools too.
- **GraphRAG** ([Edge et al., 2024](https://arxiv.org/abs/2404.16130)): build an entity–relation graph and community summaries from the corpus, for questions about the corpus as a whole ("what are the main themes?").
- **Long context vs RAG**: with 1M-token windows, small corpora can simply be put in the context (with prompt caching to make repeated queries cheap). RAG still wins when the corpus is large, changes often, needs per-user access control, or when latency and cost per query matter. Many systems combine them: retrieve generously, then let a long-context model read everything retrieved.

!!! key "Key idea"
    **Retrieval quality caps answer quality.** Measure recall first; a better prompt can't use a chunk that was never retrieved.

## Key takeaways

- RAG = retrieve relevant passages at query time and answer from them with citations. It's the default way to give LLMs private or current knowledge.
- Embeddings place texts so that similar meanings point in similar directions; dense retrieval is a dot product and a top-k. Embedding models are trained with InfoNCE: softmax cross-entropy over similarities with in-batch and hard negatives, a lower bound on mutual information.
- BM25 = IDF × saturating term frequency × length normalization. It catches exact terms that dense search misses.
- ANN indexes (HNSW, IVF, PQ) make dense search scale. Hybrid retrieval + RRF + a cross-encoder reranker is a strong default. Contextual retrieval adds document context to each chunk.
- Chunk by structure with overlap and metadata. Evaluate retrieval (recall@k, MRR, nDCG) separately from generation (faithfulness, correctness).
- For multi-hop questions, make retrieval a tool an agent can use iteratively.

## Exercises

1. Show that for unit vectors, ranking by cosine similarity, by dot product, and by Euclidean distance give the same order.
2. In the BM25 formula, show that the term-frequency factor is increasing in $f$ and bounded by $k_1+1$. What do $b = 0$ and $b = 1$ mean?
3. Compute RRF scores ($k = 60$) for documents A, B, C with rankings [A, B, C] from BM25 and [C, A, B] from dense search.
4. A query has 2 relevant documents, retrieved at ranks 3 and 7. Compute recall@5, recall@10, the reciprocal rank, and nDCG@10 with binary relevance.
5. Why does InfoNCE with in-batch negatives make large batches important? What happens with batch size 2?
6. **Code:** build a RAG system over this site's Markdown files using `rag.py` and the Claude API. Write 20 questions with known answers and measure recall@5 for BM25, dense, and hybrid retrieval.

??? success "Solutions"
    1. $\lVert\mathbf{a}-\mathbf{b}\rVert^2 = 2-2\mathbf{a}^\top\mathbf{b}$ for unit vectors, a decreasing function of the dot product, which equals the cosine.
    2. $\frac{d}{df}\frac{f(k_1+1)}{f+K} = \frac{(k_1+1)K}{(f+K)^2}>0$ with $K = k_1(1-b+b|D|/\text{avgdl})>0$, and the limit as $f\to\infty$ is $k_1+1$. $b = 0$: no length normalization; $b = 1$: full normalization by relative length.
    3. A: $\frac1{61}+\frac1{62}\approx0.03252$; B: $\frac1{62}+\frac1{63}\approx0.03200$; C: $\frac1{63}+\frac1{61}\approx0.03227$. Order: A, C, B.
    4. Recall@5 = 0.5; recall@10 = 1.0; RR = 1/3. DCG = $\frac{1}{\log_24}+\frac1{\log_28} = 0.5+0.333 = 0.833$; IDCG = $1+\frac1{\log_23} = 1.631$; nDCG ≈ 0.511.
    5. Each query sees $B-1$ negatives. With $B = 2$, it only has to beat one random passage, which is too easy to learn fine distinctions, and the MI bound $\log N$ is only $\log2$.
    6. Typically hybrid ≥ max(BM25, dense), with BM25 strong on queries with exact technical terms.

## Go deeper

!!! deeper "Optional: for the curious"
    - The geometry behind §26.2: [§1.2 Cosine similarity](../math/linear-algebra.md#cosine-similarity) and why high-dimensional vectors are nearly orthogonal, [§1.12](../math/linear-algebra.md#112-high-dimensional-geometry-why-everything-is-nearly-orthogonal) (Math Reference).
    - The information theory behind InfoNCE and IDF: [§4.1 Information content](../math/information-theory.md#41-information-content-why-log-p) and [§4.8 Mutual information](../math/information-theory.md#48-mutual-information).
    - C. Manning, P. Raghavan, H. Schütze, [*Introduction to Information Retrieval*](https://nlp.stanford.edu/IR-book/), chapters 6 (term weighting) and 8 (evaluation): the textbook treatment of BM25's ancestors and of ranking metrics.
    - V. Karpukhin et al., [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906): the paper that made bi-encoders with in-batch negatives the standard for open-domain QA.
    - J. Johnson, M. Douze, H. Jégou, [Billion-scale similarity search with GPUs](https://arxiv.org/abs/1702.08734): how FAISS makes IVF and product quantization fast.

## References

- P. Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) (NeurIPS 2020).
- V. Karpukhin et al., [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906) (EMNLP 2020).
- A. van den Oord, Y. Li, O. Vinyals, [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748) (2018).
- S. Robertson & H. Zaragoza, The Probabilistic Relevance Framework: BM25 and Beyond, *Foundations and Trends in IR* 3(4) (2009).
- Y. Malkov & D. Yashunin, [Efficient and robust approximate nearest neighbor search using HNSW graphs](https://arxiv.org/abs/1603.09320) (2016); J. Johnson, M. Douze, H. Jégou, [Billion-scale similarity search with GPUs (FAISS)](https://arxiv.org/abs/1702.08734) (2017).
- G. Cormack, C. Clarke, S. Büttcher, Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods (SIGIR 2009).
- Anthropic, [Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) (2024).
- N. Muennighoff et al., [MTEB: Massive Text Embedding Benchmark](https://arxiv.org/abs/2210.07316) (EACL 2023).
