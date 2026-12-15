---
seo_title: "Building with Claude: The Claude API in Practice"
description: "The Claude Messages API from first request to production: model choice, streaming, thinking and effort, tool use, structured outputs, prompt caching, citations, batches and cost."
level: core
time: "60 min"
---

# 28. Building with Claude

!!! abstract "In this chapter"
    **You'll learn**

    - how to choose a Claude model, and why you judge cost per completed task rather than per request;
    - the Messages API: requests, content blocks, stop reasons, system prompts and multi-turn conversations;
    - streaming, and adaptive thinking with its effort dial;
    - tool use (client and server tools, strict schemas, the tool runner) and structured outputs;
    - prompt caching: why it's prefix KV reuse, what it costs, and how to lay out prompts for it;
    - documents and citations, batches, token counting, long context, refusals, errors and retries;
    - how to estimate the cost of a product, and which option to pick for building an agent.

    **Why it matters:** this chapter connects the theory of Parts III–VI to the API you'd use to build products. Each feature maps to something you now understand from first principles: caching is prefix KV reuse (§19.4), effort is test-time compute (§22.7), structured outputs are constrained decoding (§18.7).

!!! prereq "Before you start"
    - [Ch. 10 · Tokenization](../transformer/tokenization.md): tokens are the unit of every price and every limit in this chapter.
    - [§18.7 · Constrained decoding](../inference/decoding.md#187-constrained-decoding-and-structured-output): how a schema can be enforced token by token, the mechanism behind §28.7.
    - [§19.1 · Prefill and decode](../inference/efficient.md#191-prefill-and-decode-are-different-workloads): why input tokens are cheap, output tokens are expensive, and what sets the time to first token.
    - [§19.4 · Prefix caching](../inference/efficient.md#194-batching-and-memory-management): reusing the KV cache of a shared prefix, which is what prompt caching sells you.
    - [§22.2 · Test-time compute](../frontier/reasoning.md#222-test-time-compute): thinking longer buys accuracy, and effort is the dial.
    - [Ch. 25 · Prompt & context engineering](prompting.md) and [§27.2 · The agent loop](agents.md#272-the-agent-loop): what goes into a prompt, and the tool-use loop the API implements.

!!! watch "Watch & read"
    Katelyn Lesse (Anthropic), *Evolving Claude APIs for Agents* (AI Engineer, 13 min): how the API's features fit together for agent builders.

    <div class="video"><iframe src="https://www.youtube-nocookie.com/embed/aqW68Is_Kj4" allowfullscreen loading="lazy"></iframe></div>

    More:

    - Anthropic Academy, [Building with the Claude API](https://anthropic.skilljar.com/claude-with-the-anthropic-api): a free hands-on course that covers this chapter's features in depth.
    - Anthropic, [Claude API documentation](https://platform.claude.com/docs): start with the quickstart, then the pages on [prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) and tool use.
    - Anthropic, [Claude Cookbooks](https://github.com/anthropics/claude-cookbooks): runnable notebooks for RAG, tool use, caching and more.

!!! warning "APIs change fast"
    Model names, prices and parameters below were checked against Anthropic's documentation in December 2026. Always check the current [Claude API documentation](https://platform.claude.com/docs) and [pricing](https://platform.claude.com/docs/en/about-claude/pricing) before building. The `GET /v1/models` endpoint reports each model's context window and capabilities live.

---

## 28.1 Choosing a model

Claude comes in tiers that trade capability against price and speed. All four current models read up to 1M tokens of context and write up to 128K tokens per response.

| Model | API ID | Input / output ($ per M tokens) | Use for |
|---|---|---|---|
| Claude Fable 5.2 | `claude-fable-5-2` | 8 / 40 | the hardest reasoning and long-horizon agentic work |
| Claude Opus 5.5 | `claude-opus-5-5` | 4 / 20 | default for complex tasks: coding, agents, analysis |
| Claude Sonnet 5.5 | `claude-sonnet-5-5` | 2 / 10 | strong everyday model for high-volume coding, agent and enterprise work |
| Claude Haiku 5.5 | `claude-haiku-5-5` | 0.10 / 0.50 (prompts up to 100K tokens; 0.50 / 2.50 above) | fast, cheap: classification, extraction, routing, sub-agents |

Output tokens cost 5× input tokens, reflecting decode's memory-bound cost (§19.1). A sensible process:

1. Prototype with the most capable model you can afford, to learn what's achievable.
2. Build an evaluation set (Ch. 29).
3. See whether the same model at lower effort (§28.5), or a cheaper model, holds quality on it.
4. Judge cost per *completed task*, not per request: a cheaper request that needs more turns or retries to finish the job isn't cheaper.

## 28.2 The first request

```bash
pip install anthropic
export ANTHROPIC_API_KEY=...      # or run `ant auth login`
```

```python
import anthropic

client = anthropic.Anthropic()                 # reads credentials from the environment
response = client.messages.create(
    model="claude-opus-5-5",
    max_tokens=16000,
    messages=[{"role": "user", "content": "Explain KV caching in two sentences."}],
)
for block in response.content:                 # a list of typed content blocks
    if block.type == "text":
        print(block.text)
print(response.stop_reason, response.usage.input_tokens, response.usage.output_tokens)
```

Everything goes through one endpoint, `POST /v1/messages`. The response's `content` is a list of **blocks** (`text`, `thinking`, `tool_use`, …), so always check `.type`. `usage` reports billed tokens. `stop_reason` tells you why generation ended, and what to do next:

| `stop_reason` | Meaning | What your code does |
|---|---|---|
| `end_turn` | the model finished | use the answer |
| `max_tokens` | hit your `max_tokens` limit: the answer is cut off | raise the limit, or continue |
| `stop_sequence` | generated one of your custom stop strings | use the text before it |
| `tool_use` | the model wants a tool run | run the tools and call again (§27.2) |
| `pause_turn` | a long server-side tool turn paused | send the response back to resume |
| `refusal` | declined by safety classifiers | handle it (§28.11) |

## 28.3 System prompts and conversations

```python
response = client.messages.create(
    model="claude-opus-5-5",
    max_tokens=16000,
    system="You are a concise assistant for Acme Cloud's engineering team. Answer in plain English.",
    messages=[
        {"role": "user", "content": "What's a 502 error?"},
        {"role": "assistant", "content": "A 502 means a gateway got an invalid response from an upstream server."},
        {"role": "user", "content": "How do I debug one on our load balancer?"},
    ],
)
```

- The API is **stateless** by default: it keeps nothing between requests, so you send the whole conversation each time and the model re-reads all of it. Prompt caching (§28.8) makes the repeated part cheap.
- A beta feature, *message threads*, lets the API hold a conversation for a short time so that each request sends only the new messages. Keep your own copy of the conversation anyway.
- The system prompt carries operator instructions: role, rules, context (Ch. 25).
- On current models you can also append a `{"role": "system", ...}` message *inside* `messages` to add an operator instruction mid-conversation without changing the cached prefix (§28.8).

## 28.4 Streaming

Long responses take seconds to minutes. Stream them, both for the user experience and to avoid HTTP timeouts on large `max_tokens`:

```python
with client.messages.stream(
    model="claude-opus-5-5",
    max_tokens=64000,
    messages=[{"role": "user", "content": "Write a design doc for a rate limiter."}],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
    final = stream.get_final_message()          # the complete Message, with usage
```

Time to first token is dominated by prefill and queueing; tokens then arrive at the decode rate (§19.1). Streaming doesn't make the answer finish sooner. It changes *when the user first sees something*:

$$
t_{\text{total}} = t_{\text{TTFT}} + \frac{n_{\text{think}} + n_{\text{out}}}{r}, \qquad t_{\text{first words}} = t_{\text{TTFT}} + \frac{n_{\text{think}}}{r}
$$

- $t_{\text{TTFT}}$: time to first token (seconds); $r$: decode rate (tokens per second);
- $n_{\text{out}}$: output tokens of the answer; $n_{\text{think}}$: thinking tokens generated before it (0 if the model doesn't think).

**Example** (illustrative numbers, not measurements of any model). An 800-token answer at 60 tokens/s with a 0.8 s time to first token takes $0.8 + 800/60 \approx 14.1$ s either way. Without streaming the screen is blank for 14.1 s; with streaming the first words appear at 0.8 s. If the model first thinks for 1,500 tokens, the first words appear at $0.8 + 1{,}500/60 = 25.8$ s, and the total is 39.1 s.

<div class="fig" data-fig="c28-streaming"></div>

## 28.5 Thinking and effort

Current Claude models use **adaptive thinking**: the model decides when and how much to reason before answering (§22.7). You control depth with **effort**:

```python
response = client.messages.create(
    model="claude-opus-5-5",
    max_tokens=16000,
    thinking={"type": "adaptive", "display": "summarized"},   # show a summary of the reasoning
    output_config={"effort": "high"},                          # low | medium | high | xhigh | max
    messages=[{"role": "user", "content": "Find the bug in this function: ..."}],
)
for block in response.content:
    if block.type == "thinking":
        print("[reasoning summary]", block.thinking)
    elif block.type == "text":
        print(block.text)
```

- **Effort** is a test-time compute dial (§22.2). Lower effort means fewer thinking tokens, fewer and more consolidated tool calls, and terser output. Higher effort is worth it for hard coding, math and agentic tasks. The default differs by model (`medium` on Claude Opus 5.5 and Haiku 5.5, `high` on the others), so set it explicitly and tune it per route against your evaluation set.
- Thinking tokens are billed as output tokens. The raw chain of thought is never returned: `display: "summarized"` gives a readable summary; the default `"omitted"` returns empty thinking text (so a streaming UI shows a pause before the answer).
- On current models, thinking can't be configured with a fixed token budget (`budget_tokens`, used by older models, is rejected), and on Claude Fable 5.2 and Opus 5.5 it can't be switched off. Use low effort for simple tasks.
- **Sampling parameters** (`temperature`, `top_p`, `top_k`) aren't accepted by current models. Control output through the prompt, effort and structured outputs instead of the decoding knobs of Ch. 18.
- **No assistant prefill**: you can't start the assistant's turn with your own text on current models. Use structured outputs or instructions to control the format.

!!! question "Check yourself"
    1. A response comes back with `stop_reason == "max_tokens"`. What happened, and what are your two options?
    2. With the numbers of the §28.4 example (0.8 s to first token, 60 tokens/s, 800-token answer), the model now thinks for 600 tokens first. When do the first words appear, and when does the answer finish?
    3. Your summarization route on Claude Opus 5.5 is good enough at `medium` effort. Why might it still be worth testing `low`, and why must you set the effort explicitly?

    ??? success "Answers"
        1. The output hit your `max_tokens` limit, so the answer is cut off mid-way. Raise the limit (and stream, for large values), or send the partial answer back and ask the model to continue.
        2. First words at $0.8 + 600/60 = 10.8$ s; the answer finishes at $10.8 + 800/60 \approx 24.1$ s.
        3. Lower effort uses fewer thinking and output tokens, so it's cheaper and faster; if quality holds on your evaluation set, take it. Set it explicitly because the default differs by model, and switching models would otherwise silently change it.

## 28.6 Tool use

Tools follow the loop of §27.2. A few API specifics:

- **`strict: true`** on a tool guarantees its arguments match the JSON schema exactly (constrained decoding, §18.7). The schema needs `additionalProperties: false` and `required`.
- **Parallel tool use** is on by default: one response may contain several `tool_use` blocks. Return all results in one user message.
- **Tool choice**: `auto` is the default and the right choice. On Claude Fable 5.2, Opus 5.5 and Sonnet 5.5, *forcing* a tool call (`tool_choice` of type `any` or `tool`) returns an error. Ask for the tool in the prompt, or use structured outputs if you only wanted JSON back.
- **Tool runner**: `client.beta.messages.tool_runner(...)` with `@beta_tool`-decorated functions runs the loop for you (§27.2).
- **Server tools** run on Anthropic's side, with results in the same response:

```python
response = client.messages.create(
    model="claude-opus-5-5",
    max_tokens=16000,
    tools=[{"type": "web_search_20260318", "name": "web_search", "max_uses": 5}],
    messages=[{"role": "user", "content": "What changed in the latest PyTorch release?"}],
)
```

Server tool types carry a version date (`web_search_20260318` above); check the docs for the latest. Others include web fetch (`web_fetch_20260318`), code execution (a sandbox for running Python and shell, e.g. for data analysis and generating files), and computer use. The Claude API can also connect to remote **MCP** servers (§27.5).

## 28.7 Structured outputs

When code consumes the output, enforce a schema instead of parsing free text. With Pydantic:

```python
from pydantic import BaseModel

class Triage(BaseModel):
    category: str            # e.g. "billing" | "bug" | "outage" | ...
    urgency: str             # "low" | "medium" | "high"
    reason: str

response = client.messages.parse(
    model="claude-opus-5-5",
    max_tokens=16000,
    messages=[{"role": "user", "content": f"Triage this ticket:\n<ticket>{ticket}</ticket>"}],
    output_format=Triage,
)
triage = response.parsed_output          # a validated Triage instance
```

- With `messages.create`, the equivalent is `output_config={"format": {"type": "json_schema", "schema": {...}}}`.
- Either way the output is guaranteed to parse. It's still worth validating the *values*, since a schema can't express everything, like whether the category is correct.
- Structured outputs and citations (§28.9) can't be combined in one request: the API returns an error.

## 28.8 Prompt caching

Every request recomputes the KV cache for its whole prompt (prefill, §19.1) unless the provider can reuse it. **Prompt caching** is exactly the prefix caching of §19.4: if a request begins with the same tokens as a recent one, the stored KV cache for that prefix is reused.

```python
response = client.messages.create(
    model="claude-opus-5-5",
    max_tokens=16000,
    system=[{
        "type": "text",
        "text": LONG_INSTRUCTIONS_AND_REFERENCE_DOCS,     # stable, large
        "cache_control": {"type": "ephemeral"},          # cache everything up to here (5-min TTL)
    }],
    messages=[{"role": "user", "content": user_question}],   # varies per request
)
u = response.usage
print(u.cache_creation_input_tokens, u.cache_read_input_tokens, u.input_tokens)
```

You can also put one top-level `cache_control={"type": "ephemeral"}` on the request to cache automatically up to the last cacheable block, or set `"ttl": "1h"` for a longer lifetime. Each cache hit resets the clock, so a busy prefix stays cached.

The match is on the *prefix*: change one block and everything after it is recomputed. In a conversation, each turn's request starts with the previous request, so appending a turn reuses almost everything.

<div class="fig" data-fig="c28-cache-prefix"></div>

**Economics.** Writing a prefix to the cache costs a little more than normal input; reading it back costs a small fraction:

| Model | Normal input | Cache write, 5-min TTL (1.25×) | Cache write, 1-hour TTL (2×) | Cache read |
|---|---|---|---|---|
| Claude Fable 5.2 | 8 | 10 | 16 | 0.20 (2.5%) |
| Claude Opus 5.5 | 4 | 5 | 8 | 0.20 (5%) |
| Claude Sonnet 5.5 | 2 | 2.50 | 4 | 0.10 (5%) |
| Claude Haiku 5.5 | 0.10 | 0.125 | 0.20 | 0.01 (10%) |

(Prices in $ per million tokens; Haiku 5.5 at prompts up to 100K tokens. On most older models a read costs 10% of normal input.) For $n$ requests that share a $P$-token prefix within the TTL:

$$
\text{cost}_{\text{no cache}} = n\,P\,c, \qquad \text{cost}_{\text{cache}} = P\,c\,\bigl(w + \rho\,(n-1)\bigr)
$$

- $c$: normal input price per token; $P$: prefix length in tokens; $n$: number of requests;
- $w$: write multiplier (1.25 for the 5-minute TTL, 2 for one hour); $\rho$: read multiplier (0.025 to 0.1, from the table).

The first request writes, the other $n-1$ read. With the 5-minute TTL, caching wins as soon as $1.25 + \rho < 2$, which holds for every model: **one reuse pays for it**. With the 1-hour TTL you need two reuses ($2 + 2\rho < 3$).

**Example.** Claude Sonnet 5.5, a 40,000-token prefix of instructions and reference documents, 10 questions within a few minutes:

- No cache: $10 \times 40{,}000 \times \$2/\text{M} = \$0.80$.
- Cache: one write $40{,}000 \times \$2.50/\text{M} = \$0.10$, plus nine reads $9 \times 40{,}000 \times \$0.10/\text{M} = \$0.036$, total $\$0.136$: **83% less**. With only 2 requests the saving is already 35%.

Time to first token also drops, because the prefill for the cached part is skipped. In a long conversation the history is the growing prefix, so caching compounds turn after turn:

<div class="fig" data-fig="c28-cache-cost"></div>

**Design rules** (they follow from how prefix caching works):

1. The prompt is rendered in the order **tools → system → messages**. Any change to an earlier byte invalidates everything after it.
2. Put stable content first, volatile content last. Never put timestamps, request IDs or per-user data in the system prompt.
3. Keep tool definitions and JSON serialization deterministic (same order every time).
4. In multi-turn conversations, the history itself is a growing shared prefix. Append, don't rewrite.
5. Verify: if `cache_read_input_tokens` stays 0 across similar requests, something in the prefix is changing. Prefixes below a model-dependent minimum length aren't cached.

!!! question "Check yourself"
    1. A request has a 3,000-token tool list, a 2,000-token system prompt and a growing conversation. You add the current date to the start of the system prompt. Which tokens can still be read from the cache?
    2. Using the formula, what does caching save for 3 requests sharing a 40,000-token prefix on Claude Sonnet 5.5 with the 5-minute TTL?
    3. Why does the 1-hour TTL need two reuses to pay off, while the 5-minute TTL needs only one?

    ??? success "Answers"
        1. Only the tool definitions (3,000 tokens): they come before the system prompt in the render order. The date changes every day, so the system prompt and everything after it is recomputed and written again.
        2. No cache: $3 \times 40{,}000 \times \$2/\text{M} = \$0.24$. Cache: $40{,}000 \times \$2/\text{M} \times (1.25 + 0.05 \times 2) = \$0.108$. That's 55% less.
        3. The write costs $2\times$ normal input instead of $1.25\times$. With one reuse you pay $2 + \rho$ against $2$ without caching, which is more; with two reuses you pay $2 + 2\rho$ against $3$.

## 28.9 Documents, images and citations

Claude reads images and PDFs directly:

```python
import base64
pdf = base64.standard_b64encode(open("contract.pdf", "rb").read()).decode()
response = client.messages.create(
    model="claude-opus-5-5",
    max_tokens=16000,
    messages=[{"role": "user", "content": [
        {"type": "document",
         "source": {"type": "base64", "media_type": "application/pdf", "data": pdf},
         "citations": {"enabled": True}},
        {"type": "text", "text": "List every termination clause, with page references."},
    ]}],
)
```

- With citations enabled, the answer's text blocks carry `citations` pointing to the cited passages (page ranges for PDFs, character ranges for text), which is ideal for RAG (§26.7).
- Images go in `image` blocks (base64 or URL).
- The **Files API** (`client.files.upload(...)`) uploads a file once and references it by `file_id` across requests.
- Images and PDF pages are converted to tokens and count against the context and the bill (§20.7).

## 28.10 Batches, token counting, long context

- **Message Batches**: submit up to 100,000 requests (or 256 MB) at once for asynchronous processing at **50% of the price**. Most batches finish within an hour; requests not done after 24 hours expire, and results stay available for 29 days. Ideal for evaluations, data labeling and bulk extraction:

    ```python
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    batch = client.messages.batches.create(requests=[
        Request(custom_id=f"doc-{i}", params=MessageCreateParamsNonStreaming(
            model="claude-opus-5-5", max_tokens=2000,
            messages=[{"role": "user", "content": f"Summarize:\n{doc}"}]))
        for i, doc in enumerate(docs)
    ])
    # poll client.messages.batches.retrieve(batch.id) until processing_status == "ended", then:
    for result in client.messages.batches.results(batch.id):   # any order: key by custom_id
        if result.result.type == "succeeded":
            print(result.custom_id, result.result.message.content[0].text)
    ```

- **Token counting**: `client.messages.count_tokens(model=..., messages=..., system=..., tools=...)` returns the exact input token count before you send a request. Use it for cost estimates and to check context limits. Don't estimate Claude token counts with another provider's tokenizer (§10.8).
- **Long context and compaction**: current models accept up to 1M tokens. For conversations or agent loops that would exceed it, server-side **compaction** (beta) replaces older turns with a summary, either when you ask for it or automatically when the conversation passes a token threshold. You must append the full `response.content` (which contains the compaction block), not just its text, back into the history.

## 28.11 Refusals and fallbacks

If a request is declined by Claude's safety classifiers, the API returns normally with `stop_reason == "refusal"` and a `stop_details` object (with a `category` such as `"cyber"` or `"bio"`). Always check `stop_reason` before reading content. On most current models you can opt into **server-side fallbacks**, so that a declined request is automatically re-run on a fallback model within the same call:

```python
response = client.beta.messages.create(
    model="claude-opus-5-5",
    max_tokens=16000,
    betas=["server-side-fallback-2026-07-01"],
    fallbacks="default",                  # the API picks an appropriate fallback model
    messages=[{"role": "user", "content": question}],
)
if response.stop_reason == "refusal":     # the whole fallback chain declined
    print("Declined:", response.stop_details.category if response.stop_details else None)
```

Not every route supports this: Claude Haiku 5.5 has no server-side fallback, the Batch API doesn't accept the parameter, and on cloud platforms (§28.14) the SDKs offer a client-side fallback helper instead. Check the docs for your model and platform.

## 28.12 Errors and retries

The SDK automatically retries connection errors, 408, 409, 429 (rate limit) and 5xx errors with exponential backoff (2 retries by default; configure with `max_retries`). Handle the remaining errors specifically rather than with one broad `except`:

```python
try:
    response = client.messages.create(...)
except anthropic.BadRequestError as e:        # 400: fix the request; don't retry
    log.error("bad request: %s", e.message)
except anthropic.RateLimitError as e:         # 429 after SDK retries: back off, queue, or shed load
    retry_after = e.response.headers.get("retry-after")
except anthropic.APIStatusError as e:         # other HTTP errors (5xx after retries, ...)
    log.error("API error %s (request id %s)", e.status_code, e.request_id)
except anthropic.APIConnectionError:          # network failure
    ...
```

The rule behind the code: **retry what's transient** (rate limits, overload, network), **fix what isn't** (a 400 will fail the same way every time). Log the request ID (`response._request_id`) of every call: it's what support needs to investigate an issue.

## 28.13 Estimating cost

A support assistant handles 10,000 conversations per day on Claude Sonnet 5.5. Each request has a 2,500-token cached prefix (instructions, tools, policies), 500 tokens of new input, and 400 output tokens. Price each part separately, then add:

| | Without caching | With caching |
|---|---|---|
| Prefix (2,500 tokens) | $2{,}500\times\$2/\text{M} = \$0.0050$ | $2{,}500\times\$0.10/\text{M} = \$0.00025$ |
| New input (500) | $\$0.0010$ | $\$0.0010$ |
| Output (400) | $400\times\$10/\text{M} = \$0.0040$ | $\$0.0040$ |
| **Per request** | **\$0.0100** | **\$0.00525** |
| **Per day (10K)** | **\$100** | **≈\$53** (plus small cache-write costs) |

Each cache write costs $2{,}500 \times \$2.50/\text{M} \approx \$0.006$, paid only when the prefix has gone unused for 5 minutes, so at this traffic it's negligible.

Output dominates once caching is on, so the next levers are concise outputs (instructions, structured formats), the right effort level, and, for anything that isn't interactive, the Batch API at half price.

!!! question "Check yourself"
    Redo the table for Claude Opus 5.5 ($4 / $20 per M tokens, cache reads $0.20). What does a day cost with and without caching?

    ??? success "Answers"
        Without caching: $(2{,}500 + 500) \times \$4/\text{M} + 400 \times \$20/\text{M} = \$0.012 + \$0.008 = \$0.020$ per request, **\$200** per day. With caching: $2{,}500 \times \$0.20/\text{M} + 500 \times \$4/\text{M} + \$0.008 = \$0.0105$ per request, **\$105** per day. Twice the Sonnet price, so it's worth checking on your evaluation set whether the extra capability is needed.

## 28.14 Building agents with Claude

| Option | You write | Anthropic provides | Choose when |
|---|---|---|---|
| Messages API, manual loop | the loop and the tools | the model | you want full control (§27.2) |
| Messages API, tool runner | the tool functions | the model + the SDK's loop | you host the agent and don't want to write the loop |
| **Claude Managed Agents** (beta) | agent configuration and custom tools | the loop *and* a hosted sandbox per session (bash, files, code), sessions, scheduling | you want a hosted agent with minimal infrastructure |
| **Claude Agent SDK** | a prompt and options | the Claude Code harness as a library: file and shell tools, context management, sub-agents, hooks | a coding or file-system agent running on your own infrastructure |

**Claude Code** is Anthropic's agentic coding tool (terminal, IDE, desktop and web), built on the same harness as the Agent SDK. It's both a product and a reference design for long-running agents: tools for reading, searching and editing files and running commands, context compaction, memory files (`CLAUDE.md`), sub-agents, hooks and permission controls (§27.8–27.9).

Claude is also available through cloud platforms: Amazon Bedrock, Google Cloud, Microsoft Foundry and Claude Platform on AWS, each with its own client class in the SDK. Features, prices and the date a new feature arrives can differ by platform, so check the platform's page in the docs.

## Key takeaways

- Choose the most capable model that meets cost and latency targets, measured on your own evaluation set; tune effort before switching models.
- Messages API: content is a list of typed blocks; check `stop_reason`; the API is stateless by default; stream long outputs.
- Adaptive thinking with an effort level is the test-time compute dial. Current models don't take sampling parameters or prefills.
- Tools: `strict: true` schemas, parallel results in one message, `auto` tool choice; server tools for web search and code execution.
- Structured outputs guarantee parseable JSON. Prompt caching is prefix KV reuse: stable content first; reads cost 2.5–10% of the input price, depending on the model, so one reuse pays for a write.
- Batches halve the price for offline work. Count tokens with the API. Handle refusals, use fallbacks, and handle errors specifically, logging request IDs.

## Exercises

1. Your cache hit rate is 0 even though every request starts with the same 5,000-token system prompt. List four possible causes.
2. Estimate the daily cost of classifying 1 million short support tickets (300 input and 20 output tokens each) with Claude Haiku 5.5, with and without the Batch API.
3. Why are output tokens priced higher than input tokens? Use Ch. 19.
4. A product needs a guaranteed JSON object from every response. Compare (a) instructions only, (b) a strict tool, and (c) structured outputs.
5. Design the request layout (tools, system, messages, cache breakpoints) for a coding assistant that loads a 100K-token repository summary and holds long conversations.
6. **Code:** build the support-triage pipeline from §25.7 with `messages.parse`, run it on 50 labeled tickets via the Batch API, and report accuracy per category.

??? success "Solutions"
    1. A timestamp or request ID in the system prompt; non-deterministic tool or JSON key ordering; a different tool set or model between requests; the prefix is below the minimum cacheable length; requests more than the TTL apart; the `cache_control` breakpoint placed after a varying block.
    2. Without batches: $10^6\times(300\times0.10+20\times0.50)/10^6 = \$40$. With the Batch API: \$20.
    3. Prefill processes input tokens in parallel (compute-bound, efficient), while each output token needs its own sequential decode step that reads all the weights (memory-bound), so output tokens use far more GPU time each.
    4. (a) usually works but can fail; (b) guarantees schema-valid arguments but is a workaround; (c) guarantees schema-valid output directly and is the intended mechanism.
    5. Tools (stable) → system prompt (stable instructions) → the repository summary in a cached block → conversation history appended turn by turn, with a breakpoint after the summary and another near the end of the history.
    6. Expect high accuracy on clear categories; read the errors to find ambiguous category definitions and fix them in the prompt.

## Go deeper

!!! deeper "Optional: for the curious"
    - R. Pope et al., [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102) (2022): the cost model of prefill and decode behind input and output prices.
    - L. Zheng et al., [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104) (2023): RadixAttention, an open implementation of prefix caching, and fast constrained decoding.
    - B. Willard & R. Louf, [Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702) (2023): how a JSON schema becomes a token-level mask, the idea under structured outputs.
    - Anthropic, [Claude Cookbooks](https://github.com/anthropics/claude-cookbooks): worked notebooks to adapt, from citations to sub-agents.

## References

- Anthropic, [Claude API documentation](https://platform.claude.com/docs): Messages API, extended/adaptive thinking, tool use, structured outputs, prompt caching, citations, batch processing, token counting.
- Anthropic, [Python SDK](https://github.com/anthropics/anthropic-sdk-python).
- Anthropic, [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk) and [Claude Code](https://code.claude.com/docs).
- Anthropic, [Prompt engineering guide](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview).
- Anthropic, [Pricing](https://platform.claude.com/docs/en/about-claude/pricing).
