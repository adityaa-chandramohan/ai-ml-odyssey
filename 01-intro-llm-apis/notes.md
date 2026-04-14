# Step 01 — Intro to LLMs & the OpenAI API

Source: [roadmap.sh/ai-engineer](https://roadmap.sh/ai-engineer)

---

## What is an AI Engineer?

An AI Engineer builds products **on top of** pre-trained models — they don't train models from scratch (that's an ML Engineer or Researcher). The job is:
- Calling model APIs (OpenAI, Anthropic, Gemini, open-source)
- Engineering prompts that produce reliable outputs
- Chaining model calls into pipelines and agents
- Managing context, tokens, and cost

---

## LLMs — the 30-second version

A Large Language Model (LLM) is a neural network trained to predict the next token given a sequence of tokens. At inference time:

1. Your input text is **tokenised** (split into sub-word pieces)
2. The tokens are passed through transformer layers
3. The model outputs a probability distribution over the next token
4. A token is sampled; repeat until a stop condition is hit

Key consequences:
- LLMs don't "know" things — they predict plausible continuations
- The context window (max tokens in + out) is finite
- Responses are probabilistic — same prompt ≠ same output (unless `temperature=0`)

---

## Tokens

Tokens are the currency of LLMs. Roughly: **1 token ≈ 4 characters ≈ 0.75 words**.

```
"Hello, world!"  →  ["Hello", ",", " world", "!"]  →  4 tokens
```

Why it matters:
- APIs are priced per token (input + output separately)
- Context window limits how much you can send in one call
- You can count tokens before sending to avoid truncation

Use `tiktoken` (OpenAI's tokeniser) to count:
```python
import tiktoken
enc = tiktoken.encoding_for_model("gpt-4o")
tokens = enc.encode("Hello, world!")
print(len(tokens))   # 4
```

---

## The Chat Completions API

The OpenAI Chat Completions API takes a list of **messages** and returns a reply.

```python
from openai import OpenAI

client = OpenAI()   # reads OPENAI_API_KEY from env

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "system",    "content": "You are a helpful assistant."},
        {"role": "user",      "content": "What is a token?"},
    ]
)

print(response.choices[0].message.content)
print(response.usage)   # prompt_tokens, completion_tokens, total_tokens
```

### Message roles

| Role | Purpose |
|------|---------|
| `system` | Sets the model's persona and instructions — processed first |
| `user` | The human turn |
| `assistant` | The model's previous replies (for multi-turn conversations) |

### Key parameters

| Parameter | What it does | Typical values |
|-----------|-------------|----------------|
| `model` | Which model to use | `gpt-4o`, `gpt-4o-mini` |
| `temperature` | Randomness of output | 0 (deterministic) – 2 (chaotic). Default: 1 |
| `max_tokens` | Cap on output length | Set to avoid runaway costs |
| `top_p` | Nucleus sampling — alternative to temperature | Usually leave at default |
| `stop` | Stop sequence — model halts when it outputs this | e.g. `["\n"]` |

---

## Embeddings

An embedding is a **dense vector** that represents text semantically. Similar text → similar vectors.

```python
response = client.embeddings.create(
    model="text-embedding-3-small",
    input="The cat sat on the mat"
)
vector = response.data[0].embedding   # list of 1536 floats
```

**Cosine similarity** measures how similar two vectors are (1 = identical, 0 = unrelated, -1 = opposite):

```python
import numpy as np

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
```

Used for: semantic search, clustering, RAG (Retrieval-Augmented Generation).

---

## AI vs AGI

- **AI (narrow AI):** systems that perform specific tasks — image recognition, text generation, etc.
- **AGI (Artificial General Intelligence):** hypothetical systems that can perform any intellectual task a human can. Does not exist yet.
- **LLMs** are narrow AI — impressive across many domains but not AGI.

---

## Key Takeaways

- AI Engineers are builders on top of models, not model trainers
- Every API call is: messages in → tokens processed → tokens out → billed
- System prompts shape model behaviour — they're your first lever
- Temperature controls creativity vs consistency
- Embeddings turn text into numbers so you can do math on meaning
