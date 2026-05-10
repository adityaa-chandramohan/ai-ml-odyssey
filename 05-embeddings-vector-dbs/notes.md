# Step 05 — Embeddings & Vector Databases

Source: [roadmap.sh/ai-engineer](https://roadmap.sh/ai-engineer)

---

## What Are Embeddings?

An **embedding** is a fixed-length vector of floats that represents the semantic content of text (or an image, audio clip, etc.). The key property: **similar meaning → similar vector direction**.

```
"The dog ran quickly."   → [0.12, -0.34, 0.89, ...]   ← 1536 floats
"The puppy sprinted."   → [0.11, -0.32, 0.91, ...]   ← very close
"The stock market fell." → [-0.45, 0.23, -0.17, ...]  ← far away
```

Embeddings are produced by passing text through a neural network (encoder) trained to place semantically related text near each other in vector space.

---

## Cosine Similarity

The standard metric for comparing embeddings is **cosine similarity** — the cosine of the angle between two vectors.

```python
import numpy as np

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
```

| Score | Meaning |
|-------|---------|
| 1.0   | Identical direction (semantically equivalent) |
| 0.7–0.9 | Strongly related |
| 0.4–0.6 | Loosely related |
| ~0.0  | Unrelated |
| < 0   | Opposing concepts |

Euclidean distance is also used but cosine is standard for text.

---

## Chunking

Documents are usually too long to embed whole — you need to split them into **chunks** before embedding.

### Strategies

| Strategy | Description | Best for |
|----------|-------------|----------|
| Fixed-size | Split every N characters/tokens | Predictable chunk sizes |
| Sentence | Split on sentence boundaries | Preserving semantic units |
| Recursive | Split on `\n\n`, `\n`, `. `, ` ` in order | General purpose (LangChain default) |
| Overlap | Each chunk overlaps N tokens with the next | Preserving context at boundaries |

**Rule of thumb:** chunks of 256–512 tokens with 20–50 token overlap work well for most RAG use cases.

---

## Vector Databases

A **vector database** stores embeddings and lets you query them efficiently by semantic similarity (approximate nearest neighbour search).

### Why you can't just use `numpy`

Linear scan with numpy is O(n) per query. At 100k+ documents, this is too slow. Vector DBs use approximate nearest-neighbour (ANN) algorithms like HNSW and IVF to answer queries in sub-linear time.

### Popular options

| Database | Hosting | Notes |
|----------|---------|-------|
| **Chroma** | Local / Cloud | Simplest to use, Python-native |
| **FAISS** | Library (local) | Facebook's ANN library, extremely fast |
| **Pinecone** | Cloud only | Managed, serverless, generous free tier |
| **Weaviate** | Local / Cloud | GraphQL API, multimodal |
| **Qdrant** | Local / Cloud | Rust-based, strong filtering |
| **pgvector** | Postgres extension | SQL interface, great if you're already on Postgres |

---

## Retrieval-Augmented Generation (RAG)

RAG is the pattern for giving an LLM access to external knowledge without fine-tuning.

```
Query
  ↓
Embed query
  ↓
Vector DB lookup → top-k relevant chunks
  ↓
Inject chunks into context window
  ↓
LLM generates answer grounded in retrieved text
```

### Why RAG beats stuffing everything in the context

- Context windows have limits (even 128k is finite)
- Retrieval is cheaper than sending all documents every call
- Grounding reduces hallucination — model cites actual retrieved text
- Easy to update: swap chunks without retraining

### RAG failure modes

| Failure | Cause | Fix |
|---------|-------|-----|
| Wrong chunks retrieved | Poor embedding model or chunking | Better chunking, re-ranker |
| Answer not in chunks | k too small, or document missing | Increase k, check corpus coverage |
| Model ignores retrieved text | Context position, prompt structure | Emphasise retrieved text in prompt |
| Hallucination despite good retrieval | Model blends retrieved + memorised | Add citation requirement |

---

## Embedding Models

| Model | Dims | Notes |
|-------|------|-------|
| `text-embedding-3-small` | 1536 | OpenAI, cheap, general purpose |
| `text-embedding-3-large` | 3072 | OpenAI, best quality |
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | Open source, fast, good for local |
| `BAAI/bge-large-en-v1.5` | 1024 | Open source, top MTEB scores |

---

## Key Takeaways

- Embeddings are the foundation of semantic search and RAG
- Chunk your documents before embedding — 256–512 tokens is a good starting point
- Use cosine similarity for comparing vectors
- Vector DBs make similarity search fast at scale (Chroma is the quickest to get started)
- RAG is how you give an LLM knowledge beyond its training cutoff
- Always validate retrieval quality separately from generation quality
