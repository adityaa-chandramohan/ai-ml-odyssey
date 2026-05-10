"""
Exercise 04 — Chunking Strategies
====================================
Roadmap step: Embeddings & Vector DBs > Chunking

Demonstrates fixed-size, sentence, recursive, and overlap chunking,
and compares retrieval quality across strategies.

Run:
    pip install tiktoken
    python 04_chunking.py
"""

import re
import numpy as np
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

enc = tiktoken.get_encoding("o200k_base")

LONG_DOCUMENT = """
Python is a high-level, general-purpose programming language. Its design philosophy emphasises
code readability with the use of significant indentation. Python is dynamically typed and
garbage-collected. It supports multiple programming paradigms, including structured, object-oriented
and functional programming.

Guido van Rossum began working on Python in the late 1980s as a successor to the ABC programming
language and first released it in 1991 as Python 0.9.0. Python 2.0 was released in 2000. Python 3.0,
released in 2008, was a major revision not completely backward-compatible with earlier versions.
Python 2 was discontinued with version 2.7.18 in 2020.

Python consistently ranks as one of the most popular programming languages. It was the third
most popular language on GitHub by number of pull requests in 2023. As of December 2024,
Python is the most popular language on the TIOBE index.

Python's large standard library provides tools suited to many tasks. For Internet-facing
applications, many standard formats and protocols such as MIME and HTTP are supported.
It includes modules for creating graphical user interfaces, connecting to relational databases,
generating pseudorandom numbers, arithmetic with arbitrary-precision decimals, manipulating
regular expressions, and unit testing.

The language's core philosophy is summarised in the document The Zen of Python, which includes
aphorisms such as "Beautiful is better than ugly", "Explicit is better than implicit",
"Simple is better than complex", and "Readability counts".

CPython, the reference implementation of Python, is free and open-source software and has a
community-based development model, as do nearly all of its alternative implementations.
CPython is managed by the nonprofit Python Software Foundation.
"""


def count_tokens(text: str) -> int:
    return len(enc.encode(text))


def chunk_fixed_size(text: str, chunk_size: int = 100, overlap: int = 0) -> list[str]:
    tokens = enc.encode(text)
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(tokens), step):
        chunk_tokens = tokens[i:i + chunk_size]
        chunks.append(enc.decode(chunk_tokens))
    return [c.strip() for c in chunks if c.strip()]


def chunk_sentences(text: str, max_tokens_per_chunk: int = 120) -> list[str]:
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks, current, current_tokens = [], [], 0

    for sentence in sentences:
        t = count_tokens(sentence)
        if current_tokens + t > max_tokens_per_chunk and current:
            chunks.append(" ".join(current))
            current, current_tokens = [], 0
        current.append(sentence)
        current_tokens += t

    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_recursive(text: str, max_tokens: int = 120) -> list[str]:
    separators = ["\n\n", "\n", ". ", " "]

    def split(text: str, sep_idx: int) -> list[str]:
        if count_tokens(text) <= max_tokens or sep_idx >= len(separators):
            return [text.strip()] if text.strip() else []
        sep = separators[sep_idx]
        parts = text.split(sep)
        chunks, buf = [], ""
        for part in parts:
            candidate = buf + sep + part if buf else part
            if count_tokens(candidate) <= max_tokens:
                buf = candidate
            else:
                if buf:
                    chunks.extend(split(buf, sep_idx + 1))
                buf = part
        if buf:
            chunks.extend(split(buf, sep_idx + 1))
        return chunks

    return split(text, 0)


def show_chunks(name: str, chunks: list[str]):
    print(f"\n  Strategy: {name}")
    print(f"  Chunks: {len(chunks)}")
    avg_tokens = sum(count_tokens(c) for c in chunks) / len(chunks)
    print(f"  Avg tokens/chunk: {avg_tokens:.0f}")
    for i, chunk in enumerate(chunks[:3], 1):
        preview = chunk[:80].replace("\n", " ")
        print(f"    [{i}] ({count_tokens(chunk)}t) {preview}...")


def compare_strategies():
    print("=== Chunking Strategy Comparison ===")
    print(f"  Document: {count_tokens(LONG_DOCUMENT)} tokens\n")

    strategies = [
        ("Fixed-size (100t, no overlap)",    chunk_fixed_size(LONG_DOCUMENT, 100, 0)),
        ("Fixed-size (100t, 20t overlap)",   chunk_fixed_size(LONG_DOCUMENT, 100, 20)),
        ("Sentence-based (max 120t)",         chunk_sentences(LONG_DOCUMENT, 120)),
        ("Recursive (max 120t)",              chunk_recursive(LONG_DOCUMENT, 120)),
    ]

    for name, chunks in strategies:
        show_chunks(name, chunks)


def retrieval_quality_comparison():
    print("\n\n=== Retrieval Quality: Fixed vs Recursive ===")
    query = "Who created Python and when was it released?"

    fixed_chunks     = chunk_fixed_size(LONG_DOCUMENT, 100, 0)
    recursive_chunks = chunk_recursive(LONG_DOCUMENT, 120)

    def embed(texts):
        resp = client.embeddings.create(model="text-embedding-3-small", input=texts)
        return np.array([d.embedding for d in resp.data])

    def top_chunk(query_text, chunks):
        q_vec   = embed([query_text])[0]
        d_vecs  = embed(chunks)
        scores  = d_vecs @ q_vec / (np.linalg.norm(d_vecs, axis=1) * np.linalg.norm(q_vec))
        idx     = int(np.argmax(scores))
        return chunks[idx], float(scores[idx])

    print(f"  Query: {query!r}\n")
    for name, chunks in [("Fixed-size", fixed_chunks), ("Recursive", recursive_chunks)]:
        chunk, score = top_chunk(query, chunks)
        print(f"  [{name}] score={score:.4f}")
        print(f"  Top chunk: {chunk[:200].replace(chr(10), ' ')}")
        print()


if __name__ == "__main__":
    compare_strategies()
    retrieval_quality_comparison()
