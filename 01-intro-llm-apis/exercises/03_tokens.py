"""
Exercise 03 — Token Counting & Management
==========================================
Roadmap step: OpenAI API > Token Counting / Managing Tokens

Goal: count tokens before making API calls, understand how tokenisation
works, and learn to trim context to fit within limits.

Run:
    pip install tiktoken
    python 03_tokens.py
"""

import tiktoken

# gpt-4o and gpt-4o-mini use the "o200k_base" encoding
enc = tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    """Return the number of tokens in a string."""
    return len(enc.encode(text))


# ------------------------------------------------------------------
# TODO 1: Count tokens in the following strings and print the results.
#   Observe how different kinds of text tokenise differently.
# ------------------------------------------------------------------
samples = [
    "Hello!",
    "The quick brown fox jumps over the lazy dog.",
    "supercalifragilisticexpialidocious",
    "1 + 1 = 2",
    "def fibonacci(n): return n if n <= 1 else fibonacci(n-1) + fibonacci(n-2)",
    "日本語のテキスト",          # Japanese — tokens per character is higher
    "a " * 100,                  # 100 repetitions
]

# TODO: for each sample, print f"{text[:40]!r:45s}  →  {N} tokens"


# ------------------------------------------------------------------
# TODO 2: Visualise tokenisation.
#   Decode each token individually to see how the text is split.
#   Example for "Hello, world!":
#       Token 0: b'Hello'
#       Token 1: b','
#       Token 2: b' world'
#       Token 3: b'!'
# ------------------------------------------------------------------
text_to_inspect = "The OpenAI API charges per token, not per word."

# Encode then decode each token ID individually
token_ids = enc.encode(text_to_inspect)
# TODO: loop through token_ids, print index + enc.decode_single_token_bytes(id)


# ------------------------------------------------------------------
# TODO 3: Count tokens in a messages list (like what you send to the API).
#   The actual overhead per message is ~4 tokens for formatting.
#   Write count_messages_tokens(messages) that returns total token count.
#
#   Formula:
#     total = sum of tokens in each message's "content" + 4 per message + 3 (reply priming)
# ------------------------------------------------------------------
def count_messages_tokens(messages: list[dict]) -> int:
    total = 3  # reply priming
    for msg in messages:
        total += 4  # per-message overhead
        total += count_tokens(msg.get("content", ""))
    return total


sample_messages = [
    {"role": "system", "content": "You are a helpful assistant who is an expert in Python."},
    {"role": "user",   "content": "How do I reverse a list in Python?"},
]

# TODO: print the token count for sample_messages


# ------------------------------------------------------------------
# TODO 4: Context window guard.
#   Write trim_messages(messages, max_tokens) that removes the oldest
#   non-system messages until the total is under max_tokens.
#   (Always keep the system message.)
# ------------------------------------------------------------------
def trim_messages(messages: list[dict], max_tokens: int) -> list[dict]:
    pass  # TODO


# ==================================================================
# SOLUTION
# ==================================================================
def solution():
    # Part 1 — token counts
    print("=== Token Counts ===")
    for s in samples:
        n = count_tokens(s)
        print(f"  {s[:45]!r:50s}  {n:3d} tokens")

    # Part 2 — visualise tokenisation
    print(f"\n=== Tokenisation of: {text_to_inspect!r} ===")
    ids = enc.encode(text_to_inspect)
    for i, tid in enumerate(ids):
        raw = enc.decode_single_token_bytes(tid)
        print(f"  [{i:2d}] id={tid:6d}  bytes={raw}")

    # Part 3 — count messages
    print(f"\n=== Message token count ===")
    print(f"  {count_messages_tokens(sample_messages)} tokens")

    # Part 4 — trim messages
    print("\n=== Trim messages (max 30 tokens) ===")
    long_messages = [
        {"role": "system",    "content": "You are a helpful assistant."},
        {"role": "user",      "content": "Tell me about the history of computing."},
        {"role": "assistant", "content": "The history of computing spans several decades..."},
        {"role": "user",      "content": "What about modern GPUs?"},
        {"role": "assistant", "content": "Modern GPUs are highly parallel processors..."},
        {"role": "user",      "content": "How does that relate to AI?"},
    ]
    print(f"  Before trim: {count_messages_tokens(long_messages)} tokens, {len(long_messages)} messages")
    trimmed = _trim_messages_solution(long_messages, max_tokens=60)
    print(f"  After trim:  {count_messages_tokens(trimmed)} tokens, {len(trimmed)} messages")


def _trim_messages_solution(messages: list[dict], max_tokens: int) -> list[dict]:
    result = list(messages)
    while count_messages_tokens(result) > max_tokens and len(result) > 1:
        # Find and remove the oldest non-system message
        for i, msg in enumerate(result):
            if msg["role"] != "system":
                result.pop(i)
                break
    return result


# solution()  # uncomment to run
