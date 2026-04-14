"""
Exercise 01 — Your First Chat Completion
=========================================
Roadmap step: OpenAI API > Chat Completions API

Goal: make a successful API call, inspect the response object,
and understand what you're paying for.

Run:
    python 01_first_api_call.py

Requires: OPENAI_API_KEY in your environment or a .env file at repo root.
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # picks up .env from current or parent directory

client = OpenAI()  # reads OPENAI_API_KEY automatically

# ------------------------------------------------------------------
# TODO 1: Make a basic chat completion.
#   - Use model "gpt-4o-mini" (cheapest, fast)
#   - Send one user message: "Explain what a token is in 2 sentences."
#   - Print the reply text
# ------------------------------------------------------------------

response = None  # replace with client.chat.completions.create(...)

# TODO 2: Print the number of prompt tokens and completion tokens used.
#   Hint: response.usage

# TODO 3: Estimate the cost of this call.
#   gpt-4o-mini pricing (as of 2024):
#   - Input:  $0.150 / 1M tokens
#   - Output: $0.600 / 1M tokens


# ------------------------------------------------------------------
# Run this file to see the expected output format, then attempt above.
# ------------------------------------------------------------------
if __name__ == "__main__" and response is not None:
    print("=== Reply ===")
    print(response.choices[0].message.content)
    print("\n=== Token Usage ===")
    print(response.usage)


# ==================================================================
# SOLUTION (read only after attempting)
# ==================================================================
def solution():
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": "Explain what a token is in 2 sentences."},
        ],
    )

    print("=== Reply ===")
    print(resp.choices[0].message.content)

    print("\n=== Token Usage ===")
    print(f"  Prompt tokens:     {resp.usage.prompt_tokens}")
    print(f"  Completion tokens: {resp.usage.completion_tokens}")
    print(f"  Total tokens:      {resp.usage.total_tokens}")

    input_cost  = resp.usage.prompt_tokens     * 0.150 / 1_000_000
    output_cost = resp.usage.completion_tokens * 0.600 / 1_000_000
    print(f"\n=== Estimated Cost ===")
    print(f"  Input:  ${input_cost:.6f}")
    print(f"  Output: ${output_cost:.6f}")
    print(f"  Total:  ${input_cost + output_cost:.6f}")


# solution()  # uncomment to run
