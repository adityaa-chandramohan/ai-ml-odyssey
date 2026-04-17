"""
Exercise 01 — Your First Chat Completion
=========================================
Roadmap step: OpenAI API > Chat Completions API

Run:
    python 01_first_api_call.py
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()


def first_api_call():
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": "Explain what a token is in 2 sentences."},
        ],
    )

    print("=== Reply ===")
    print(response.choices[0].message.content)

    print("\n=== Token Usage ===")
    print(f"  Prompt tokens:     {response.usage.prompt_tokens}")
    print(f"  Completion tokens: {response.usage.completion_tokens}")
    print(f"  Total tokens:      {response.usage.total_tokens}")

    input_cost  = response.usage.prompt_tokens     * 0.150 / 1_000_000
    output_cost = response.usage.completion_tokens * 0.600 / 1_000_000
    print(f"\n=== Estimated Cost ===")
    print(f"  Input:  ${input_cost:.6f}")
    print(f"  Output: ${output_cost:.6f}")
    print(f"  Total:  ${input_cost + output_cost:.6f}")


if __name__ == "__main__":
    first_api_call()
