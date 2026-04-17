"""
Exercise 04 — Temperature & Sampling Parameters
=================================================
Roadmap step: OpenAI API > Chat Completions API (parameters)

Run:
    python 04_temperature.py
"""

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

CREATIVE_PROMPT = "Write a one-sentence tagline for a coffee shop."
FACTUAL_PROMPT  = "What is 12 * 13? Reply with just the number."
LONG_PROMPT     = "Explain the history of the internet in detail."


def complete(prompt: str, temperature: float, max_tokens: int = 120) -> str:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content


def temperature_vs_creativity():
    print("=== Creative prompt — 3 runs per temperature ===")
    for temp in [0.0, 0.7, 1.5]:
        print(f"\n  temperature={temp}")
        for i in range(3):
            out = complete(CREATIVE_PROMPT, temperature=temp)
            print(f"  [{i+1}] {out.strip()}")


def temperature_vs_facts():
    print("\n\n=== Factual prompt (12 * 13) ===")
    for temp in [0.0, 1.5]:
        print(f"\n  temperature={temp}")
        for i in range(3):
            out = complete(FACTUAL_PROMPT, temperature=temp, max_tokens=10)
            print(f"  [{i+1}] {out.strip()}")


def max_tokens_demo():
    print("\n\n=== max_tokens truncation demo ===")
    for max_tok in [20, 200]:
        out = complete(LONG_PROMPT, temperature=0.5, max_tokens=max_tok)
        print(f"\n  max_tokens={max_tok}:")
        print(f"  {out.strip()}")


if __name__ == "__main__":
    temperature_vs_creativity()
    temperature_vs_facts()
    max_tokens_demo()
