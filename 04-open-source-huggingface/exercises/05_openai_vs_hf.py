"""
Exercise 05 — OpenAI API vs Hugging Face: Side-by-Side
========================================================
Roadmap step: Open Source AI > Comparing open vs closed models

Runs the same tasks against an OpenAI model and a HF-hosted model,
comparing output quality and API design.

Setup:
    pip install openai huggingface_hub python-dotenv
    .env: OPENAI_API_KEY=sk-...  HF_TOKEN=hf_...

Run:
    python 05_openai_vs_hf.py
"""

import os
import time
from dotenv import load_dotenv
from openai import OpenAI
from huggingface_hub import InferenceClient

load_dotenv()

oai = OpenAI()
hf  = InferenceClient(token=os.getenv("HF_TOKEN"))

SENTIMENT_TEXTS = [
    "The product is absolutely fantastic, exceeded all my expectations.",
    "Terrible customer service, never buying again.",
    "It's fine, nothing special.",
]

SUMMARISE_TEXT = """
The Apollo 11 mission, launched on July 16, 1969, was the first crewed lunar landing.
Astronauts Neil Armstrong, Buzz Aldrin, and Michael Collins travelled to the Moon.
Armstrong and Aldrin descended to the lunar surface on July 20, while Collins orbited above.
Armstrong's first steps on the Moon were watched by an estimated 600 million people worldwide.
The mission returned safely to Earth on July 24, 1969, splashing down in the Pacific Ocean.
"""

OPENAI_SENTIMENT_MODEL = "gpt-4o-mini"
HF_SENTIMENT_MODEL     = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
HF_GENERATION_MODEL    = "mistralai/Mistral-7B-Instruct-v0.3"


def openai_sentiment(text: str) -> tuple[str, float]:
    start = time.time()
    resp = oai.chat.completions.create(
        model=OPENAI_SENTIMENT_MODEL,
        messages=[
            {"role": "system", "content": "Classify sentiment as POSITIVE, NEGATIVE, or NEUTRAL. One word only."},
            {"role": "user",   "content": text},
        ],
        temperature=0,
        max_tokens=5,
    )
    elapsed = time.time() - start
    return resp.choices[0].message.content.strip(), elapsed


def hf_sentiment(text: str) -> tuple[str, float]:
    start = time.time()
    results = hf.text_classification(text, model=HF_SENTIMENT_MODEL)
    elapsed = time.time() - start
    top = max(results, key=lambda r: r.score)
    return top.label, elapsed


def compare_sentiment():
    print("=== Sentiment: OpenAI vs Hugging Face ===\n")
    print(f"  OpenAI model: {OPENAI_SENTIMENT_MODEL}")
    print(f"  HF model:     {HF_SENTIMENT_MODEL}\n")
    print(f"  {'Text':<55} {'OpenAI':<12} {'HF':<12} {'OpenAI ms':>10} {'HF ms':>8}")
    print("  " + "-" * 100)

    for text in SENTIMENT_TEXTS:
        oai_label, oai_t = openai_sentiment(text)
        hf_label,  hf_t  = hf_sentiment(text)
        oai_ms = int(oai_t * 1000)
        hf_ms  = int(hf_t  * 1000)
        match = "✓" if oai_label.upper() == hf_label.upper() else "✗"
        print(f"  {text[:52]!r:<55} {oai_label:<12} {hf_label:<12} {oai_ms:>10}ms {hf_ms:>6}ms {match}")


def openai_summarise(text: str) -> tuple[str, float]:
    start = time.time()
    resp = oai.chat.completions.create(
        model=OPENAI_SENTIMENT_MODEL,
        messages=[
            {"role": "system", "content": "Summarise the text in one sentence."},
            {"role": "user",   "content": text},
        ],
        temperature=0,
        max_tokens=60,
    )
    elapsed = time.time() - start
    return resp.choices[0].message.content.strip(), elapsed


def hf_summarise(text: str) -> tuple[str, float]:
    start = time.time()
    prompt = f"[INST] Summarise this text in one sentence:\n{text.strip()} [/INST]"
    result = hf.text_generation(
        prompt,
        model=HF_GENERATION_MODEL,
        max_new_tokens=80,
        temperature=0.1,
    )
    elapsed = time.time() - start
    summary = result.strip()
    if "[/INST]" in summary:
        summary = summary.split("[/INST]")[-1].strip()
    return summary, elapsed


def compare_summarisation():
    print("\n\n=== Summarisation: OpenAI vs Hugging Face ===\n")
    print(f"  Text: {SUMMARISE_TEXT[:80].strip()}...\n")

    oai_summary, oai_t = openai_summarise(SUMMARISE_TEXT)
    hf_summary,  hf_t  = hf_summarise(SUMMARISE_TEXT)

    print(f"  OpenAI ({int(oai_t*1000)}ms):  {oai_summary}")
    print(f"  HF     ({int(hf_t*1000)}ms):  {hf_summary}")


def tradeoff_table():
    print("\n\n=== When to Use Each ===\n")
    rows = [
        ("Factor",              "OpenAI API",                   "HF Open Source"),
        ("Cost at scale",       "$$$ per token",                "Fixed infra cost"),
        ("Privacy",             "Data sent to OpenAI",          "Data stays local"),
        ("Customisation",       "Prompt only",                  "Fine-tune weights"),
        ("Ease of use",         "Very easy",                    "Moderate setup"),
        ("Model quality",       "Best in class",                "Close for many tasks"),
        ("Uptime dependency",   "Vendor dependent",             "You control it"),
        ("On-device",           "No",                           "Yes (small models)"),
    ]
    for row in rows:
        print(f"  {row[0]:<22} {row[1]:<30} {row[2]}")


if __name__ == "__main__":
    if not os.getenv("HF_TOKEN"):
        print("HF_TOKEN not set — skipping HF comparisons.")
        tradeoff_table()
    else:
        compare_sentiment()
        compare_summarisation()
        tradeoff_table()
