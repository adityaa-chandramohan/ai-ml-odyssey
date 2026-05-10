"""
Exercise 01 — Hugging Face Inference API
==========================================
Roadmap step: Open Source AI > Hugging Face > Inference API

Uses the Hugging Face Inference API to run hosted models without
downloading weights locally.

Setup:
    pip install huggingface_hub python-dotenv
    Add HF_TOKEN=hf_... to your .env file

Run:
    python 01_hf_inference_api.py
"""

import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
client = InferenceClient(token=HF_TOKEN)

SENTIMENT_MODEL    = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
GENERATION_MODEL   = "mistralai/Mistral-7B-Instruct-v0.3"
TRANSLATION_MODEL  = "Helsinki-NLP/opus-mt-en-fr"

SAMPLE_TEXTS = [
    "I absolutely love this product, it exceeded all my expectations!",
    "The worst experience I have ever had with a company.",
    "It arrived on time and was exactly as described.",
]


def demo_text_classification():
    print("=== Text Classification (Sentiment) ===")
    print(f"Model: {SENTIMENT_MODEL}\n")

    for text in SAMPLE_TEXTS:
        results = client.text_classification(text, model=SENTIMENT_MODEL)
        top = max(results, key=lambda r: r.score)
        print(f"  Text:   {text[:60]!r}")
        print(f"  Label:  {top.label}  (score={top.score:.4f})")
        print()


def demo_text_generation():
    print("=== Text Generation ===")
    print(f"Model: {GENERATION_MODEL}\n")

    prompt = "Explain what a transformer neural network is in two sentences."
    result = client.text_generation(
        prompt,
        model=GENERATION_MODEL,
        max_new_tokens=100,
        temperature=0.3,
    )
    print(f"  Prompt: {prompt!r}")
    print(f"  Output: {result.strip()}\n")


def demo_translation():
    print("=== Translation (EN → FR) ===")
    print(f"Model: {TRANSLATION_MODEL}\n")

    sentences = [
        "Hello, how are you?",
        "The quick brown fox jumps over the lazy dog.",
        "Artificial intelligence is transforming every industry.",
    ]

    for sent in sentences:
        result = client.translation(sent, model=TRANSLATION_MODEL)
        translated = result.translation_text if hasattr(result, "translation_text") else str(result)
        print(f"  EN: {sent}")
        print(f"  FR: {translated}\n")


def demo_feature_extraction():
    print("=== Feature Extraction (Embeddings) ===")
    model = "sentence-transformers/all-MiniLM-L6-v2"
    print(f"Model: {model}\n")

    import numpy as np

    texts = ["The cat sat on the mat.", "A kitten rested on the rug.", "Stocks fell sharply today."]
    embeddings = [client.feature_extraction(t, model=model) for t in texts]

    def cosine(a, b):
        a, b = np.array(a).flatten(), np.array(b).flatten()
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    print(f"  Dims: {len(embeddings[0]) if isinstance(embeddings[0][0], float) else len(embeddings[0][0])}")
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a = embeddings[i][0] if isinstance(embeddings[i][0], list) else embeddings[i]
            b = embeddings[j][0] if isinstance(embeddings[j][0], list) else embeddings[j]
            sim = cosine(a, b)
            print(f"  sim({i+1},{j+1}) = {sim:.4f}  |  {texts[i][:30]!r} ↔ {texts[j][:30]!r}")


if __name__ == "__main__":
    if not HF_TOKEN:
        print("Set HF_TOKEN in your .env file to use the Inference API.")
        print("Get your token at https://huggingface.co/settings/tokens")
        raise SystemExit(1)

    demo_text_classification()
    demo_text_generation()
    demo_translation()
    demo_feature_extraction()
