"""
Exercise 02 — Local Inference with transformers.pipeline
=========================================================
Roadmap step: Open Source AI > Hugging Face > transformers library

Runs small models locally (no API key needed — models download on first run).

Models used (CPU-friendly, under 500MB total):
  - distilbert-base-uncased-finetuned-sst-2-english (~260MB)  — sentiment
  - facebook/bart-large-mnli (~1.6GB)                          — zero-shot (optional)

Setup:
    pip install transformers torch python-dotenv

Run:
    python 02_local_pipeline.py
"""

from transformers import pipeline

REVIEWS = [
    "The noise cancelling is incredible, best headphones I've owned.",
    "Stopped working after two weeks. Terrible quality control.",
    "Decent for the price but nothing exceptional.",
    "Battery life is outstanding — 30 hours easily.",
    "Customer support was useless when I had a problem.",
]

CODE_SNIPPETS = [
    "def add(a, b): return a + b",
    "SELECT * FROM users WHERE id = '1' OR '1'='1'",
    "for i in range(len(lst)): print(lst[i])",
]


def demo_sentiment():
    print("=== Sentiment Analysis (local) ===")
    print("Loading distilbert-base-uncased-finetuned-sst-2-english...\n")

    classifier = pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    )

    results = classifier(REVIEWS)
    for review, result in zip(REVIEWS, results):
        label = result["label"]
        score = result["score"]
        print(f"  [{label:<8} {score:.2f}]  {review[:60]}")


def demo_fill_mask():
    print("\n\n=== Fill-Mask (BERT) ===")
    print("Model: distilbert-base-uncased\n")

    filler = pipeline("fill-mask", model="distilbert-base-uncased")

    sentences = [
        "Machine learning is a subset of [MASK] intelligence.",
        "The best programming language for data science is [MASK].",
        "To improve model performance, collect more [MASK].",
    ]

    for sent in sentences:
        predictions = filler(sent)
        top3 = [(p["token_str"], round(p["score"], 3)) for p in predictions[:3]]
        print(f"  Sentence: {sent}")
        print(f"  Top 3:    {top3}\n")


def demo_ner():
    print("=== Named Entity Recognition ===")
    print("Model: dslim/bert-base-NER\n")

    ner = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")

    texts = [
        "Apple Inc. was founded by Steve Jobs in Cupertino, California.",
        "Elon Musk's company Tesla is headquartered in Austin, Texas.",
        "The Eiffel Tower in Paris attracts millions of visitors each year.",
    ]

    for text in texts:
        entities = ner(text)
        print(f"  Text: {text}")
        for ent in entities:
            print(f"    {ent['entity_group']:<12} {ent['word']!r}  (score={ent['score']:.2f})")
        print()


def demo_text_generation():
    print("=== Text Generation (GPT-2) ===")
    print("Model: gpt2\n")

    generator = pipeline("text-generation", model="gpt2")

    prompts = [
        "Artificial intelligence will change the way we",
        "The most important thing in machine learning is",
    ]

    for prompt in prompts:
        outputs = generator(
            prompt,
            max_new_tokens=40,
            num_return_sequences=2,
            do_sample=True,
            temperature=0.9,
            pad_token_id=50256,
        )
        print(f"  Prompt: {prompt!r}")
        for i, out in enumerate(outputs):
            continuation = out["generated_text"][len(prompt):]
            print(f"  [{i+1}] ...{continuation.strip()}")
        print()


if __name__ == "__main__":
    demo_sentiment()
    demo_fill_mask()
    demo_ner()
    demo_text_generation()
