"""
Exercise 04 — Exploring the Hugging Face Hub
==============================================
Roadmap step: Open Source AI > Hugging Face > Model Hub

Searches and inspects models on the Hub programmatically.

Setup:
    pip install huggingface_hub python-dotenv

Run:
    python 04_model_hub.py
"""

import os
from dotenv import load_dotenv
from huggingface_hub import HfApi, ModelCard, model_info

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
api = HfApi(token=HF_TOKEN)

TASKS_TO_EXPLORE = [
    "text-classification",
    "text-generation",
    "question-answering",
]


def search_top_models(task: str, limit: int = 5):
    print(f"\n  Task: {task}")
    models = list(api.list_models(
        task=task,
        sort="downloads",
        direction=-1,
        limit=limit,
    ))
    for i, m in enumerate(models, 1):
        downloads = getattr(m, "downloads", "?")
        likes = getattr(m, "likes", "?")
        print(f"    {i}. {m.id:<55}  ↓{downloads:>8}  ♥{likes:>6}")


def inspect_model_card(model_id: str):
    print(f"\n=== Model Card: {model_id} ===\n")
    try:
        card = ModelCard.load(model_id)
        content = card.content
        lines = content.split("\n")
        for line in lines[:40]:
            print(f"  {line}")
        if len(lines) > 40:
            print(f"\n  ... ({len(lines) - 40} more lines)")
    except Exception as e:
        print(f"  Could not load model card: {e}")


def inspect_model_metadata(model_id: str):
    print(f"\n=== Model Metadata: {model_id} ===\n")
    info = model_info(model_id)
    print(f"  ID:          {info.id}")
    print(f"  Author:      {getattr(info, 'author', 'N/A')}")
    print(f"  Downloads:   {getattr(info, 'downloads', 'N/A')}")
    print(f"  Likes:       {getattr(info, 'likes', 'N/A')}")
    print(f"  Tags:        {getattr(info, 'tags', [])[:8]}")
    print(f"  Language:    {getattr(info, 'language', 'N/A')}")
    print(f"  License:     {getattr(info, 'license', 'N/A')}")

    siblings = getattr(info, "siblings", [])
    if siblings:
        total_bytes = sum(getattr(f, "size", 0) or 0 for f in siblings)
        print(f"  Model size:  {total_bytes / 1e9:.2f} GB (approx)")
        print(f"  Files:       {len(siblings)}")


def compare_embedding_models():
    print("\n=== Embedding Model Comparison ===\n")
    candidates = [
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/all-mpnet-base-v2",
        "BAAI/bge-small-en-v1.5",
        "BAAI/bge-large-en-v1.5",
    ]

    print(f"  {'Model':<50} {'Downloads':>10}  {'Likes':>6}  {'License'}")
    print("  " + "-" * 85)
    for model_id in candidates:
        try:
            info = model_info(model_id)
            downloads = getattr(info, "downloads", "?")
            likes = getattr(info, "likes", "?")
            license_ = getattr(info, "license", "?")
            print(f"  {model_id:<50} {str(downloads):>10}  {str(likes):>6}  {license_}")
        except Exception as e:
            print(f"  {model_id:<50} ERROR: {e}")


if __name__ == "__main__":
    print("=== Top Models by Task ===")
    for task in TASKS_TO_EXPLORE:
        search_top_models(task)

    inspect_model_metadata("distilbert/distilbert-base-uncased-finetuned-sst-2-english")
    compare_embedding_models()
    inspect_model_card("distilbert/distilbert-base-uncased-finetuned-sst-2-english")
