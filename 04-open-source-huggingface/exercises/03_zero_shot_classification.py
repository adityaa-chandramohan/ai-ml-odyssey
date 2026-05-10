"""
Exercise 03 — Zero-Shot Classification
========================================
Roadmap step: Open Source AI > Hugging Face > Zero-shot classification

Zero-shot classification lets you classify text into categories you define
at inference time — no fine-tuning required.

Model: facebook/bart-large-mnli (~1.6 GB download on first run)

Setup:
    pip install transformers torch python-dotenv

Run:
    python 03_zero_shot_classification.py
"""

from transformers import pipeline

classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

SUPPORT_TICKETS = [
    "My invoice shows the wrong amount. I was charged twice.",
    "The app crashes every time I try to upload a photo.",
    "How do I change my account password?",
    "I've been waiting 2 weeks for my order to arrive.",
    "Can you add dark mode to the mobile app?",
    "The API returns a 500 error when I call the /users endpoint.",
]

NEWS_SNIPPETS = [
    "The Federal Reserve raised interest rates by 25 basis points.",
    "Scientists discover potential new treatment for Alzheimer's disease.",
    "The championship game ended in a dramatic overtime victory.",
    "A 6.8 magnitude earthquake struck the coastal region.",
    "Tech giant reports record quarterly earnings, stock surges 12%.",
    "New climate agreement signed by 40 nations at the summit.",
]

CUSTOMER_REVIEWS = [
    "This is literally life-changing. I cannot imagine my morning without it.",
    "It stopped working after 3 days. Complete waste of money.",
    "Pretty good but wish the battery lasted longer.",
    "Amazing build quality and the design is gorgeous.",
    "Misleading product description. What arrived is totally different.",
]


def classify_support_tickets():
    categories = ["billing", "technical issue", "account management", "shipping", "feature request"]

    print("=== Support Ticket Routing ===")
    print(f"Categories: {categories}\n")

    for ticket in SUPPORT_TICKETS:
        result = classifier(ticket, candidate_labels=categories)
        top_label = result["labels"][0]
        top_score = result["scores"][0]
        print(f"  Ticket: {ticket[:65]!r}")
        print(f"  Route → {top_label}  ({top_score:.2%})\n")


def classify_news():
    categories = ["finance", "health", "sports", "natural disaster", "technology", "politics"]

    print("=== News Article Categorisation ===")
    print(f"Categories: {categories}\n")

    for snippet in NEWS_SNIPPETS:
        result = classifier(snippet, candidate_labels=categories)
        top3 = list(zip(result["labels"][:3], result["scores"][:3]))
        print(f"  {snippet[:70]!r}")
        for label, score in top3:
            bar = "█" * int(score * 20)
            print(f"    {label:<20} {bar:<20} {score:.1%}")
        print()


def multi_label_classification():
    sentiments = ["positive", "negative", "constructive criticism"]

    print("=== Multi-Label Intent Detection ===")
    print("(multi_label=True allows multiple labels above threshold)\n")

    for review in CUSTOMER_REVIEWS:
        result = classifier(review, candidate_labels=sentiments, multi_label=True)
        detected = [(l, s) for l, s in zip(result["labels"], result["scores"]) if s > 0.4]
        print(f"  Review: {review[:65]!r}")
        if detected:
            for label, score in detected:
                print(f"    ✓ {label}  ({score:.1%})")
        else:
            print("    (no label exceeded 40% threshold)")
        print()


if __name__ == "__main__":
    classify_support_tickets()
    classify_news()
    multi_label_classification()
