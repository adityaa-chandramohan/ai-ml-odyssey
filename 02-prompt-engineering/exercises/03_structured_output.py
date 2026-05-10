"""
Exercise 03 — Structured Output (JSON Mode)
============================================
Roadmap step: Prompt Engineering > Prompt Techniques > Structured output

Run:
    python 03_structured_output.py
"""

import json
import re
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

PRODUCT_REVIEWS = [
    "Absolutely loved the Sony WH-1000XM5 headphones — crystal clear audio and ANC is top notch. "
    "Paid $350 and it's worth every cent. 5 stars.",

    "The MacBook Air M2 is fast but the 8GB RAM feels limiting for heavy multitasking. "
    "Picked it up for $1,099. Giving it 3 out of 5.",

    "Terrible experience with the Acme Widget Pro. Stopped working after 3 days. "
    "Cost $89 and now it's trash. Definitely 1 star.",
]

EXTRACT_SCHEMA = """{
  "product_name": "string",
  "sentiment": "POSITIVE | NEGATIVE | NEUTRAL",
  "price_usd": number or null,
  "rating": number (1-5) or null,
  "key_points": ["string", ...]
}"""

EXTRACTION_SYSTEM = f"""You are a product review parser.
Extract information from the review and return ONLY valid JSON matching this schema:

{EXTRACT_SCHEMA}

Rules:
- sentiment: infer from tone if not stated
- price_usd: extract as a number, null if not mentioned
- rating: normalise to 1-5, null if not mentioned
- key_points: 2-4 bullet-style strings summarising the reviewer's main points"""

NEWS_ARTICLES = [
    """OpenAI announced GPT-5 today, claiming a 40% improvement in reasoning benchmarks
    over GPT-4. CEO Sam Altman said the model will be available to ChatGPT Plus subscribers
    starting next month. Enterprise pricing has not been announced.""",

    """Scientists at MIT have developed a new battery technology that could triple the range
    of electric vehicles. The research, published in Nature Energy, uses a silicon-graphene
    anode that charges in under 10 minutes. Commercial production could begin within 5 years.""",
]

ARTICLE_SCHEMA = """{
  "headline": "string (max 10 words)",
  "category": "TECH | SCIENCE | BUSINESS | POLITICS | OTHER",
  "key_entities": ["string", ...],
  "summary": "string (1-2 sentences)",
  "sentiment": "POSITIVE | NEGATIVE | NEUTRAL"
}"""

ARTICLE_SYSTEM = f"""Extract structured data from the news article.
Return ONLY valid JSON matching this schema:

{ARTICLE_SCHEMA}"""


def parse_json_response(raw: str) -> dict | None:
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`")
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


def retry_if_invalid(user_input: str, system: str, max_retries: int = 2) -> dict:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user_input},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    raw = resp.choices[0].message.content

    for attempt in range(max_retries + 1):
        parsed = parse_json_response(raw)
        if parsed is not None:
            return parsed

        fix_resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user_input},
                {"role": "assistant", "content": raw},
                {"role": "user",   "content": f"That was invalid JSON. Error: parse failed. Please return valid JSON only."},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        raw = fix_resp.choices[0].message.content

    return {"error": "failed to parse after retries", "raw": raw}


def demo_review_extraction():
    print("=== Product Review Extraction ===\n")
    for review in PRODUCT_REVIEWS:
        result = retry_if_invalid(review, EXTRACTION_SYSTEM)
        print(f"Review: {review[:80]}...")
        print(json.dumps(result, indent=2))
        print()


def demo_article_extraction():
    print("=== News Article Extraction ===\n")
    for article in NEWS_ARTICLES:
        result = retry_if_invalid(article, ARTICLE_SYSTEM)
        print(f"Article: {article[:80]}...")
        print(json.dumps(result, indent=2))
        print()


def demo_json_mode_vs_prompt():
    prompt = "List 3 fruits with their approximate calorie counts per 100g."

    print("=== JSON mode vs plain prompt ===\n")

    plain = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    print("Without json_object mode:")
    print(plain.choices[0].message.content[:300])

    structured = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Respond with JSON only."},
            {"role": "user",   "content": prompt},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    print("\nWith json_object mode:")
    print(json.dumps(json.loads(structured.choices[0].message.content), indent=2))


if __name__ == "__main__":
    demo_review_extraction()
    demo_article_extraction()
    demo_json_mode_vs_prompt()
