# Step 02 — Prompt Engineering

Source: [roadmap.sh/ai-engineer](https://roadmap.sh/ai-engineer)

---

## What is Prompt Engineering?

Prompt engineering is the practice of crafting inputs to a language model to reliably elicit the outputs you want. It's the primary lever AI Engineers have — before you reach for fine-tuning, exhausting your prompt options is almost always faster and cheaper.

Good prompts are:
- **Specific** — tell the model exactly what you want
- **Contextual** — give the model what it needs to know
- **Formatted** — use structure (roles, delimiters, examples) to reduce ambiguity

---

## Zero-Shot Prompting

A **zero-shot** prompt gives no examples — just an instruction.

```
Classify the sentiment of this review as POSITIVE, NEGATIVE, or NEUTRAL.

Review: "The food was cold and the service was slow."
```

Works surprisingly well for tasks the model has seen extensively during training. Fails on niche tasks or unusual output formats.

---

## Few-Shot Prompting

**Few-shot** prompting provides 1–5 input/output examples before the real query. This teaches the model the pattern in-context.

```
Classify sentiment as POSITIVE / NEGATIVE / NEUTRAL.

Review: "Amazing product!"       → POSITIVE
Review: "Completely broken."     → NEGATIVE
Review: "It arrived on time."    → NEUTRAL
Review: "The screen flickered."  → ???
```

### When to use few-shot
- Zero-shot produces the wrong format
- You need consistent output structure
- The task has a non-obvious decision boundary

### Shot count tradeoffs

| Shots | Tokens used | Typical improvement |
|-------|------------|---------------------|
| 0     | 0          | Baseline            |
| 1     | ~30–100    | Small-medium        |
| 3–5   | ~100–500   | Medium-large        |
| 10+   | ~500+      | Diminishing returns |

---

## Chain-of-Thought (CoT)

Chain-of-thought prompting tells the model to reason step-by-step before answering. This dramatically improves performance on multi-step reasoning, math, and logic tasks.

```
Q: Roger has 5 tennis balls. He buys 2 more cans of 3 balls each.
   How many tennis balls does he have now?

A: Let's think step by step.
   Roger starts with 5 balls.
   He buys 2 cans × 3 balls = 6 balls.
   Total = 5 + 6 = 11 balls.
```

**Zero-shot CoT** — append "Let's think step by step." and the model reasons before answering.

**Few-shot CoT** — provide examples that include the reasoning chain, not just the answer.

CoT is most useful when `temperature=0` (you want deterministic reasoning) and the task has a verifiable answer.

---

## Structured Output

Forcing the model to output JSON, CSV, or a schema makes downstream parsing trivial.

```python
system = """Extract the product name, price, and rating.
Respond ONLY with valid JSON in this format:
{"product": "...", "price": 0.00, "rating": 0.0}"""
```

Techniques:
- **Describe the schema** in the system prompt
- **Provide an example** of filled-in JSON
- **Validate and retry** — if parsing fails, send the parse error back and ask the model to fix it
- **Use `response_format={"type": "json_object"}`** with OpenAI models that support it

---

## Output Format Control

Beyond JSON — any structured format is possible:

| Format | Use case |
|--------|----------|
| JSON | API responses, structured data |
| Markdown | Documentation, user-facing content |
| CSV | Tabular data for import |
| XML | Legacy system integration |
| Plain enumerated list | Simple extraction tasks |

Key: always validate programmatically. Don't trust the format without checking.

---

## Prompt Iteration

Prompts degrade gracefully but fail on edge cases. Iteration process:

1. **Write** a minimal working prompt
2. **Test** on 10–20 diverse examples (including edge cases)
3. **Identify** failure modes — wrong format, wrong reasoning, hallucination
4. **Patch** the prompt — add constraints, examples, clarifications
5. **Repeat** until error rate is acceptable

Track prompt versions in code (constants, not hardcoded strings). Diff prompts like diffs.

---

## Common Prompt Patterns

### Persona / Role
```
You are a senior Python engineer with 10 years of experience.
Review this code for bugs and performance issues.
```

### Delimited Input
```
Summarise the following article. Do not include opinions.

---
{article_text}
---
```

### Step-by-Step Instruction
```
Do the following in order:
1. Extract all proper nouns from the text
2. Classify each as PERSON, PLACE, or ORGANISATION
3. Return a JSON array
```

### Output Primer
Start the assistant's response to steer format:
```python
messages = [
    {"role": "user", "content": "Extract names from: 'Alice met Bob in London.'"},
    {"role": "assistant", "content": '{"names": ['},  # primer
]
```

---

## Key Takeaways

- Start with zero-shot — it's often enough
- Add few-shot examples when format consistency matters
- Use CoT for any task requiring multi-step reasoning
- Always validate structured output programmatically
- Iterate on prompts with a test set, not just vibes
- Treat prompts as code — version them, diff them, test them
