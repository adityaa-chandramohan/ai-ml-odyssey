# AI Engineer Roadmap

Working through [roadmap.sh/ai-engineer](https://roadmap.sh/ai-engineer) step by step.

> An AI Engineer uses pre-trained models and existing AI tools to build products — without training models from scratch.

## Background

QA Lead with 8+ years in software testing, triple cloud certified, working in GenAI tooling (LLM eval, multi-agent systems). Transitioning into AI Engineering by building on what I already know about LLMs from the outside — now going deep on the internals.

## Coding Labels

| Label | Meaning |
|-------|---------|
| `[self]` | Written independently |
| `[vibe]` | AI-assisted |
| `[hybrid]` | Started with vibe, heavily modified |

## Progress

| Step | Topic | Status |
|------|-------|--------|
| 01 | Intro to LLMs + OpenAI API | ✅ Done |
| 02 | Prompt Engineering | ✅ Done |
| 03 | AI Safety & Ethics | ✅ Done |
| 04 | Open Source AI + Hugging Face | ✅ Done |
| 05 | Embeddings & Vector Databases | ✅ Done |
| 06 | AI Agents | ✅ Done |

## Structure

```
NN-topic/
  notes.md          ← concept notes
  exercises/        ← one .py file per exercise
```

## Setup

```bash
pip install openai tiktoken numpy python-dotenv
pip install transformers torch huggingface_hub   # step 04
pip install chromadb                              # step 05
```

Create a `.env` at the repo root:
```
OPENAI_API_KEY=sk-...
```
