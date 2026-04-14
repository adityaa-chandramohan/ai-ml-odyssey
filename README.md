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
| 01 | Intro to LLMs + OpenAI API | 🟡 In Progress |
| 02 | Prompt Engineering | ⬜ Not Started |
| 03 | AI Safety & Ethics | ⬜ Not Started |
| 04 | Open Source AI + Hugging Face | ⬜ Not Started |
| 05 | Embeddings & Vector Databases | ⬜ Not Started |
| 06 | AI Agents | ⬜ Not Started |

## Structure

```
01-intro-llm-apis/
  notes.md          ← concept notes
  exercises/        ← one .py file per exercise
```

## Setup

```bash
pip install openai tiktoken numpy python-dotenv
```

Create a `.env` at the repo root:
```
OPENAI_API_KEY=sk-...
```
