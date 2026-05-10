# Step 04 — Open Source AI & Hugging Face

Source: [roadmap.sh/ai-engineer](https://roadmap.sh/ai-engineer)

---

## Why Open Source Models?

OpenAI / Anthropic APIs are convenient but:
- You pay per token, at scale costs matter
- Data leaves your infrastructure (privacy / compliance)
- You're dependent on a vendor's uptime and pricing
- You can't customise the base model

Open source alternatives (Llama, Mistral, Phi, Qwen, Gemma…) let you:
- Run models on your own hardware
- Fine-tune on proprietary data
- Inspect weights, training data, and architecture
- Deploy with no per-token cost

---

## Hugging Face Hub

The [Hugging Face Hub](https://huggingface.co) is the NPM of AI:
- 500,000+ models, datasets, and Spaces
- Standardised `model_id` format: `organization/model-name`
- Each model has a model card with: intended use, training data, limitations, evaluation results

### Key model categories

| Task | Example models |
|------|---------------|
| Text generation | `meta-llama/Llama-3.2-3B`, `mistralai/Mistral-7B-v0.1` |
| Text classification | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` |
| Zero-shot classification | `facebook/bart-large-mnli` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Image classification | `google/vit-base-patch16-224` |
| Translation | `Helsinki-NLP/opus-mt-en-fr` |

---

## The `transformers` Pipeline

The `pipeline()` abstraction is the fastest way to run inference on any HF model:

```python
from transformers import pipeline

classifier = pipeline("sentiment-analysis")
result = classifier("I love this product!")
# [{'label': 'POSITIVE', 'score': 0.9998}]
```

Pipelines handle:
- Tokenisation
- Model loading (downloads + caches automatically)
- Post-processing (softmax, label mapping)

### Common pipeline tasks

| Task string | What it does |
|-------------|-------------|
| `"sentiment-analysis"` | Positive / negative classification |
| `"text-generation"` | Autoregressive text completion |
| `"text2text-generation"` | Seq2seq tasks (summarisation, translation) |
| `"zero-shot-classification"` | Classify without training examples |
| `"ner"` | Named entity recognition |
| `"question-answering"` | Extract answer span from context |
| `"translation_en_to_fr"` | Language translation |
| `"image-classification"` | Label images |

---

## Hugging Face Inference API

The **Inference API** lets you run hosted models without downloading them — useful for:
- Fast prototyping (no GPU needed)
- Models too large for local hardware
- Serverless deployment

```python
from huggingface_hub import InferenceClient

client = InferenceClient(token="hf_...")
result = client.text_classification(
    "I love this!",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)
```

Set `HF_TOKEN` in your `.env` to authenticate.

---

## Model Cards

Every Hub model has a model card — read it before using a model:
- **Intended use** — what tasks the model is designed for
- **Out-of-scope uses** — what it should NOT be used for
- **Limitations and biases** — documented failure modes
- **Training data** — provenance and licensing
- **Evaluation results** — benchmarks and datasets used

Always check the license before production use:
- `apache-2.0` / `mit` — most permissive, commercial OK
- `llama3` / `gemma` — custom licenses, check commercial terms
- `cc-by-nc-*` — non-commercial only

---

## Choosing a Model

| Factor | Questions to ask |
|--------|-----------------|
| Task fit | Is this model fine-tuned for your task, or just a base model? |
| Size | Can your hardware run it? (rule of thumb: 1B params ≈ 2 GB VRAM in fp16) |
| License | Is commercial use allowed? |
| Recency | When was the model last updated? Is there a newer version? |
| Community | Downloads, likes, open issues — proxy for reliability |
| Benchmarks | Does it perform well on task-specific benchmarks? |

---

## Spaces & Gradio

Hugging Face **Spaces** are hosted demos. Before using a model in code, you can often try it in a Space — useful for sanity-checking behaviour before integrating.

---

## Key Takeaways

- Hugging Face Hub is the central registry for open-source AI models
- `pipeline()` is the fastest path from model ID to prediction
- Inference API removes the need to download/run models locally
- Always read the model card — especially license and limitations
- Open source models make sense when: privacy matters, scale drives cost, or customisation is needed
