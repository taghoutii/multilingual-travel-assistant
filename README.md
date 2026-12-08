# Demo Travel Agency — multilingual travel assistant

A text-to-text assistant for a fictional travel agency that answers in French, English and Arabic.
It splits a message into up to three requests, calls the matching data sources, and writes one
answer grounded in that data. Query understanding runs on a fine-tuned 1.7B model, quantized
and served on CPU; the benchmark compares it with prompting, a large API model and a classifier.

## Architecture

```mermaid
flowchart LR
    M[Message] --> L[Language ID<br/>fastText]
    L --> G{Scope gate<br/>One-Class SVM}
    G -- off-topic --> R[Refusal template]
    G -- in scope --> U[Understanding<br/>model A]
    U --> N[Normalization<br/>dates, places, currencies]
    N --> D{Dialogue state}
    D -- missing info --> C[Clarification template]
    D --> H[Handlers in parallel<br/>weather, currency, flights,<br/>hotels, policies, knowledge]
    H --> B[Generation<br/>model B]
    B --> A[Answer]
```

- **Model A** turns the message into 1 to 3 requests (15 subcategories + slots). It is
  Qwen3-1.7B + LoRA, merged and quantized to **Q8_0 GGUF**, run with llama.cpp on CPU with
  JSON-schema constrained decoding. An invalid output is retried once with the error, then
  handed to gpt-oss-120b. The model is public on Hugging Face,
  [`pinatcha/travel-agent-qwen3-gguf`](https://huggingface.co/pinatcha/travel-agent-qwen3-gguf),
  and the app downloads it at a pinned revision.
- **Model B** is gpt-oss-120b on Groq: one answer from the handler results only, in the user's
  language.
- Model A can also run on gpt-oss-120b through the API
  (`understanding.backend: gpt_oss` in [configs/settings.yaml](configs/settings.yaml)).

## Results

| Stage | Test result | Report |
|---|---|---|
| Language ID | 98.2% accuracy | [language_scope.md](reports/language_scope.md) |
| Scope gate | 93.7% of in-scope messages accepted, 89.4% of off-topic messages rejected | [language_scope.md](reports/language_scope.md) |
| Understanding | Qwen3-1.7B + LoRA ties gpt-oss-120b (full parse 91.9% vs 90.1%, difference within noise) and beats its prompted base (64.0%) | [benchmark.md](reports/benchmark.md) |
| Quantization | Q8_0 on CPU gives the same test metrics as the fp16 LoRA, median 3.1 s per message (laptop CPU, 4 cores); Q4_K_M is faster (1.9 s) but loses 4.5 points of full parse | [benchmark.md](reports/benchmark.md) |

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) (Python 3.11 is installed by uv if missing).
llama-cpp-python comes as a prebuilt CPU wheel, so no compiler is needed.

```bash
uv sync --group ml
cp .env.example .env       # GROQ_API_KEY (model B, fallback), OPENWEATHER_API_KEY, EXCHANGERATE_API_KEY
uv run --group ml python scripts/data/download_models.py --embeddings
uv run --group ml python scripts/train/train_scope_gate.py   # needs data/synthetic/ (not committed)
```

Web demo (FastAPI + Gradio), then open http://127.0.0.1:8000/ui:

```bash
uv run --group ml uvicorn travel_agent.serving.api:app --port 8000
```

The first start downloads the GGUF (1.7 GB) and the Qwen tokenizer; loading then takes under a
minute, including one warm-up generation. Terminal chat with the per-stage trace (`--backend
gpt_oss` to use the API for model A):

```bash
uv run --group ml python scripts/chat.py
```

To rebuild the GGUF from the base model and the LoRA adapter:
`uv run --group ml --group export python scripts/export/export_gguf.py`.

## Data

- Training and validation data are synthetic ([DATA.md](DATA.md)).
- The main test set was generated with Gemini; its labels were reviewed by automated checks and an
  automated label review following the [annotation guide](docs/annotation_guide.md), with
  ambiguous cases decided by the author.
- Off-topic test queries come from [MASSIVE](https://github.com/alexa/massive) (FitzGerald et al.,
  2022), released by Amazon under the CC BY 4.0 license.

## Limitations

- The test set is model-generated rather than written by real users (see Data).
- Questions outside the 15 supported subcategories are not handled (the assistant declines them),
  and travel requests just outside them (car rental, trains, taxis) often pass the scope gate.
- The scope gate is weaker on casual English in-scope messages and Arabic off-topic messages.
- Destinations are limited to a fixed catalog of 32 cities.
- Model A takes about 3 s per message on a laptop CPU and needs about 2.5 GB of memory; answers
  still depend on the Groq API (model B), whose free tier limits the number of messages per day.
