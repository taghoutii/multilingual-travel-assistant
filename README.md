# Demo Travel Agency — multilingual travel assistant

A text-to-text assistant for a fictional travel agency that answers in French, English and Arabic.
It splits a message into up to three requests, calls the matching data sources, and writes one
answer grounded in that data. The understanding step compares a small fine-tuned open model with
prompting, a large API model and a classifier.

Status: work in progress.

## Architecture

1. **Language ID**: fastText `lid.176`, restricted to fr / en / ar.
2. **Scope gate**: One-Class SVM on multilingual sentence embeddings; off-topic messages get a
   reply listing what the assistant can help with.
3. **Understanding**: Qwen3-1.7B + LoRA with JSON-schema constrained decoding → 1 to 3 requests
   (subcategory + entities); one retry, then a gpt-oss-120b fallback. The demo currently runs
   gpt-oss-120b instead (`understanding.backend: gpt_oss`), see Limitations.
4. **Normalization**: dates (fr / en / ar) to ISO, places to a 32-city catalog, currencies to ISO 4217.
5. **Dialogue state**: per-session slots carried over between turns; clarification questions for
   missing information.
6. **Router**: subcategory → handler (`configs/taxonomy.yaml`, 15 subcategories).
7. **Handlers** (in parallel): weather (OpenWeatherMap), currency (ExchangeRate-API), fictional
   flights and hotels, agency policy documents, general destination knowledge.
8. **Generation**: gpt-oss-120b writes one answer from the handler results only, in the user's
   language.
9. **UI**: Gradio chat on FastAPI.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) (Python 3.11 is installed by uv if missing).

```bash
uv sync                    # add --group ml for embeddings, local models and training
cp .env.example .env       # API keys

uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest

uv run --group ml python scripts/data/download_models.py --embeddings
uv run --group ml python scripts/train/train_scope_gate.py
uv run --group ml python scripts/eval/eval_language_scope.py --split test
uv run python scripts/eval/predict_understanding.py --contender gpt_oss --data <jsonl>
```

LoRA and XLM-R training and the local predictions run in the Kaggle notebooks (`notebooks/`, T4 GPU).

Run the web demo (FastAPI + Gradio chat, real API calls), then open http://127.0.0.1:8000/ui:

```bash
uv run --group ml uvicorn travel_agent.serving.api:app --port 8000
```

`POST /chat` takes `{"session_id", "message"}` and returns `{"reply", "language", "trace"}`;
`GET /health` reports the model A backend. Turns are logged to `logs/turns.jsonl` (switch:
`serving.turn_log` in `configs/settings.yaml`).

Chat with the pipeline in the terminal, with the per-stage trace (real API calls):

```bash
uv run --group ml python scripts/chat.py [--backend qwen_lora|gpt_oss]
```

## Results

| Stage | Test result | Report |
|---|---|---|
| Language ID | 98.2% accuracy | [language_scope_test.md](reports/language_scope_test.md) |
| Scope gate | 93.7% of in-scope messages accepted, 89.4% of off-topic messages rejected | [language_scope_test.md](reports/language_scope_test.md) |
| Understanding | benchmark of the four contenders: to come | — |

## Data

- Training and validation data are synthetic ([DATA.md](DATA.md)).
- The main test set was generated with Gemini; its labels were reviewed by automated checks and an
  automated label review following the [annotation guide](docs/annotation_guide.md), with
  ambiguous cases decided by the author.
- Off-topic test queries come from [MASSIVE](https://github.com/alexa/massive) (FitzGerald et al.,
  2022), released by Amazon under the CC BY 4.0 license.

## Limitations

- The test set is model-generated rather than written by real users (see Data).
- Questions outside the 15 supported subcategories are not handled (the assistant declines them).
  Travel requests just outside them (car rental, trains, buses, taxis, cruises) are often not
  recognized as off-topic by the scope gate.
- The scope gate is weaker on English in-scope messages (84.7% accepted: casual payment and
  contact-a-person requests) and on Arabic off-topic messages (81.7% rejected: food-ordering and
  calendar requests); see [the test report](reports/language_scope_test.md).
- Destinations are limited to a fixed catalog of 32 cities.
- The production design for understanding is Qwen3-1.7B + LoRA (`understanding.backend:
  qwen_lora`), but with transformers on CPU in fp32 it takes 33–45 s per message (about 8.4 GB of
  memory), too slow for an interactive demo. The demo therefore uses gpt-oss-120b through the API
  (`gpt_oss`). A quantized GGUF export served with llama.cpp is planned to bring the local model
  back.

## Project layout

```
configs/     taxonomy, destination catalog, settings, training settings, templates
prompts/     understanding prompts
data/        policies/, mocks/, lookups/ (committed); synthetic/ and test/ (not committed)
docs/        annotation guide
src/travel_agent/
  core/  gate/  understanding/  normalization/  datasets/  eval/  handlers/  pipeline/
scripts/     data/, train/, eval/ command-line entry points
notebooks/   Kaggle training and prediction notebooks
reports/     generated evaluation reports
tests/       unit tests (offline: every HTTP and LLM call is mocked)
```
