# Demo Travel Agency — multilingual travel assistant

A text-to-text conversational assistant for a fictional travel agency, answering in French, English
and Arabic. It parses a travel request (possibly containing several sub-requests) into
structured data, calls external data sources, and writes one answer grounded in that data.

Status: work in progress.

## Setup

Requires [uv](https://docs.astral.sh/uv/) (Python 3.11 is installed by uv if missing).

```bash
uv sync
cp .env.example .env   
```

The `ml` dependency group (sentence-transformers, torch) is only needed for embedding-based
steps such as the data leakage check and the scope gate: `uv sync --group ml`.

## Checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

## Data

See [DATA.md](DATA.md). Useful commands:

```bash
uv run python scripts/data/build_lookups.py             # data/lookups/ from the configs
uv run python scripts/data/build_mocks.py               # fictional flights and hotels
uv run python scripts/data/fetch_massive.py             # off-topic test queries from MASSIVE
uv run --group ml python scripts/data/validate_data.py  # all dataset checks
```

Off-topic test queries come from [MASSIVE](https://github.com/alexa/massive) (FitzGerald et al.,
2022), released by Amazon under the CC BY 4.0 license.

## Language ID and scope gate

The first two pipeline stages pick the reply language (fastText `lid.176`, restricted to French,
English and Arabic) and decline requests outside the 15 subcategories (One-Class SVM on
multilingual sentence embeddings). Declined requests get a reply listing what the assistant can
help with, in the user's language (`configs/refusal_templates.yaml`).

```bash
uv run --group ml python scripts/data/download_models.py --embeddings  # models/ (git-ignored)
uv run --group ml python scripts/train/train_scope_gate.py              # models/scope_gate.joblib
uv run --group ml python scripts/eval/eval_language_scope.py            # reports/language_scope_val.md
uv run --group ml python scripts/eval/eval_language_scope.py --split test
```

## Query understanding

Stage 3 turns a message into 1 to 3 requests (subcategory + entities) as JSON. Four contenders are
compared on the same prompt and schema: Qwen3-1.7B prompted zero-shot, Qwen3-1.7B + LoRA,
gpt-oss-120b (Groq, reasoning effort `low`) and an XLM-R multi-label classifier (subcategories
only). Training and local predictions run in the Kaggle notebooks (`notebooks/`, T4 GPU).

```bash
uv run --group ml python scripts/train/train_lora.py --help
uv run --group ml python scripts/train/train_xlmr.py --help
uv run --group ml python scripts/eval/predict_understanding.py --contender qwen_lora --data <file>
uv run python scripts/eval/predict_understanding.py --contender gpt_oss --data <file>
```

Predictions are saved one line per query as they are produced (`outputs/predictions/`, with a
`.meta.json` run file). Running the same command again resumes the run. API calls are paced to
the provider's free-tier limits (`configs/settings.yaml`) and logged in `outputs/api_calls/`;
when a daily limit is reached the run stops (exit code 3) and is resumed the next day.

## Limitations

- The test set is model-generated rather than written by real users: test labels were generated
  with Gemini, reviewed by automated checks and an assisted label review following the annotation
  guide, with ambiguous cases decided by the author.
- Questions outside the 15 supported subcategories are not handled (the assistant declines them).
  Travel requests just outside them (car rental, trains, buses, taxis, cruises) are often not
  recognized as off-topic by the scope gate.
- On the test set (`reports/language_scope_test.md`), the scope gate accepts only 84.7% of English
  in-scope messages (61/72), against 97.4% for Arabic and 98.6% for French: casual or mixed-language
  payment and contact-a-person messages score just below the threshold. It rejects 81.7% of Arabic
  off-topic messages (49/60), against 96.7% for English and 90.0% for French: food-ordering and
  calendar requests get through. The threshold is tuned on validation only.
- Destinations are limited to a fixed catalog of 32 cities.
