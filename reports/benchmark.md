# Benchmark: model A (query understanding)

Model A turns a travel request into a `ParsedQuery`: 1 to 3 requests, each with a subcategory
(15 classes) and its slots, with dates kept as raw spans. Four contenders: **XLM-R base**
fine-tuned as a multi-label classifier (subcategories only, threshold 0.45 tuned on validation);
**Qwen3-1.7B** prompted zero-shot; **Qwen3-1.7B + LoRA** (r = 16, all attention and MLP
projections, loss on the JSON tokens only); and **gpt-oss-120b** on Groq, zero-shot with
**reasoning effort `low`**. The three generative models share one prompt and output schema.

The Qwen models use **token-level JSON-schema constrained decoding (on)** (xgrammar, greedy) and
ran on one **NVIDIA T4 (Kaggle)**, transformers, fp16, batch size 1. gpt-oss-120b uses **JSON
mode** (`json_object`, no schema sent), and its output is checked after generation by the same
validator; its latency is measured from the client. Temperature 0, one raw attempt per query (no
retry, no fallback). The test set has 222 in-scope queries (76 ar, 74 fr, 72 en; 40 with several
requests; 9 with a city outside the catalog) from a single source, so there is no per-source
table. Entities are compared after normalization (catalog places, ISO currencies, ISO dates from
the reference date 2026-12-01). Intervals are 95% paired bootstrap (1,000 resamples, seed 42).

## Results

| Metric | XLM-R | Qwen prompted | Qwen + LoRA | gpt-oss-120b | Qwen + LoRA, Q4_K_M on CPU | Q8_0 on CPU |
|---|---|---|---|---|---|---|
| Subcategory micro F1 (%) | 89.8 | 83.1 | 98.6 | **99.3** | 96.9 | 98.6 |
| Slot F1 (%) | n/a | 76.4 | **97.6** | 95.1 | 94.3 | 97.6 |
| Full parse exact (%) | n/a | 64.0 | **91.9** | 90.1 | 87.4 | 91.9 |
| Median latency (ms) | 8 | 1,106 | 1,199 | 333 | 1,885 | 3,066 |

Slot F1 is micro-averaged over fields; full parse exact = the right requests with every slot
right.

The Q4_K_M drop on validation was −1.7 full parse [−3.5, −0.3], mostly on noisy or very short
messages. On the test set the drop is −4.5 [−7.7, −1.4]. Q4_K_M lost 4.5 points on test, so we
tried Q8_0, the standard near-lossless level, checked on validation first.

The LoRA's full parse is 1.8 points above gpt-oss-120b [−3.2, +7.2]; the intervals for
subcategory F1 (−0.7 [−2.1, +0.5]) and slot F1 (+2.5 [−0.4, +5.3]) also contain 0. Macro F1 is
within 1 point of micro F1 for every model. Exact label-set match is 96.8% for the LoRA and
98.2% for gpt-oss-120b. Only gpt-oss-120b produced an invalid output (1 of 222: a slot the
subcategory does not have); constrained decoding keeps both Qwen models at 0. Multi-request
structure (n = 40) is 97.5% for the LoRA, 95.0% for gpt-oss-120b and 35.0% for the prompted
base. Per language, the two leaders tie everywhere except French full parse (LoRA 91.9 vs
85.1), with intervals of ±6 to ±12 points.

![LoRA training](figures/training_lora.png)

*LoRA: training and validation loss, and unconstrained JSON validity. The run logged no
validation F1; validity was 285/286 on the full validation set at the end.*

![XLM-R training](figures/training_xlmr.png)

*XLM-R: loss and validation micro F1 (99.2 at the best epoch).*

## Conclusions

- **The fine-tuned 1.7B model ties gpt-oss-120b, and fine-tuning is what gets it there.** Every
  paired interval between the two contains 0. The same base model without fine-tuning trails
  by 15 to 28 points; constrained decoding keeps it valid, but valid output is not correct
  output.
- **The two models fail in different ways.** gpt-oss-120b breaks written prompt rules: in
  ranges like "du 12 au 19 avril" it writes `date_start: "12"` (5 queries), it sometimes leaves
  a shared slot out of the second request, and its one invalid output adds a forbidden slot.
  The LoRA's errors are habits from its training data: 8 of its 18 imperfect parses split a
  single agency question into two requests, and a few slots get filler values
  (`destination: "there"`). The first kind can be fixed in code downstream; the second needs
  better training data.
- **Synthetic validation is optimistic.** XLM-R falls from 99.2 micro F1 on synthetic
  validation to 89.8 on the test set (about 70 F1 on the agency classes): the validation set
  rewards fitting the generator's phrasing.
- **Latency favours the API.** gpt-oss-120b answers in 333 ms with no infrastructure; the LoRA
  takes about 1.2 s on a T4 but keeps the data in-house and has no quota.
- **Limits.** One test source of 222 model-generated queries; intervals of ±1 to ±3 points on
  subcategories and ±3 to ±6 on full parse cannot separate the two leaders; local and API
  latency were measured on different hardware.

---

Reproduce: `uv run python scripts/eval/run_benchmark.py` (all metrics with intervals, in
`outputs/benchmark/`) and `uv run --group report python scripts/eval/plot_training_curves.py
--mlruns <mlruns dirs>` (figures); quantized vs fp16 on the same queries:
`uv run python scripts/eval/compare_predictions.py --data <file> --reference <run> --candidate <run>`.
