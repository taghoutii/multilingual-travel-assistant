# Language ID and scope gate

Stage 1 identifies the message language with fastText `lid.176` (fr / en / ar; another language
with p ≥ 0.85 is "unsupported"). Stage 2 rejects off-topic messages with a One-Class SVM
(nu = 0.01, gamma = 8) on `paraphrase-multilingual-MiniLM-L12-v2` embeddings of the in-scope
training queries; its threshold was set to accept 97% of in-scope validation queries.

**Validation** = synthetic `val.jsonl` (286 in scope) + synthetic off-topic set (500, of which 51
are travel requests outside the 15 subcategories). It was used to tune the gate, so its numbers
are tuning numbers. **Test** = the 222 in-scope test queries + 180 off-topic MASSIVE queries
(12 non-travel scenarios × 3 languages). Language accuracy on the test set excludes MASSIVE,
whose labels follow the locale.

## Results

| Metric | Validation | Test |
|---|---|---|
| Language ID accuracy (%) | 99.7 | 98.2 |
| Other-language probe flagged unsupported (18 messages) | 18 / 18 | 18 / 18 |
| In-scope messages accepted (%) | 97.2 | 93.7 |
| Off-topic messages rejected (%) | 89.4 | 89.4 |
| Weakest language, in-scope accepted (%) | en 94.7 | en 84.7 |
| Weakest language, off-topic rejected (%) | ar 85.6 | ar 81.7 |
| Median latency, language ID / scope gate (ms, CPU) | 0.03 / 21 | 0.04 / 22 |

On the test set the 95% Wilson intervals are about ±1.5 points for language ID and ±3 to ±5
points for the two gate rates. Every breakdown (per language, style, request count, off-topic
kind, decision rule, the misclassified messages) is written by the evaluation script.

## Conclusions

- **Language ID is reliable.** No supported-language message was flagged as unsupported, and
  every message of the other-language probe was. The few errors are short French messages
  without accents ("meteo paris demain svp", "Assurance voyage ?") read as English.
- **The gate generalizes less well to in-scope test queries than to validation.** Acceptance
  drops from 97.2% to 93.7%, almost entirely in English (84.7%): casual payment, booking and
  contact-a-person requests that differ from the synthetic phrasing. French and Arabic stay
  above 97%.
- **Off-topic rejection is stable at 89.4%** but weakest on requests that look like orders or
  bookings: food takeaway (60%) and calendar (73%); 11 of the 19 misses are Arabic. Travel
  requests just outside the taxonomy (car rental, trains, taxis) are rejected only 33% of the time on
  validation: the gate separates travel from non-travel, not supported from unsupported travel.
- **Limits.** The off-topic test set covers 12 MASSIVE scenarios only, the probe has 18
  messages, and the in-scope test queries are model-generated.

---

Reproduce: `uv run --group ml python scripts/eval/eval_language_scope.py [--split test]`
(breakdowns in `outputs/language_scope/<split>.md`).
