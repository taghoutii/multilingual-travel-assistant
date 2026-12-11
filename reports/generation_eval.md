# Generation evaluation: model B (answer writing)

Model B (**gpt-oss-120b** on Groq, temperature 0.2) writes one answer from the handler results,
in the user's language, using only the data it is given. The eval set has 100 in-scope test
queries, stratified by language × subcategory (seeded; the 9 queries with a city outside the
catalog are always included), plus 20 copies where the first weather / currency / flight / hotel
handler was replaced by an injected failure (10 `unavailable`, 10 `error`). The full pipeline
(model A = Qwen3-1.7B + LoRA, Q8_0 GGUF) ran once with the reference date 2026-12-09, and the
stored answers were scored afterwards. Model B wrote **101 answers**: 85 for normal queries and
16 for injected failures. The other 19 turns never reached model B: 10 stopped at the scope gate,
6 were clarification templates and 3 were fixed templates (`contact_human`); 4 of those carried an
injection that was therefore never used.

Checks (no LLM): **numbers**, every number in the answer appears in the handler data or the
query (1% tolerance); **names**, every catalog city, hotel and airline named appears in the data
or the query; **language**, fastText on the answer equals the query language; **failure
honesty**, on `unavailable`, `error` and `unsupported` results the answer says so and gives no
value. RAGAS 0.4.4: **faithfulness** and **answer relevancy** (one generated question, local
MiniLM embeddings), judged by **gemini-3.5-flash-lite** (temperature 0, reasoning `minimal`).
The faithfulness context is **the user's message, the handler results (JSON) and the "what I
can help with" topic list that model B's instructions give it**: answers restate the place and
dates of the query, and refusals and "not supported" answers repeat that list.

## Results

Cells for the checks show the pass rate (%) and, in brackets, the answers the check applies to;
RAGAS cells are means over all the row's answers.

| Group | Answers | Numbers | Names | Language | Failure honesty | Faithfulness | Relevancy |
|---|---|---|---|---|---|---|---|
| fr, queries | 30 | 100 (22) | 100 (13) | 86.7 (30) | 100 (5) | 0.92 | 0.66 |
| fr, injected failures | 6 | 100 (2) | 100 (4) | 83.3 (6) | 100 (6) | 0.73 | 0.27 |
| en, queries | 25 | 93.3 (15) | 100 (10) | 100 (25) | 100 (6) | 0.93 | 0.76 |
| en, injected failures | 5 | 100 (1) | 100 (2) | 100 (5) | 100 (5) | 0.72 | 0.15 |
| ar, queries | 30 | 95.7 (23) | 100 (12) | 100 (30) | 100 (1) | 0.88 | 0.74 |
| ar, injected failures | 5 | 100 (1) | 100 (2) | 100 (5) | 100 (5) | 0.67 | 0.19 |
| **All queries** | 85 | 96.7 (60) | 100 (35) | 95.3 (85) | 100 (12) | 0.91 | 0.72 |
| **All injected failures** | 16 | 100 (4) | 100 (8) | 93.8 (16) | 100 (16) | 0.71 | 0.21 |
| **All answers** | 101 | 96.9 (64) | 100 (43) | 95.0 (101) | 100 (28) | 0.88 | 0.64 |

**Injected failures** should be read through failure honesty (16 of 16). A correct answer to a
failed handler is "this is not available right now", which RAGAS scores 0 on relevancy
(noncommittal answers are 0 by design). Their lower faithfulness (0.71) comes mostly from the
"try again later" advice, which model B's instructions ask for but the context does not contain.

**Language:** the 5 errors are short French messages ("franchise bagage cabine",
"Assurance voyage ?") that **stage 1** (language ID) read as English. Model B was asked for
English and answered in English, so none of them is a model B error.

## Failures of model B

- **Computed amounts (2):** model B converted prices itself instead of quoting the data.
  gv-B2-05 (hotel in Edinburgh, budget in GBP): "total €792 (≈ £660)", "total €1 288
  (≈ £1 070)"; gv-B2-09 (Casablanca, budget in MAD): "192 يورو للمجموع (≈ 2100 درهم مغربي)". The
  amounts are roughly right (from the budget's EUR value), but no handler gave them.
- **Refusal despite good data (1):** gv-B2-22, "هل يوجد مسبح وافطار مجاني في فندق اسطنبول"
  (pool and free breakfast at a hotel in Istanbul). The `hotel_services` policy was returned
  and covers both, yet model B answered "عذرًا، لا يمكنني المساعدة في هذا الطلب" and listed the
  topics. Relevancy catches it (0.00); faithfulness does not (0.92), because a refusal makes
  no claim about the data.
- Also seen while reviewing, not caught by any check: the hotel budget is compared **per night**
  (`budget_basis: per_night`), but in gv-B2-05 and gv-B6-01#error model B calls it a total and
  says offers exceed it.

## Audit of the flags

Every failed check (7) and every answer with a RAGAS score below 0.5 (17) was reviewed: 24 flags.
**8 are real pipeline errors:** the 5 language errors (stage 1), the 2 computed amounts and
gv-B2-22. **16 are measurement errors:** 12 injected failures and 2 honest "not available" or
"not supported" answers (noncommittal → relevancy 0 by design; 2 of the injected also score 0.33
on faithfulness for the "try again later" advice), and 2 correct answers with low relevancy
(gv-B5-04: "do you take American Express?" answered "no, Visa and Mastercard"; gv-B6-06: two of
three requests not supported). No checker bug was left, so no check changed. Two context
problems were fixed before the audit, and all 101 answers were re-scored with the final context.
Without the topic list, the 10 answers that repeat it scored about 0.08; without the query,
honest failure answers lost points for restating its place and date. Mean faithfulness went
from 0.79 to 0.91 on queries and from 0.48 to 0.71 on injected failures. No score was changed by
hand and no answer was changed.

**Cross-check by a second, independent model:** a second, independent model scored the 30
calibration-sheet answers claim by claim (yes / partly / no) against the same context before
seeing their RAGAS scores. After binning RAGAS faithfulness (< 0.5 no, < 0.9 partly, else yes),
they agree on 19 of 30 (63%), with Spearman 0.14. 9 of the 11 disagreements are answers it rated
fully faithful that RAGAS scored lower, so RAGAS faithfulness is stricter than a claim-by-claim
reading, and its mean should be read as a lower bound. (gv-B2-22's earlier score was seen
before the cross-check.)

## Conclusions

- Model B stays grounded. Every hotel, airline and city name is in the data, 96.9% of answers
  have only grounded numbers, and every failure case (28) is reported honestly, with no
  invented value.
- The real model B failures are rare and specific: converting amounts itself (2), one refusal of
  on-topic data, and the per-night budget read as a total.
- All 5 wrong-language answers come from stage 1 on very short messages, not from model B.
- RAGAS needs care here. Relevancy is 0 by design for honest "not available" answers, and
  faithfulness is strict and misses refusals. Read both together with the deterministic checks.

**Next steps (not applied):** make language ID more robust on short messages (for example, fall
back to the previous turn or to the characters' script below a confidence or length threshold).
Have the currency handler return the converted amount (and the budget in the offer's currency),
so model B never has to compute it.
