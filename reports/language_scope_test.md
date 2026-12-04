# Language ID and scope gate: test

Rates with Wilson 95% intervals. Test = every file in data/test/. Language accuracy excludes MASSIVE (its labels follow the locale).

Records: 180 (0 in scope, 180 off topic).

## Language ID

fastText `lid.176.ftz`, unsupported if another language has p >= 0.85.

Accuracy (supported-language messages): n/a

Wrongly flagged as unsupported: n/a

**Accuracy per language**

| group | rate [95% CI] (hits/n) |
|---|---|

**Accuracy per style**

| group | rate [95% CI] (hits/n) |
|---|---|

**Accuracy per decision rule**

| rule | rate [95% CI] (hits/n) |
|---|---|

Other-language probe (18 messages in es/de/it/pt/tr/nl/ru/fa/ur/zh/ja): detected as unsupported 100.0% [82.4, 100.0] (18/18)

## Scope gate

One-Class SVM (nu=0.01, gamma=8.0) on `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` embeddings of 1646 in-scope training queries; threshold -0.0148 (target in-scope acceptance 0.97).

In-scope accepted: n/a

Off-topic rejected: 89.4% [84.1, 93.1] (161/180)

**In-scope accepted per language**

| group | rate [95% CI] (hits/n) |
|---|---|

**In-scope accepted per request count**

| requests | rate [95% CI] (hits/n) |
|---|---|

**In-scope accepted per style**

| group | rate [95% CI] (hits/n) |
|---|---|

**Off-topic rejected per language**

| group | rate [95% CI] (hits/n) |
|---|---|
| ar | 81.7% [70.1, 89.4] (49/60) |
| en | 96.7% [88.6, 99.1] (58/60) |
| fr | 90.0% [79.9, 95.3] (54/60) |

**Off-topic rejected per kind**

| kind | rate [95% CI] (hits/n) |
|---|---|
| alarm | 86.7% [62.1, 96.3] (13/15) |
| audio | 93.3% [70.2, 98.8] (14/15) |
| calendar | 73.3% [48.0, 89.1] (11/15) |
| cooking | 93.3% [70.2, 98.8] (14/15) |
| email | 93.3% [70.2, 98.8] (14/15) |
| iot | 86.7% [62.1, 96.3] (13/15) |
| lists | 93.3% [70.2, 98.8] (14/15) |
| music | 100.0% [79.6, 100.0] (15/15) |
| news | 100.0% [79.6, 100.0] (15/15) |
| play | 93.3% [70.2, 98.8] (14/15) |
| social | 100.0% [79.6, 100.0] (15/15) |
| takeaway | 60.0% [35.7, 80.2] (9/15) |

Off-topic accepted (highest scores):

| score | lang | text |
|---|---|---|
| -0.0123 | ar | شغل لي أشهر أغاني السنة اللي فاتت |
| -0.0128 | ar | وجبات جاهزة |
| -0.0134 | ar | ايش القوائم اللي عندي على المذكرة |
| -0.0135 | fr | commande un repas à emporter |
| -0.0141 | fr | vite |
| -0.0145 | fr | supprimer le dîner de ce soir avec shelly |
| -0.0146 | ar | سلام أبغى أقفل فيش wemo حقي |
| -0.0146 | fr | j'ai besoin de commander de la nourriture chez papa john's |
| -0.0147 | ar | طلبي |
| -0.0147 | en | remind me to start getting ready by five p. m. please |
| -0.0147 | ar | أوللي ممكن لو سمحت تسويلي قهوة كريمية |
| -0.0147 | ar | أرسل email على majid at hotmail dot com |
| -0.0147 | ar | مطعم شوربة دجاج غداء |
| -0.0147 | ar | أنا أي اشعارات |
| -0.0147 | ar | برغر الكوك |

## Latency (CPU, one message at a time)

| stage | p50 ms | p95 ms |
|---|---|---|
| language ID | 0.07 | 0.12 |
| scope gate (embedding + SVM) | 20.5 | 36.8 |
