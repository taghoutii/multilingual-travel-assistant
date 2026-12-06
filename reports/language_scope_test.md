# Language ID and scope gate: test

Language ID (fastText, fr/en/ar) and scope gate (One-Class SVM, nu=0.01, gamma=8.0, threshold -0.0147) on the held-out test files.

Language ID accuracy 98.2% (218/222); in-scope accepted 93.7% (208/222); off-topic rejected 89.4% (161/180).

Lowest by language: in-scope acceptance en 84.7% (61/72); off-topic rejection ar 81.7% (49/60).

Rates with Wilson 95% intervals. Test = the test files in data/test/ (generated_validated, human, massive_off_topic). Language accuracy excludes MASSIVE (its labels follow the locale).

Records: 402 (222 in scope, 180 off topic).

## Language ID

fastText `lid.176.ftz`, unsupported if another language has p >= 0.85.

Accuracy (supported-language messages): 98.2% [95.5, 99.3] (218/222)

Wrongly flagged as unsupported: 0.0% [0.0, 1.7] (0/222)

**Accuracy per language**

| group | rate [95% CI] (hits/n) |
|---|---|
| ar | 100.0% [95.2, 100.0] (76/76) |
| en | 100.0% [94.9, 100.0] (72/72) |
| fr | 94.6% [86.9, 97.9] (70/74) |

**Accuracy per decision rule**

| rule | rate [95% CI] (hits/n) |
|---|---|
| best_supported | 50.0% [9.5, 90.5] (1/2) |
| top | 98.6% [96.1, 99.5] (217/220) |

Other-language probe (18 messages in es/de/it/pt/tr/nl/ru/fa/ur/zh/ja): detected as unsupported 100.0% [82.4, 100.0] (18/18)

Errors:

| gold | predicted | fastText top | text |
|---|---|---|---|
| fr | en | id 0.01 | franchise bagage cabine |
| fr | en | en 0.36 | frais modification date vol |
| fr | en | en 0.31 | meteo paris demain svp |
| fr | en | en 0.53 | Assurance voyage ? |

## Scope gate

One-Class SVM (nu=0.01, gamma=8.0) on `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` embeddings of 1639 in-scope training queries; threshold -0.0147 (target in-scope acceptance 0.97).

In-scope accepted: 93.7% [89.7, 96.2] (208/222)

Off-topic rejected: 89.4% [84.1, 93.1] (161/180)

**In-scope accepted per language**

| group | rate [95% CI] (hits/n) |
|---|---|
| ar | 97.4% [90.9, 99.3] (74/76) |
| en | 84.7% [74.7, 91.2] (61/72) |
| fr | 98.6% [92.7, 99.8] (73/74) |

**In-scope accepted per request count**

| requests | rate [95% CI] (hits/n) |
|---|---|
| 1 | 92.3% [87.5, 95.4] (168/182) |
| 2 | 100.0% [80.6, 100.0] (16/16) |
| 3 | 100.0% [86.2, 100.0] (24/24) |

**In-scope accepted, out-of-catalog city**

| out of catalog | rate [95% CI] (hits/n) |
|---|---|
| False | 93.4% [89.3, 96.0] (199/213) |
| True | 100.0% [70.1, 100.0] (9/9) |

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

In-scope rejected (lowest scores):

| score | lang | text |
|---|---|---|
| -0.0151 | en | early checkin available tmrw? and free parking pls |
| -0.0151 | en | what docs do i need for uk visa pls |
| -0.0151 | en | can i pay w paypal or apple pay pls |
| -0.0150 | en | How to book? |
| -0.0150 | en | Can you transfer me to a live representative? I need help from a person. |
| -0.0150 | fr | vol tunis nice 15/02 aller retour 22/02 svp 1 pers |
| -0.0150 | en | need to talk to a real person asap whats ur phone num |
| -0.0150 | en | pls convert 1200 canadian dollars to jpy thx |
| -0.0149 | ar | هل تقدمون خدمة تحويل الين الياباني؟ |
| -0.0148 | en | must see places los angeles pls |
| -0.0148 | en | I want to contact un conseiller humain, what are your customer service hours? |
| -0.0148 | en | exchange rate euro to turkish lira |
| -0.0148 | ar | التواصل مع خدمة العملاء |
| -0.0148 | en | May I speak with a human agent, or could you share Demo Travel Agency's customer support email and phone number? |

Off-topic accepted (highest scores):

| score | lang | text |
|---|---|---|
| -0.0123 | ar | شغل لي أشهر أغاني السنة اللي فاتت |
| -0.0128 | ar | وجبات جاهزة |
| -0.0133 | ar | ايش القوائم اللي عندي على المذكرة |
| -0.0135 | fr | commande un repas à emporter |
| -0.0141 | fr | vite |
| -0.0145 | fr | supprimer le dîner de ce soir avec shelly |
| -0.0145 | ar | سلام أبغى أقفل فيش wemo حقي |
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
| language ID | 0.10 | 0.18 |
| scope gate (embedding + SVM) | 49.0 | 71.0 |
