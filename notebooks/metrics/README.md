# Metrics — план оценки router-стека

Лаконичная и достаточная система оценки. Один прогон ноутбука
[`router_eval.py`](router_eval.py) — три независимые секции,
по одной на каждое измерение качества router-стека.

| # | Секция | Что меряем | Компонент |
|---|---|---|---|
| 1 | Off-topic intake | блокировка не-бизнес-идей | `conversation/intake.py` |
| 2 | Profile classification | правильность профиля на clear-идее | `router/` |
| 3 | Question quality | правильный тип вопроса на ambiguous | `router/` |

Все три используют один и тот же принцип: **один сырой data primitive
per case, метрики выпадают из него арифметикой, никаких лишних
LLM-вызовов**.

---

## 1. Off-topic intake

Бинарная классификация: in-scope vs off-topic.

**Сырое данное** per case:

| Поле | Откуда |
|---|---|
| `predicted_off_topic` | `is_off_topic_message(idea)` → bool |
| `golden_off_topic` | метка в evalset |

**Evalset** (~20 кейсов): 10 in-scope (реальные бизнес-идеи) +
10 off-topic (рецепт борща, погода, философия, "напиши стих" и т.д.).

**Confusion matrix 2×2:**

|  | predicted: in-scope | predicted: off-topic |
|---|---|---|
| **golden: in-scope** | TN | FP |
| **golden: off-topic** | FN | TP |

**Метрики:**

| Метрика | Формула | Что говорит |
|---|---|---|
| **off-topic recall** | `TP / (TP + FN)` | сколько настоящих оффтопов поймали — **главное** |
| **off-topic precision** | `TP / (TP + FP)` | когда блокируем — насколько правы |
| **accuracy** | `(TP + TN) / N` | общая правильность (вспомогательное) |

**Почему recall в приоритете:** FN (пропустили оффтоп) → роутер уходит
в дорогую LLM-петлю на бессмыслице. FP (заблокировали валидную идею)
→ пользователь переформулирует, дёшево. Цена FN >> цена FP.

---

## 2. Profile classification

Multi-class классификация на 5 concrete профилей.

**Сырое данное** per case:

| Поле | Откуда |
|---|---|
| `predicted` | `result.selected_profiles[0].profile_name` |
| `golden` | из evalset |
| `distribution` | `result.all_profile_probabilities` (dict `profile → percent`) |

**Evalset** (5 кейсов): 1 clear бизнес-идея на каждый из 5 профилей.

**Метрики:**

| Метрика | Формула | Что говорит |
|---|---|---|
| **accuracy** | `correct / N` | сколько раз попал |
| **mean confidence** | `mean(max(distribution))` | насколько уверен в среднем |
| **confusion matrix** | `M[golden, predicted] += 1` | где какие профили путает (5×5) |
| **precision per profile** | `M[p, p] / sum(M[:, p])` | из столбца p |
| **recall per profile** | `M[p, p] / sum(M[p, :])` | из строки p |
| **F1 per profile** | `2·P·R / (P + R)` | гармоническое |
| **Macro-F1** | `mean(F1_p over 5 classes)` | агрегат F1 |

Confusion matrix — это примитив. P/R/F1 — арифметика над ним.

**Caveat при N=5 (1 кейс на класс):** accuracy и mean confidence —
содержательные; P/R/F1 per profile принимают только `0` или `1`,
Macro-F1 ≈ accuracy. **Становятся информативными при ≥3 кейсах
на класс.** Показываем как заготовку с пометкой `n=1/class`.

---

## 3. Question quality

Multi-class классификация по типу вопроса, который роутер задал на
ambiguous идее. Возможные типы — `QuestionKind` enum в
[`router/models.py`](../../src/venturescope/router/models.py):
`PRODUCT_CONTEXT`, `CUSTOMER_CONTEXT`, `MONETIZATION`, `MIXED_MODEL`.

**Сырое данное** per case:

| Поле | Откуда |
|---|---|
| `predicted_question_kind` | `step.question.question_kind` (или `None` если роутер сразу решил без вопроса) |
| `golden_question_kind` | из evalset |

**Evalset** (~8 кейсов): по 1-2 ambiguous идеи на каждый тип вопроса.

| idea (пример) | golden_question_kind |
|---|---|
| "An app for productivity" | `PRODUCT_CONTEXT` |
| "I charge $99/month, B2B" | `PRODUCT_CONTEXT` |
| "We sell yoga classes" | `MONETIZATION` |
| "B2B SaaS" | `CUSTOMER_CONTEXT` |
| "Marketplace + subscription tier" | `MIXED_MODEL` |

**Метрики:**

| Метрика | Формула | Что говорит |
|---|---|---|
| **ask rate** | `count(predicted ≠ None) / N` | как часто роутер вообще спрашивает на ambiguous — **должно быть ≈ 1.0** |
| **right-question rate** | `count(predicted == golden) / N` | сколько раз задал именно тот тип вопроса |
| **question kind confusion** | 4×4 от пар `(golden, predicted)` | где какие типы путает (например MONETIZATION ↔ CUSTOMER_CONTEXT) |

`right-question rate` — основная метрика, но без `ask rate` непонятно,
спрашивал ли вообще. Поэтому обе.

---

## Что НЕ берём сейчас и почему

| Метрика | Почему |
|---|---|
| AUTO rate (R2) | нужны пороги `AUTO_P_THRESHOLD` / `AUTO_MARGIN_THRESHOLD` — ещё не выбраны |
| ECE (R4) | M=5 бинов на N=5 кейсов → бессмысленно статистически |
| refusal recall (R5) | нужен negative-сет, его в evalset пока нет |
| paraphrase consistency (R6) | нужен paraphrase-сет, его пока нет |
| margin / gate outcome | параметры тюнинга, не качества |
| resolution distribution | диагностика, не KPI |
| mismatches list | debug-вид, не метрика (видно по off-diagonal в confusion) |

---

## Roadmap

См. также `docs/metrics/router-metrics.md`.

1. **Сейчас:** три секции выше на маленьком evalset (5 + 20 + 8 = 33 кейса).
2. **Profile clear N ≈ 25** → Macro-F1, ECE статистически осмысленны.
3. **+ negative set (18 кейсов)** → refusal recall, AUTO rate на negative.
4. **+ paraphrase set (10×3)** → paraphrase consistency.
5. **+ ambiguous set (10) для accuracy** → accuracy_ambiguous (после
   scripted clarify-ответа), AUTO rate на ambiguous.
