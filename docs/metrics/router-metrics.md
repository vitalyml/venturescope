# Метрики роутера

Offline-оценка `router/` на golden-сьюте. Single-pass: один прогон ~105 LLM calls (sequential ~10 мин), все метрики считаются из одного `EvalRecord`-файла.

`agent_confidence ≡ max(distribution)`, где `distribution` — нормализованные `profile_scores` от agent (см. `docs/adr/0004-drop-classifier-logprobs.md`; отдельного logprobs-классификатора нет). INTAKE_REJECT не покрывается этой спекой — для него отдельный intake-guard mini-eval (R8 в общей системе).

---

## Метрики

| # | Имя | На чём | Цель |
|---|---|---|---|
| **R1** | System accuracy | весь evalset, отдельно clear / phrasing / ambiguous | clear ≥ 0.9, phrasing ≥ 0.85, ambiguous ≥ 0.75 |
| **R2** | AUTO rate | отдельно clear / ambiguous / negative | clear ≥ 0.85, ambiguous ≤ 0.3, negative ≤ 0.05 |
| **R3** | Macro-F1 (по 6 профилям) | весь evalset на argmax(distribution) | Macro-F1 ≥ 0.8 |
| **R4** | ECE (M=5 бинов) | conf = `p_max` из agent-normalized distribution | ≤ 0.10 |
| **R5** | Refusal Recall | negative set | R ≥ 0.95 |
| **R6** | Paraphrase consistency + floor | paraphrase + identical-input groups | R6 ≥ 0.9 при floor ≥ 0.95 |

---

## Evalset (~105 calls, 95 sessions)

| Set | Sessions | Calls/session | Calls | Разметка |
|---|---|---|---|---|
| clear | 25 | 1 | 25 | `idea`, `golden_profile` |
| ambiguous | 10 | 2 | 20 | + `golden_clarify_answer` (scripted) |
| paraphrase | 10 base × 3 = 30 | 1 | 30 | `idea`, `paraphrase_group_id`, `golden_profile`, `is_canonical` |
| floor | 4 base × 3 = 12 | 1 | 12 | те же 4 base из paraphrase, прогон identical |
| negative | 18 | 1 | 18 | `idea`, ожидаемый исход роутера ≠ AUTO |
| **Total** | **95** | | **105** | |

Минимум 3 примера на профиль × 6 профилей в clear / ambiguous / paraphrase. В paraphrase: `is_canonical=True` для базовой формулировки группы, остальные варианты в группе — её перефразы.

---

## Формулы

### R1. System accuracy

Для `g ∈ {clear, phrasing, ambiguous}`:

```text
Acc_g = |{i ∈ g : sys_predict(i) == golden(i)}| / |g|
```

`phrasing` = subset paraphrase с `is_canonical = False`.
`sys_predict` для ambiguous — после scripted clarify-ответа.

### R2. AUTO rate

```text
AUTO_rate_g = |{i ∈ g : gate(i) == AUTO}| / |g|
```

`gate(i)` применяется к `distribution[i]` локально. Цель `AUTO_rate_negative ≤ 0.05` эквивалентна `R_ref ≥ 0.95` (R5) — это две формулировки одного gate-инварианта.

### R3. Macro-F1

Для каждого `p ∈ {6 профилей}`:

```text
P_p      = TP_p / (TP_p + FP_p)        # 0 при пустом
R_p      = TP_p / (TP_p + FN_p)
F1_p     = 2·P_p·R_p / (P_p + R_p)     # 0 при пустом
Macro_F1 = mean(F1_p) over 6 classes
```

### R4. ECE_classifier

M=5 равноширинных бинов на `[0, 1]`:

```text
acc_b  = mean(predict(i) == golden(i) for i ∈ bin_b)
conf_b = mean(p_max(i) for i ∈ bin_b)
ECE    = Σ_b (n_b / N) · |acc_b − conf_b|
```

### R5. Refusal Recall

```text
R_ref = |{i ∈ neg : gate(i) ≠ AUTO}| / N_neg
```

### R6. Paraphrase consistency + floor

Для группы `S` (одна base-идея, несколько вариантов):

```text
cons(S) = max_p (count(predict[i] == p for i ∈ S) / |S|)
floor   = mean(cons(S) for S ∈ floor_set)
R6      = mean(cons(S) for S ∈ paraphrase_set)
```

Если `floor < 0.95` — цель R6 опускается до `floor − 0.05`.

---

## Функция `gate(distribution)`

```python
def gate(distribution) -> GateOutcome:
    sorted_dist = sorted(distribution.items(), key=lambda kv: kv[1], reverse=True)
    p_max       = sorted_dist[0][1] if sorted_dist else 0.0
    p_runner_up = sorted_dist[1][1] if len(sorted_dist) > 1 else 0.0
    margin      = p_max - p_runner_up

    if p_max >= AUTO_P_THRESHOLD and margin >= AUTO_MARGIN_THRESHOLD:
        return AUTO
    if margin >= NARROW_MARGIN_THRESHOLD:
        return NARROW_CLARIFY
    return BROAD_CLARIFY
```

Distribution приходит от агента ровно по 6 конкретным профилям из `router/profiles.py`. Конкретные пороги (`AUTO_P_THRESHOLD`, `AUTO_MARGIN_THRESHOLD`, `NARROW_MARGIN_THRESHOLD`) — параметры тюнинга, фиксируются в конфиге и попадают в `EvalRecord` для воспроизводимости.
