# TODO

## Search refactor (decompose-agent based)

- [ ] Попробовать разные ADK-модели для grounded search (gemini-2.5-flash vs gemini-2.5-pro, по latency/cost/quality)
- [ ] Покрыть новый поиск unit-тестами на уровне модулей (search_field map-reduce, decompose-agent loop с заглушённым LLM)
- [ ] Спроектировать persistence/restart-стратегию для search-agent (кэш sub-search результатов как минимум; subgraph checkpoint как опция)
- [ ] Свести `decompose.py` (модельная декомпозиция в планнере) и компонентную арифметику в search-agent — одно из двух должно умереть или сменить роль
- [ ] Уточнить откуда поступает `metric_definition` агенту: маппинг `target_field` → `PROFILE_FIELD_DOCS[target_field]` + measurement_spec
- [ ] Решить судьбу `paramiko` в dev-deps (нигде не используется — выпилить или объяснить происхождение)
- [ ] Продумать безопасность кэша поиска поверх разных диалогов: ключ = `(query, spec, location, currency)` без `conversation_id`, значит результат шарится между беседами. Риск: разные бизнес-контексты приводят к одинаково сформулированному sub-query (например generic «London cafe rent»), но семантика разная (premium vs budget). Может ли это давать неверные числа на cache-hit? Стоит ли добавлять в ключ хэш business_context, или ограничивать TTL для negative-cache, или вообще делать per-conversation cache?
