# llm

Провайдер-нейтральная абстракция над языковыми моделями.

## Структура

```
llm/
├── client.py          # Протокол LLMClient
├── tools.py           # Типы для tool calling: ToolParam, ToolCall, ToolTurnResult
├── errors.py          # Иерархия ошибок
├── openai_client.py   # Реализация для OpenAI (raw OpenAI SDK)
├── fake_client.py     # Детерминированный фейк для тестов
└── factory.py         # build_llm() — выбор клиента по настройкам

examples/llm/          # Примеры вызовов (корень проекта)
├── openai.py
├── fake.py
└── anthropic.py
```

## Протокол

```python
class LLMClient(Protocol):
    def complete(system, user, *, temperature) -> str
    def structured(system, user, schema, *, temperature) -> T
    def complete_with_tools(messages, tools, *, temperature, max_tokens) -> ToolTurnResult
    def chat_completion(**kwargs) -> Any          # low-level, OpenAI-specific (логпробы)
```

`chat_completion` нужен только классификатору роутера, которому нужны `logprobs`. Для всего
остального используй три верхних метода.

## Типы для tool calling

```python
ToolParam(name, description, parameters)   # определение инструмента (JSON Schema)
ToolCall(id, name, arguments)              # один вызов от модели; .parsed_arguments() → dict
ToolTurnResult(text, tool_calls, assistant_message)  # результат одного агентского хода
```

`assistant_message` — готовый dict для добавления в историю сообщений.

## Добавить нового провайдера

1. Создай класс, реализующий `LLMClient` (см. `examples/anthropic.py`).
2. Ключевые моменты:
   - `complete_with_tools`: конвертируй `ToolParam` в формат провайдера внутри метода.
   - `temperature=None` — не передавай параметр вообще (нужно для reasoning-моделей).
   - `chat_completion` — можно `raise NotImplementedError`, если провайдер не поддерживает logprobs.
3. Добавь ветку в `factory.py`.

## Ошибки

| Класс                 | Когда                                      |
|-----------------------|--------------------------------------------|
| `LLMTimeoutError`     | Превышен таймаут запроса                   |
| `LLMInvalidOutputError` | Ответ не прошёл валидацию схемы          |
| `LLMError`            | Любая другая ошибка провайдера             |

## Быстрый старт

```python
from venturescope.llm import build_llm
from venturescope.config import get_settings

client = build_llm(get_settings())
reply = client.complete(system="You are helpful.", user="Hello")
```

Примеры с разными методами и провайдерами — в [`examples/llm/`](../../../../../examples/llm/).
