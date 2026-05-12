# Jupyter Notebook Workflow for Claude Code

Краткое руководство по настройке Claude Code для работы с Jupyter notebooks без лишнего JSON-шума и расхода токенов.

## Цель

Claude Code должен:

- редактировать `.py` файлы в формате Jupytext;
- не читать и не править raw `.ipynb` JSON без явной просьбы;
- не тянуть в контекст outputs, base64 images, widget state и metadata;
- запускать и debug-ить notebooks через Jupyter MCP только когда нужен live runtime.

---

## 1. Установить инструменты в Poetry-проект

```bash
PATH="/usr/local/opt/python@3.12/bin:$PATH" poetry add --group dev jupytext nbstripout nbdime
```

Проверка:

```bash
poetry run jupytext --version
poetry run nbstripout --version
poetry run nbdime --version
```

---

## 2. Настроить очистку outputs

```bash
poetry run nbstripout --install
```

Создать `.gitattributes` в корне проекта:

```gitattributes
*.ipynb filter=nbstripout
*.ipynb diff=jupyternotebook
*.ipynb merge=jupyternotebook
```

Настроить notebook diff/merge:

```bash
poetry run nbdime config-git --enable
```

---

## 3. Сконвертировать notebooks в Jupytext-пары

Для каждого notebook:

```bash
poetry run jupytext --set-formats ipynb,py:percent path/to/notebook.ipynb
```

Пример:

```bash
poetry run jupytext --set-formats ipynb,py:percent notebooks/contracts/contracts_demo.ipynb
```

После этого рядом появится:

```text
notebooks/contracts/contracts_demo.ipynb
notebooks/contracts/contracts_demo.py
```

Claude должен работать с `.py`, не с `.ipynb`.

---

## 4. Правила для `CLAUDE.md`

Добавить в `CLAUDE.md`:

```md
## Jupyter notebooks

Do not inspect or edit raw `.ipynb` JSON unless explicitly requested.

For notebook work, use the paired Jupytext `.py:percent` file as the source of truth.

When changing a notebook:
1. Edit the paired `.py` file.
2. Keep cell boundaries as `# %%`.
3. Run `poetry run jupytext --sync path/to/notebook.py` only after checking that overwriting notebook outputs is acceptable.
4. Do not commit notebook outputs unless explicitly requested.

Avoid loading large outputs, base64 images, widget state, execution counts, and notebook metadata into context.

If reusable logic grows beyond a few cells, move it into a regular `.py` module and keep the notebook thin.

When runtime execution is needed, use the Jupyter MCP server connected to the live Jupyter kernel.

Use Jupyter MCP for running cells, inspecting outputs, and debugging execution errors.

Do not use Jupyter MCP as a reason to edit raw `.ipynb` JSON. Source edits still belong in the paired `.py:percent` file.
```

---

## 5. Установить `uv`

```bash
brew install uv
uv --version
```

`uv` нужен для запуска Jupyter MCP Server через `uvx`.

---

## 6. Запустить JupyterLab из Poetry-окружения

Из корня проекта:

```bash
PATH="/usr/local/opt/python@3.12/bin:$PATH" poetry run jupyter lab \
  --IdentityProvider.token=MY_TOKEN \
  --ServerApp.allow_origin='*' \
  --no-browser \
  --port=8888
```

Терминал с JupyterLab должен оставаться открытым.

Проверить kernels:

```bash
PATH="/usr/local/opt/python@3.12/bin:$PATH" poetry run jupyter kernelspec list
```

---

## 7. Подключить Jupyter MCP к Claude Code

В новом терминале:

```bash
claude mcp add jupyter \
  --scope user \
  --env JUPYTER_URL=http://localhost:8888 \
  --env JUPYTER_TOKEN=MY_TOKEN \
  --env ALLOW_IMG_OUTPUT=true \
  -- uvx jupyter-mcp-server@latest
```

Проверка:

```bash
claude mcp list
```

Ожидаемо:

```text
jupyter: uvx jupyter-mcp-server@latest - ✓ Connected
```

`claude mcp add` выполняется один раз. Повторять каждый день не нужно.

---

## 8. Ежедневный workflow

Перед работой с notebooks:

```bash
PATH="/usr/local/opt/python@3.12/bin:$PATH" poetry run jupyter lab \
  --IdentityProvider.token=MY_TOKEN \
  --ServerApp.allow_origin='*' \
  --no-browser \
  --port=8888
```

В Claude Code давать задачи так:

```text
Use Jupyter MCP for execution/debugging only.
Edit only the paired .py Jupytext file.
Do not inspect or edit raw .ipynb JSON.
```

---

## 9. Удобный alias

Добавить в `~/.zshrc`:

```bash
alias vs-jupyter='cd ~/Projects/venturescope && PATH="/usr/local/opt/python@3.12/bin:$PATH" poetry run jupyter lab --IdentityProvider.token=MY_TOKEN --ServerApp.allow_origin="*" --no-browser --port=8888'
```

Применить:

```bash
source ~/.zshrc
```

Запуск:

```bash
vs-jupyter
```

---

## 10. Git commit

Добавлять в commit только notebook workflow files:

```bash
git add .gitattributes CLAUDE.md pyproject.toml poetry.lock
git add notebooks/**/*.ipynb notebooks/**/*.py
```

Проверить:

```bash
git diff --cached --stat
git status --short
```

Не смешивать с unrelated изменениями в `src/` или `docs/`.

---

## Итоговая схема

```text
Claude Code
  ├─ edits notebooks/*.py          # Jupytext source
  ├─ avoids raw .ipynb JSON        # less token waste
  ├─ syncs via jupytext when safe
  └─ runs/debugs via Jupyter MCP   # live kernel

Git
  ├─ nbstripout removes outputs
  └─ nbdime improves notebook diffs
```
