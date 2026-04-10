# VentureScope

VentureScope is an MVP for explainable startup financial modeling. The product accepts a free-form business idea, optional documents, missing external facts from the web, and produces a deterministic preliminary model with assumptions, evidence, and uncertainty markers.

Current repository status: project skeleton. The folders, interfaces, and infra scaffolding are already laid out; the domain logic is the next implementation step.

## Product Goal

The system should help a founder or investor answer a practical question:

> "If this startup or offline business is launched in a specific region with a specific model, what does the rough financial picture look like, and which assumptions drive it most?"

The MVP is intentionally narrow:

- no multi-agent system;
- no custom RAG pipeline;
- no LLM-based math;
- no heavy backend split;
- one orchestration layer, tool adapters, and a deterministic financial core.

## Architecture Principles

The architecture is built around a few strict rules:

1. `schema.py` is the central contract.
   Every module should read and write the same normalized data model.
2. LLMs collect and normalize information, but do not calculate formulas.
   Financial metrics are computed only inside the deterministic calculator.
3. External integrations are isolated behind interfaces.
   OpenAI retrieval, LLM calls, and web search providers live in adapters and can be replaced later.
4. Old calculations must stay reproducible.
   Web lookup results are snapshotted in project storage and reused unless the user explicitly requests fresh data.
5. Cost must be visible.
   Token usage and estimated dollar cost are part of the report payload for audit and product economics tracking.

## High-Level Flow

The target request pipeline is:

1. User enters the idea and optional project details in Streamlit.
2. The orchestrator classifies the business archetype and identifies missing high-impact inputs.
3. If documents were uploaded, retrieval finds relevant fragments.
4. Extractors normalize facts from user input and document evidence.
5. Web lookup fills only external mutable facts such as rent, salaries, population, API pricing, or regulatory thresholds.
6. If a parameter is high-impact and still unreliable, the system asks the user instead of silently guessing.
7. The normalized model is passed into the deterministic calculator.
8. The report layer assembles metrics, assumptions, sources, uncertainty, and token usage.
9. The UI renders the result and allows recalculation with fresh data.

In shorthand:

```text
Streamlit UI
  -> orchestrator
  -> retrieval / extractors / web lookup
  -> normalized schema
  -> deterministic calculator
  -> report payload
  -> UI rendering
```

## Core Components

### `schema.py`

This is the most important file in the system. It is the shared contract across UI, orchestration, retrieval, extraction, calculation, and reporting.

The first real implementation should define the core entities for:

- sourced values and evidence references;
- business archetype and normalized input model;
- financial metrics;
- assumptions and report payload;
- `TokenUsage` for prompt tokens, completion tokens, and estimated `cost_usd`;
- web lookup snapshots and stored evidence fragments.

Why this matters:

- it prevents each module from inventing its own shape;
- it keeps calculations reproducible;
- it makes explanations and audits possible;
- it reduces coupling between orchestration and vendor SDKs.

### `orchestrator.py`

The orchestrator coordinates the full request lifecycle. It should contain workflow logic, not SDK details and not financial formulas.

Responsibilities:

- choose business archetype;
- decide when to retrieve documents;
- decide when to use web lookup;
- enforce `web -> default -> ask user`;
- decide whether to reuse stored snapshots or fetch fresh data;
- assemble the normalized input for the calculator;
- trigger report assembly.

### `retrieval.py` and `adapters/openai_retrieval.py`

Document search is planned via managed OpenAI retrieval. The public service layer should expose a stable internal API, while the OpenAI-specific details remain in the adapter.

This separation is deliberate: if retrieval backend changes later, the orchestrator should not need a rewrite.

### `extractors.py`

Extractors pull structured facts from:

- user-provided text;
- retrieved document fragments;
- later, possibly structured web snippets.

The extractor layer is responsible for normalization, not for final financial reasoning.

### `web_lookup.py` and `adapters/search_backend.py`

Web lookup is a narrow fact lookup layer, not a generic research engine. It should only fetch mutable external facts that materially improve the estimate.

Examples:

- rent benchmarks;
- salary ranges;
- city population;
- API prices;
- tariffs or regulatory thresholds.

Required behavior:

- every web-derived value has a source and timestamp/freshness;
- noisy or low-quality results fall back to trusted defaults;
- high-impact unresolved parameters trigger a user question;
- raw web evidence is stored in project snapshots for idempotent replay.

### `calculator.py` and `calculators/`

This is the deterministic financial core. No LLM should perform formulas here.

The calculator layer will compute metrics such as:

- CAPEX;
- OPEX;
- gross margin;
- CAC;
- LTV;
- break-even;
- runway;
- payback period.

Archetype-specific formulas are separated into:

- `calculators/saas_subscription.py`
- `calculators/offline_rental.py`

This keeps the core extensible without turning the orchestrator into a branching mess.

### `report.py`

The report layer assembles the final presentation model for the UI. It should combine:

- key metrics;
- normalized inputs;
- assumptions;
- sources;
- uncertainty flags;
- token usage and estimated run cost;
- next-step validation hints.

### `adapters/local_project_store.py`

Project storage is file-based in the MVP and backed by local volume on the server.

It should persist:

- uploaded file references;
- project metadata;
- normalized inputs;
- calculator outputs;
- report payloads;
- web lookup snapshots and raw evidence;
- token usage audit data.

This is what enables reopening an old project without silently changing results because the web changed in the meantime.

### `app.py`

The UI layer is a Streamlit chat-style application. It should remain thin and presentation-oriented.

Main UI responsibilities:

- accept free-form business input;
- upload files;
- show pipeline progress;
- display metrics, assumptions, and sources;
- show missing parameters;
- expose "Recalculate with fresh data";
- show a technical footer with token usage and run cost.

## Ask vs Assume Rule

The system should ask the user only when a parameter:

- materially changes the model;
- represents a founder decision;
- strongly affects the outcome and cannot be trusted from docs/web/defaults.

The system should assume or look up a value when it is:

- an external market benchmark;
- discoverable from uploaded documents;
- discoverable from public web sources;
- safely replaceable with a default range.

Required fallback chain:

```text
web lookup -> trusted default -> ask user
```

## Repository Layout

```text
src/venturescope/
  app.py                  Streamlit UI entrypoint
  config.py               application settings
  schema.py               central data contract
  ports.py                interfaces for adapters
  orchestrator.py         workflow coordination
  extractors.py           structured fact extraction
  retrieval.py            retrieval service layer
  web_lookup.py           external fact lookup logic
  calculator.py           financial calculation facade
  report.py               final report assembly
  calculators/            archetype-specific formulas
  adapters/               OpenAI/search/storage integrations
  prompts/                prompt templates
  resources/defaults.yml  trusted default ranges and medians

tests/
  unit/                   formula and schema tests
  integration/            orchestration and adapter boundary tests
  smoke/                  app/container startup checks

infra/
  compose/                production Docker Compose config
  caddy/                  reverse proxy config
  deploy/                 deployment script for single VM
```

## Runtime And Deployment

The current deployment target is intentionally simple:

- Python 3.12
- Poetry for dependency management
- Streamlit app container
- Caddy reverse proxy
- Docker Compose on a single Linux VM
- GitLab CI for lint, test, build, and manual production deploy

Pipeline shape:

1. `lint`
2. `test`
3. `build` Docker image
4. `deploy_prod` as a manual job from `main`

This is enough for an MVP and keeps operational complexity under control while preserving a clean upgrade path to a split API or worker model later.

## Local Setup

1. Install Python 3.12 and Poetry.
2. Copy `.env.example` to `.env`.
3. Run `poetry install`.
4. Start the app with:

```bash
poetry run streamlit run src/venturescope/app.py
```

Useful commands:

```bash
make install
make lint
make test
make run
make lock
```

## Current Status

The repository currently contains the project scaffold only:

- infra and packaging templates are in place;
- module boundaries are defined;
- `poetry.lock` has been generated;
- application modules are still placeholders and need implementation.

The next implementation milestone is `schema.py`, because every other module depends on that contract.
