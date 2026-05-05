---
name: update-documentation
description: Update project documentation after code changes. Use when files have been added, modified, or removed and documentation needs to be brought in sync. Identifies what changed and which docs to update.
allowed-tools: Read Bash Grep Edit
context: fork
---

# Update Documentation

Guide for keeping project documentation in sync after code changes.

## Step 1: Identify What Changed

If the user told you specifically what changed, use that information.
If not, use the git data below.

### Staged/unstaged changes
!`git diff --name-only; git diff --staged --name-only`

### Recent commits
!`git log --name-only --oneline -5`

Review the diffs to understand what changed semantically (new module, new config variable, new CLI entry point, architecture change, etc.).

## Step 2: Update Documentation

Use the table below to determine which documentation files need updating based on the type of change.

### Documentation Map

| Change | Files to Update |
|--------|----------------|
| **New `make` target or changed command** | `CLAUDE.md` (Commands section) |
| **New module or file** | `CLAUDE.md` (Navigation table, Modules section for the relevant subsystem) |
| **Renamed or deleted file** | `CLAUDE.md` (Navigation table, Key symbols table, Modules section) |
| **New public class or function** | `CLAUDE.md` (Key symbols table if it's a facade/entry point) |
| **New config variable** | `CLAUDE.md` (mentions of `config.py`), `.env.example` (add the variable with a comment) |
| **New LangGraph node or changed graph flow** | `CLAUDE.md` (Graph node summary section, Overall architecture diagram) |
| **New DB table or column** | `CLAUDE.md` (DB tables section in `db/` module) |
| **Changed turn lifecycle** | `CLAUDE.md` (Turn lifecycle section) |
| **New anti-pattern identified** | `CLAUDE.md` (Anti-patterns section) |
| **New business profile** | `CLAUDE.md` (schema/profiles/ mention in Modules section) |
| **Changed router tool or flow** | `CLAUDE.md` (router/ module section, Tools the agent can call) |
| **Changed extraction logic** | `CLAUDE.md` (extraction/ module section) |
| **New dependency or changed Python version** | `README.md` (if it has setup instructions) |
| **New feature visible to end users** | `README.md` |
| **New CI stage or changed pipeline** | `CLAUDE.md` (CI/CD section) |
| **Changed Docker setup** | `CLAUDE.md` (Docker section) |

### File Purposes

- **`CLAUDE.md`** — Primary reference for Claude and developers: architecture, module map, conventions, anti-patterns, CI/CD. This is the main file that needs updating after most code changes.
- **`README.md`** — User/contributor-facing: setup, running the project, high-level description.
- **`.env.example`** — Source of truth for all env variables. Must stay in sync with `config.py` Settings fields.
- **`docs/adr/`** — Architecture Decision Records. Add a new ADR when making a significant architectural decision; don't modify existing ones.

## Step 3: Verify Consistency

Run the verification script — it checks all four things automatically:

```bash
python3 ${CLAUDE_SKILL_DIR}/scripts/verify.py
```

The script verifies:
- All paths in the Navigation table exist on disk
- All symbols in the Key symbols table are defined in their listed files
- All `make` targets in the Commands section exist in `Makefile`
- All `os.getenv()` calls in `config.py` have a matching entry in `.env.example`

If it reports failures, fix them before finishing.
