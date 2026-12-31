# PromptManager

[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue)](https://www.python.org/downloads/)
[![Quality Gates](https://github.com/voytas75/PromptManager/actions/workflows/quality-gates.yml/badge.svg)](https://github.com/voytas75/PromptManager/actions/workflows/quality-gates.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE.md)
[![Status: Beta](https://img.shields.io/badge/status-beta-orange.svg)](README.md#project-status)

PromptManager is a local-first desktop app for **capturing, organizing, retrieving, inspecting, and reusing prompt assets** in one place.

Its product center is simple: act as a **canonical home for prompt assets** so useful prompts and LLM queries do not stay scattered across chats, notes, scripts, markdown files, and ad-hoc experiments.

It combines a PySide6 GUI, SQLite persistence, semantic search, prompt editing, and a subordinate operational layer for trustworthy runs, routing, and diagnostics — but the product center stays the prompt catalog itself rather than analytics, chains, or general AI-workstation behavior.

Canonical product direction lives in [`docs/product-ssot.md`](docs/product-ssot.md).

<p align="center">
  <img src="docs/images/main.png" alt="Prompt catalogue and workspace view" width="45%">
  <img src="docs/images/template.png" alt="Template preview validating JSON variables" width="45%">
</p>

## Who it is for

PromptManager is designed for people who actively work with prompts and want a more structured local-first workflow:

- **AI developers** who maintain reusable prompts across projects
- **prompt engineers** who want a durable prompt base instead of scattered snippets
- **solo builders** who want one local prompt catalog instead of loose Markdown files and chat fragments
- **operators and researchers** who collect prompts from many places and want to find and reuse them quickly

## What it helps with

Use PromptManager when you want to:

- capture useful prompts or LLM queries into a searchable local catalog
- normalize drafts into reusable prompt assets with better titles, metadata, and provenance
- reopen recent work quickly and inspect prompt context without hunting through metadata
- preview templated prompts before reuse or optional validation
- use a lightweight workspace only when prompt validation or reuse benefits from it
- review prompt lineage, reuse context, and light supporting history when needed
- keep prompt work local-first, with optional external providers

## Recommended usage path

If you are unsure where to start, use this sequence:

1. **Quick Capture** a useful prompt or LLM query before it gets lost.
2. **Promote Draft** once it is worth keeping as a reusable prompt asset.
3. **Use Recent or search** to get back to it quickly.
4. **Inspect the detail view** to confirm fit and context.
5. **Reuse with `Copy Prompt` or `Open in Workspace`** when you want the stored prompt body or lightweight validation.

Short version:

**`Quick Capture` → `Promote Draft` → `Recent` / search → inspect → `Copy Prompt` or `Open in Workspace`**

## Core capabilities

- **Prompt catalog** — store, search, tag, edit, fork, and organize prompts as durable assets
- **Quick Capture + Draft Promote** — capture raw prompt/query text fast, inspect it as a draft, then promote it into a reusable prompt asset with bounded title-quality improvement for weak draft titles
- **Recent reopen + semantic retrieval** — get back to recent prompts quickly and find prompts by meaning, not only exact text
- **Inspect + provenance cues** — review draft/source/last-modified context, lineage, and related prompt signals without opening raw metadata first
- **Quick reuse actions** — copy the real prompt body from detail view with one obvious `Copy Prompt` action, or open the prompt in the workspace without auto-running it
- **Template preview and lightweight validation** — render Jinja2 templates with JSON variables and validation feedback when reuse benefits from an extra check

## Quick start

### 1. Create a virtual environment

Use either the existing `pip` flow or `uv`.

**Option A — pip + venv**

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

**Option B — uv**

```bash
uv venv
source .venv/bin/activate
uv pip install -e .
```

### 2. Optional: add your API key

Start by copying the example environment file:

```bash
cp .env.example .env
```

If you want to execute prompts with LiteLLM-backed providers, fill in the LiteLLM values in `.env` or export them directly:

```bash
export PROMPT_MANAGER_LITELLM_MODEL="gpt-4o-mini"
export PROMPT_MANAGER_LITELLM_API_KEY="sk-***"
```

If you skip this step, PromptManager can still start its GUI for local cataloguing, editing, and reuse; prompt execution stays unavailable until a model and API key are configured. In **Create/Edit Prompt**, you can enter a description yourself or click **Generate description** to preview a suggestion. Without a configured model the suggestion is a local excerpt; with one, the dialog asks before sending the body to the provider (possible cost). Saving with a blank description uses only a local body excerpt; a blank name is suggested locally from the full body at save, not from the first keystroke. For fully provider-free search and indexing, select `embedding_backend: "deterministic"` in your JSON settings (the example config defaults to LiteLLM embeddings).

### 3. Check local readiness

The installed application command is `prompt-manager`. Start with a provider-free, read-only check:

```bash
prompt-manager doctor
prompt-manager doctor --json
prompt-manager doctor catalog --json
prompt-manager doctor index --json
prompt-manager doctor config --details
prompt-manager doctor embeddings --json
prompt-manager doctor model --json
prompt-manager doctor analytics --json
```

`doctor` reports whether effective settings and existing SQLite catalog metadata can be read, and checks whether the catalog and vector-index storage locations allow temporary file creation, writing, and cleanup. The probes remove their temporary files and do not modify catalog/index contents. `doctor embeddings` compares catalog and vector-index metadata; `doctor model` checks model configuration. Both remain offline by default. Their explicit `--live` options send one synthetic provider request and may incur network use or cost. Focused `doctor model` and `doctor embeddings` reports include critical environment-variable names by process/User/Machine scope without revealing values; `doctor config --details --json` reports the same presence information for all supported critical variables. A missing model/API key warns without failing the local catalog. When a live SQLite WAL has pending data, the shallow catalog check fails closed rather than claiming a current snapshot. For detailed configuration and the existing specialist checks, use:

```bash
prompt-manager --no-gui --print-settings
```

`doctor index` compares exact prompt IDs with the local SQLite index without starting the index client, loading embeddings, contacting providers, or creating files. It fails closed on unsupported metadata schemas and pending WAL/journals. Matching IDs are only a best-effort metadata observation, not a shared catalog/index snapshot: close writers and repeat before treating a difference as persistent. Vector dimensions and search quality are outside this metadata check. `doctor catalog` audits existing prompt/chain records without repairing them or contacting providers; it reports codes and counts, not prompt bodies. It refuses pending WAL data rather than silently reading an old snapshot. `doctor config --details` shows only allowlisted source/availability flags (no credentials, DSNs, or raw paths). `doctor embeddings` reports offline configuration readiness, not actual connectivity. Only `doctor embeddings --live` sends one synthetic text to the configured LiteLLM embedding provider (network/cost possible); it reports whether a usable vector was returned, not vector-index health, and does not write the index. `doctor analytics` is a **report, not health**: by default it counts local executions without probing providers. Explicit `doctor analytics --live` appends one bounded LiteLLM embedding-backend probe after a readable local report (network/cost possible), without inspecting the index. It writes a CSV only if `--export-csv PATH` is given, and refuses to overwrite; a requested CSV may be created before a live probe fails. For a single stored prompt, `doctor prompt <uuid-or-exact-name> validate|lint|test` runs bounded, sanitized local checks; `test` requires `--suite PATH`. `doctor chain <definition-file> validate` checks a local JSON definition. When working from a repository checkout, the equivalent module command is `python -m main doctor` (or `uv run python -m main doctor`). `catalog-check`, `diagnostics`, and existing prompt/chain validator aliases remain supported.

### 4. Add a prompt from JSON, inline fields, stdin, or an input file (optional)

If you want to seed the local catalog from a JSON file or a directory of JSON files:

```bash
python -m main --no-gui prompt-add examples/prompt-import-example.json --dry-run
python -m main --no-gui prompt-add examples/prompt-import-example.json
```

If you already have one prompt payload as a JSON string:

```bash
python -m main --no-gui prompt-add \
  --json '{"name":"JSON Diagnostics Helper","description":"Guide a calm first-pass diagnosis.","context":"Summarise symptoms, likely causes, and next checks."}' \
  --dry-run
```

Malformed payloads now fail early with explicit validation errors (for example missing `name` or `description`) before the importer runs.

If you already wrote the single-prompt payload to a file and want an explicit non-positional alias:

```bash
python -m main --no-gui prompt-add --input-file examples/prompt-import-example.json --dry-run
```

If you want to pipe a JSON payload from another command or file:

```bash
printf '%s' '{"name":"STDIN Diagnostics Helper","description":"Guide a calm first-pass diagnosis.","context":"Summarise symptoms, likely causes, and next checks."}' \
  | python -m main --no-gui prompt-add --from-stdin
```

If you want to create one prompt directly from CLI flags without preparing JSON first:

```bash
python -m main --no-gui prompt-add \
  --name "Inline Diagnostics Helper" \
  --description "Guide a calm first-pass diagnosis." \
  --prompt-text "Summarise symptoms, likely causes, and next checks." \
  --category Operations \
  --tags diagnostics,incident,triage
```

You can still use the lower-level `catalog-import` command, but `prompt-add` is the friendlier operator-facing alias for adding or updating normal prompts from CLI.

Example JSON payload:

```json
{
  "name": "Diagnostics Helper",
  "description": "Guide a quick, evidence-first diagnosis of a failing workflow or service.",
  "context": "You are diagnosing a failing workflow. Summarise the observed symptoms, identify the most likely failure points, list the next verification steps, and end with a short recovery recommendation.",
  "category": "Operations",
  "tags": ["diagnostics", "incident", "triage"],
  "scenario": "Use when a CI job, background worker, or local service starts failing and you want a calm first-pass triage prompt.",
  "version": 1,
  "is_active": true
}
```

`prompt-add` and `catalog-import` both reuse the existing catalogue import flow, so a single JSON object can create one prompt and repeated imports update prompts with the same name by default. Use `--no-overwrite` if you want existing prompts to be kept unchanged.

A ready-to-run sample file is included at `examples/prompt-import-example.json`.

To browse the local prompt catalog without a search query, use `prompt-list`:

```bash
prompt-manager prompt-list --limit 20
prompt-manager prompt-list --tag diagnostics --active true --json
prompt-manager prompt-show "Diagnostics Helper"
```

`prompt-list` filters the existing catalog before limiting results (1–100), in
recently modified order; `--category`, `--tag`, and `--source` are exact,
case-insensitive filters. JSON returns compact identity/metadata records rather
than prompt bodies or embedding vectors; use `prompt-show` to inspect one prompt.
Unlike semantic `prompt-find`, it does not generate a query embedding. It still
uses the normal app manager and may initialize local catalog/index services.

### 5. Launch the app

After installation, launch the desktop app with:

```bash
prompt-manager
```

The existing repository-checkout commands remain supported:

```bash
python -m main
# or
uv run python -m main
```

### Linux / WSL GUI prerequisites

On Linux and WSL, Qt needs system X11 runtime libraries in addition to the Python environment. If PromptManager reports a missing `xcb` plugin library, install the runtime dependencies once:

```bash
sudo apt update
sudo apt install -y libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 libxkbcommon-x11-0
```

PromptManager checks the bundled Qt `xcb` plugin before GUI startup and reports unresolved libraries with this command. No `sudo`, package installation, or configuration change is attempted by the application.

## Minimal local setup

PromptManager works best as a **local-first desktop tool**:

- SQLite stores your prompt catalog and execution history
- A local SQLite vector index powers semantic search. On first startup, Prompt Manager populates `prompt_vectors.sqlite3` from embeddings already in the catalog. The original Chroma files remain in the configured index directory. Launch the upgraded application once before using `draft delete` with an existing index. Prompts without stored embeddings can be indexed through the existing rebuild action.
- Redis is optional
- LiteLLM is optional for prompt execution
- web search integrations are optional

That means you can start with a local catalog first, then add providers only when you need execution or retrieval enhancements.

## Optional integrations

PromptManager supports optional integrations for:

- **LiteLLM** for prompt execution
- **Tavily / Exa / Serper / SerpApi / Google Programmable Search** for web search enrichment
- **Redis** for caching

The workspace **Use web search** checkbox saves ON/OFF to the active JSON configuration as `use_web_search` and restores it on startup; configurations without this field default to ON. Saving Settings preserves the preference independently of the selected search provider. The Chain tab has its own separately persisted checkbox. Turning web search off disables enrichment only, not model calls or possible provider cost.

For optional voice playback, configure a compatible audio model in Settings. Known GPT audio-chat model names use audio Chat Completions; other names start with speech synthesis. Only an explicit operation/model incompatibility permits one alternate operation with the same model — not authentication, rate-limit or network failures. See the [voice routing details](docs/README-DEV.md#executing-prompts) for limits and verification boundaries.

For developer-oriented setup and deeper configuration notes, see [`README-DEV.md`](README-DEV.md).
The repository root also includes [`.env.example`](.env.example) as a safe starting point for local configuration.

## Why PromptManager

Prompt workflows often start in Markdown files, text snippets, chat history, or ad-hoc templates.
That works for a while, but it breaks down once you want repeatability, reuse, better retrieval, or versioning.

PromptManager gives you a dedicated local-first home for prompt assets:
- capture-oriented
- structured
- searchable
- reuse-friendly
- validation-aware when needed

## Project status

PromptManager is currently in **beta** and under active development.

Current focus:
- strengthening the core prompt asset loop
- improving low-friction capture, promotion, retrieval, inspection, reuse, and refinement
- sharpening retrieval/discovery clarity so search results are easier to trust and act on
- making settings, routing, and diagnostics trustworthy before broader automation expansion
- improving bounded execution inspectability so run outputs, summaries, and evidence are easier to trust

## What PromptManager is not

PromptManager is not primarily positioned today as:
- a general desktop chatbot
- an agent platform
- a general AI workbench

## Developer

See [`README-DEV.md`](README-DEV.md) for development environment setup, testing workflow, configuration details, maintenance notes, and deeper product/documentation links.

## Changelog

Track release highlights and historical updates in [`CHANGELOG.md`](docs/CHANGELOG.md).

## License

PromptManager is licensed under the [MIT License](LICENSE.md).
