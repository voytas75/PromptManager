# Changelog

All notable changes to **Prompt Manager** will be documented in this file.

## [Unreleased]

### Security
- Replace ChromaDB with a local SQLite vector index, removing ChromaDB and orjson. The new index copies existing catalog embeddings without contacting an embedding provider.
- Update LiteLLM to 1.101.3 for GHSA-7hp6-4w63-5g45.
- Update LiteLLM to 1.101.0 for GHSA-237m-2qxv-ww7c.

### Changed
- Quick Capture Save Draft automatically generates blank title/description, category, tags and scenarios using the configured model. Category/tags use a strictly validated model JSON response, with no classifier or keyword fallback. Explicit title/note, source, cleaned body and draft state are retained; model tags merge after explicit tags. Capture guidance discloses model use; an acknowledged, untimed saved-outcome message precedes the editor and reports model-generated success, no model, or failure. Category/tags respect the independent category route, generated category slugs are recomputed and registry-compatible, and Quick Capture scenarios reject invalid JSON values without changing ordinary-editor parsing. Metadata generation and initial creation share the background processing indicator; creation domain errors are reported. Failed/incomplete generation saves the deterministic draft; ordinary create/edit remains explicit-consent only.

### Added
- `doctor model`, `doctor embeddings`, and `doctor config --details` now report the names (never values) of recognized critical environment variables present in the process, Windows User, and Windows Machine scopes. Model/embedding readiness checks flag when a required value exists only in a Windows scope and the current process has not inherited it.
- `doctor model` and `doctor embeddings` now name missing model, credential, and Azure endpoint/version settings. Explicit live probes classify common authentication, missing-model/endpoint, rate-limit, timeout, network, and request-rejection failures without printing provider exception text. `doctor config --details` reports presence flags for model and embedding configuration without exposing values.
- Added `doctor model [--json] [--live]` for offline model-configuration checks and an explicit, bounded synthetic completion probe; `doctor embeddings` now includes the provider-free catalog/Chroma metadata comparison alongside its optional embedding probe. Live probes discard provider output and may incur network use or cost.
- `doctor [--json]` now probes effective create/write/delete access in the configured SQLite catalog directory and Chroma vector-index directory (or nearest existing parent on first run). It creates and removes uniquely named temporary files, reports storage failures before search startup, and leaves catalog/index contents unchanged; provider access remains unprobed.
- Opt-in `prompt-find --json --explain` returns the unchanged compact result records in a `{results,retrieval}` envelope with the requested limit and retrieved/matched candidate counts. The `retrieved_candidates` scope does not claim exhaustive catalog search; default JSON array, text output and semantic ranking remain unchanged.
- `prompt-add --result-json` opt-in emits a single machine receipt for preview/apply while preserving `--json PAYLOAD` as input. Missing/malformed catalogues and invalid entries fail with one sanitized error instead of an empty-success receipt; pre-write input failures have no partial flag, while apply-stage errors may include `partial:true` because writes may already have happened (aggregate counts are present when the importer returns). Inspect catalog state before retry. Default text `prompt-add` and `catalog-import` behavior is unchanged.

### Fixed
- Search highlights now cover the original characters even when case folding changes their length (for example, `STRASSE` matching `Straße`). Changing a list filter keeps the selected prompt if it remains visible and clears its details if it is hidden.
- The list's **Copy Prompt** action now requires a nonblank stored body. A description alone can still be opened in the workspace.
- Voice playback routes known GPT audio-chat families through audio Chat Completions and otherwise keeps speech first. Only explicit operation/model incompatibility permits one alternate operation with the same configuration; authentication, rate-limit, transport, not-found and malformed-audio failures do not trigger adaptation. Logs expose the operation change without provider details; failures give sanitized Settings guidance. No model fallback or saved-settings changes.
- The workspace “Use web search” checkbox now saves both ON and OFF to the active JSON configuration and restores its state on startup. Saving Settings preserves this preference; provider selection and the Chain tab toggle remain independent. Existing configurations default to ON.
- Clearing the template selection now removes the previous variable editors and live payload, while keeping per-prompt saved inputs available when reselected. Rendered preview and Run/shortcut remain disabled on empty selection; no execution, settings-format or CLI behavior changes.
- Title-matched non-draft prompts in the GUI result list now say `Inspect before reuse`, not `Ready to reuse`: a title match alone does not establish validated readiness or filled template inputs. Existing fit/detail guidance, draft suppression, search/ranking, CLI and non-executing workspace/copy behavior are unchanged.
- `python -m main prompt-edit ...` dispatches before heavy application/core/GUI/provider imports, matching the installed launcher. Existing handler, parsing, output/exit codes, allowlist, SQLite preconditions, backup and mutation semantics remain unchanged; other commands keep their existing startup routes.
- `prompt-render --json` and `tag-list --json` disable only the expected factory offline-LLM announcement/notification during manager startup, preserving the JSON payload, LLM availability/reason and text-mode warnings. The shipped stdout logger no longer injects that warning into these JSON results. Other warnings/errors, logger configuration, startup effects and template execution behavior remain unchanged; this is not a full machine-safe or sandboxed runtime contract.
- `prompt-chain-run --output-file` now prepares/checks output before calling the chain runner, without truncating an existing artifact during preflight. Obvious parent/target/access failures return exit 5 with sanitized `OUTPUT_UNAVAILABLE` stderr in JSON mode. Later write/encoding failures return `OUTPUT_WRITE_FAILED` without traceback or retry; execution may already have happened and the artifact may be partial. Writable regular-file overwrite, missing-parent creation, successful output formats and run-status exit behavior remain unchanged. Preflight is best-effort and occurs after manager startup.
- `prompt-chain-run --json --output-file` emits one `{command,artifact_path,run_status}` receipt after writing the unchanged full JSON artifact, instead of text `Saved ...`. Runner-call exceptions emit sanitized `CHAIN_EXECUTION_FAILED` or `CHAIN_RUN_FAILED` JSON stderr with empty stdout and exit 5, without creating/overwriting the artifact. Text diagnostics and full JSON without a file remain unchanged. Parser/startup and provider-emitted logs remain outside this narrow contract; domain exit semantics are described under Changed below.
- Background embedding completion validates the current source under the SQLite write lock and updates only `ext4`, never the prompt body/version/counters. Stale or deleted work is discarded; public generated-vector updates share the index handoff transaction. Worker success evicts cache after commit instead of publishing an older snapshot. This is not a distributed SQLite/Chroma/Redis transaction.
- Ordinary prompt creation commits its canonical row and initial version snapshot together, including snapshot readback, before index/cache/worker publication. Initial-snapshot failure leaves neither row nor history; later Chroma failure retains catalog/history delete compensation. Atomic-create repository failures now use `PromptStorageError`; standalone version operations retain `PromptVersionError`.
- Successful streaming execution duration now includes the completion request and full stream consumption, including synchronous callbacks and usage-only tail chunks. Returned and persisted history duration agree; non-stream request timing and interruption/status/token behavior remain unchanged.
- `prompt-list --json` repository-read failure now returns one sanitized `LIST_FAILED` error JSON on stderr, empty stdout and exit 6. Legacy text failure and successful output shapes are unchanged.
- `prompt-add --result-json` apply receipts now include `records:[{id,action}]` for successful creates/updates (also for known successful writes in partial batches). Missing or malformed input rejected before writes uses `IMPORT_INPUT_FAILED` without a misleading `partial:true`; post-start exceptions retain the uncertain-state flag. Legacy importer/GUI and text CLI results remain unchanged.
- Selected configuration-load and manager-initialization failures for `prompt-add --result-json` and `prompt-list/find/show/history --json` now emit one sanitized `CONFIG_UNAVAILABLE` (exit 2) or `MANAGER_INIT_FAILED` (exit 3) error JSON on stderr with empty stdout. Missing configuration in these machine modes no longer attempts an interactive setup; text-mode behavior is preserved. Other startup/logging errors are outside this narrow contract.
- Scoped parser usage errors for `prompt-add --result-json` and `prompt-list/find/show/history --json` now return one sanitized `INVALID_USAGE` JSON on stderr (exit 2, empty stdout) before manager startup, without echoing private argument values. Legacy text parsing and `prompt-add --json PAYLOAD` without `--result-json` retain text diagnostics; parser errors and startup errors have separate codes.
- `prompt-history --json` retains its existing `{prompt, analytics, executions}` success shape but now has empty stderr on the ordinary offline path. Selected invalid-status, missing/ambiguous lookup, and history-read failures return one sanitized `{ok:false,error:{code,message}}` object on stderr with empty stdout; text mode and exit codes remain unchanged.
- `prompt-chain-run` rejects conflicting output selectors before calling the chain runner, so invalid output combinations cannot execute a model-backed chain and then return an error. Valid output modes and exit code 5 for conflicts are unchanged.

### Changed
- `prompt-chain-run` returns exit 0 only for backend `success`; partial, failed, skipped and empty/unknown statuses return 5 after preserving stdout/receipt and any requested artifact, across all selectors. Empty status no longer presents as success. `benchmark` returns 0 only for a nonempty report with every run's `error is None`; mixed/all-errors/no-runs return 5 with diagnostics retained, and empty-string errors render `ERROR`. This intentionally changes former exit-0 semantics; no new flag, retry, provider/GUI/backend behavior or benchmark JSON is added.
- `suggest` now prints each suggested prompt's canonical ID alongside its existing readable attributes, so the result can be used directly with ID-based CLI commands. Ranking and retrieval are unchanged.

## [0.24.0] - 2026-09-27

### Added
- Added provider-free `prompt-status <uuid> activate|deactivate --expect-active true|false [--json]` against an existing local catalog. The compare-and-set transition preserves prompt identity, body, lineage and version history; repeat transitions are no-ops and stale state is rejected. The lifecycle policy is enforced by separate fresh activity checks for execution, benchmark, chain and fork paths, not by the status CLI alone; a concurrent deactivation after a check can still race a provider call.
- Added `prompt-list [--limit 1..100] [--category/--tag/--source/--active] [--json]` for bounded, query-free browsing of the existing local catalog. Filters apply before the result limit; compact JSON omits prompt bodies and embedding vectors. It uses the normal manager but does not perform semantic search or call a model to list records.
- Added a local `prompt-part` CLI family for the existing GUI Prompt Parts table: bounded list and literal find, full UUID show, create from exact inline/file/stdin snippet, field-targeted edit with an expected modification timestamp, and confirmed guarded delete. Both entrypoints bypass manager/Chroma/provider startup; missing catalogs and legacy schemas fail without implicit creation or migration. JSON outputs are result-only and errors are sanitized. No automatic prompt composition or immutable part versions.
- Added a local `draft` CLI family for prompt drafts (not standalone Notes): capture from inline/file/stdin with a derived title, bounded recent list/show/literal find, and confirmed permanent delete by full UUID. Both entrypoints avoid GUI and full-manager bootstrap; capture creates a version and CLI activity event without provider calls or embeddings. Delete fails closed when Redis caching is configured, rechecks draft state under a SQLite write lock, inspects existing index metadata read-only and cleans a matching Chroma entry before catalog removal; index inspection failure retains the draft and uncertain/partial index deletion reports a partial outcome. No promotion command in this slice.
- Added a bounded, local `note` CLI family for the existing standalone GUI Notes (`prompt_notes` SQLite table): recent list (default), add/show/literal find/edit/confirmed hard-delete, with opt-in result-only JSON. Both installed and module entrypoints bypass full manager/Chroma/provider startup; reads never bootstrap missing catalogs. No schema, GUI, prompt-asset, or product-SSOT change.
- Added bounded `prompt-edit <uuid> set --attr related_prompts --value JSON`: read-only preview by default, and guarded `--apply` requiring `--expect-value` plus an exclusive `--backup-to` SQLite backup with integrity check. It validates canonical existing UUID references, rejects pending journal data for writes, compares under a SQLite write lock and updates only `related_prompts`. `--json` emits one result; rejection is a bounded error on stderr. No provider/Chroma initialization, body rewrite, version or activity event. Only `related_prompts` is allowlisted in v1.
- Added `doctor index [--json]`: a provider-free immutable SQLite metadata check compares exact saved-embedding prompt IDs with existing Chroma collection metadata IDs. It reports only counts and fails closed on unsupported schemas or pending journals; matching metadata is WARN/best-effort (no shared snapshot), not a claim that HNSW vectors or search work. Repeat mismatches after closing writers. No Chroma client/index bootstrap or repair.
- Added opt-in `doctor analytics --live`: first read local execution counts without writing, then perform one synthetic configured LiteLLM embedding probe (network/cost possible; 15-second request timeout; no intentional retries). The report keeps counts and includes only probe status/dimension; failures are sanitized. Default analytics stays provider-free; a CSV is created only with explicit `--export-csv` and may remain if the subsequent probe fails.
- Added opt-in `doctor embeddings --live`: one synthetic configured LiteLLM embedding request (network/cost possible), with a bounded request timeout and no intentional retries. The report includes only vector usability/dimension; provider failures are sanitized and the vector index remains uninspected and unwritten. Default `doctor embeddings` stays provider-free.
- Added `doctor [--json]` as a provider-free, read-only CLI readiness check for effective settings and existing SQLite metadata; model and embedding connectivity remain explicitly unprobed. Both `python -m main` and installed `prompt-manager` route to it before provider imports. `doctor catalog [--json]` audits existing prompts/chains without writes, reporting stable issue codes and counts without exposing prompt text. `doctor config [--details] [--json]` and offline `doctor embeddings [--json]` provide focused provider-free views. `doctor analytics [--json] [--export-csv PATH]` reports local execution counts (not health), writing only to a new explicitly selected CSV. Targeted `doctor prompt ... validate|lint|test` and `doctor chain ... validate` reuse provider-free validators with sanitized reports. Legacy diagnostic output contracts remain unchanged.

### Fixed
- Physical prompt deletion now refuses when the prompt is referenced by a fork, another prompt's canonical related UUID, or a chain step (including inactive dependents). This applies to manager and draft-delete paths; blocked deletion preserves catalog/index state, while uncertain post-index failures report a partial outcome requiring inspection. Existing broken references are not repaired.
- Inactive prompts are excluded from default CLI/GUI discovery, suggestions, quick actions, recent and chain pickers; `prompt-list/find --active false` explicitly inspects them, while ID lookup and catalog diagnostics remain available. Fresh catalog checks refuse inactive direct/GUI/benchmark execution and forks; chains preflight every step before the first web/model side effect and recheck each step. Stale full-record edits cannot restore active state, and manager edits refuse status drift before embedding/index work. Existing inactive chain steps remain inspectable in the editor without becoming new-step choices.
- `prompt-find --json` now emits `[]` for an empty result, and JSON-mode `prompt-find`/`prompt-show` report selected lookup/validation errors as bounded JSON on stderr without contaminating stdout; human-readable output, successful JSON record shapes and exit codes remain unchanged.
- `prompt-add` removes its generated inline/JSON/stdin payload file after preview, import, or startup failure instead of leaving prompt text in the temporary directory. Both CLI entrypoints reuse their first parse; caller-supplied files are left untouched.
- Prompt Parts now persist the snippet in its own SQLite/model field, separate from description, format instructions, and examples. Editing a part reopens that exact text; blank supporting fields no longer receive automatic snippet copies. Legacy databases backfill the snippet once from existing format instructions or, if absent, description. Detail/copy and text export show the canonical snippet; previously lost text cannot be reconstructed. This persistence correction itself did not add CLI, composition, or version-history behavior; the subsequent CLI addition is listed above.
- When search finds prompts but active local filters hide every match, the GUI now explains that the results were filtered out and suggests adjusting filters instead of claiming visible search results. No filter reset, ranking, or search backend change.
- `doctor catalog` without `--json` now prints a readable summary and sanitized issue lines (code, severity, generic meaning, record IDs) instead of embedding raw JSON in text output. Long per-issue ID lists show the first ten and point to `--json` for the full set; the JSON envelope, catalog rules, exit codes, and read-only/provider-free behavior are unchanged.
- Creating a prompt in the GUI now exposes an explicit **Generate description** action beside the editable description. It uses a local excerpt without a configured model; with a model it asks before sending the body to a provider (possible cost), and refusal leaves the field unchanged. Saving a blank description always fills it from the body locally, never by an implicit provider call. Blank-name suggestion is deferred until save and uses local text rather than the first typed character; the name Generate action asks before a configured model call. The CLI `prompt-add` contract is unchanged and still requires an explicit description.
- `Recent` now lists the catalog's recently modified prompts even during a narrowed search/filter view. Reopening a prompt hidden by the current view clears search and list filters before selecting it in detail; reopening an already visible prompt leaves the current view intact. No retrieval ranking, prompt persistence, or provider path changed.
- A one-character toolbar search request no longer marks the existing result set as searched or disables manual sort without loading results; the last loaded search/filter cues stay intact until an accepted request or clear.
- Restricted `doctor prompt ... test` to bounded literal/scalar-variable fixtures in a Jinja sandbox without process globals; loops, filters, attribute access and expressions are rejected. Doctor JSON usage errors are sanitized on stderr without echoing input arguments.
- The GUI tag filter now uses the CLI's case-insensitive logical-tag catalog: case variants appear once, selecting either spelling finds all matching prompts, and a spelling change does not discard the active filter. Stored tag spelling and prompt detail remain unchanged.
- Clarified that `Promote Draft` replaces the complete comma-separated tag list, while CLI `prompt-tag` adds or removes one tag at a time.
- Local GUI startup no longer requires a LiteLLM fast model or API key. Invalid settings and unavailable local services still fail during configuration/service initialization; model execution remains unavailable with clear guidance until configured. Provider-free GUI capture, catalog, copy, and workspace handoff work with deterministic embeddings.

## [0.23.3] - 2026-09-23

### Fixed

- Extended the bounded prompt JSON contract to `prompt-history`. Default `prompt-history --json` now omits the nested prompt's raw `ext4` vector and reports embedding presence/dimension; `prompt-history --json --full` explicitly includes the complete prompt record. Execution history payloads remain unchanged, and `--full` requires `--json`.

## [0.23.2] - 2026-09-23

### Fixed

- Aligned `prompt-find` structured output with the existing bounded `prompt-show` contract. Default `prompt-find --json` now omits raw `ext4` embedding vectors and reports their presence and dimension only; `prompt-find --json --full` explicitly returns complete stored records including `ext4`, while `--full` without `--json` is rejected.

## [0.23.1] - 2026-09-23

### Fixed

- Removed the remaining full configured strict-Pyright findings across GUI adapter boundaries and typed test doubles. Runtime behavior, persistence, provider paths, and CLI JSON contracts are unchanged; the full configured strict scan now passes locally alongside Ruff and the provider-free test suite.

### Changed

- Promoted full configured strict Pyright to an explicit local requirement for the 0.23.1 release closeout while preserving the current GitHub CI type scope (`pyright main.py config models`) until that workflow is deliberately expanded.

## [0.23.0] - 2026-09-21

- Added an explicit **Paste from Clipboard** action inside Quick Capture. It reads clipboard text only after the operator clicks, places it in the existing editable draft preview, uses `clipboard` only for blank provenance, and preserves typed text when the clipboard is empty. It adds no background watcher, global hotkey, automatic save, provider call, or persistence change.
- Added deterministic local tag convenience commands: `tag-list [--json]`, `tag-show <tag> [--json]`, and idempotent `prompt-tag <uuid-or-exact-name> add|remove <tag> [--dry-run] [--json]`. Tag aggregation and membership are case-insensitive; changed writes delegate to the existing lifecycle with `origin="cli"`, while previews do not mutate state.
- Added `prompt-template-list [--json]`, a manager-free read-only view of all effective built-in LiteLLM workflow templates. Text output uses numbered Unicode-bordered blocks with provenance, metadata, and wrapped body lines; JSON exposes the complete ordered records.
- Added `prompt-lint <uuid-or-exact-name> [--json]`, a deterministic provider-free advisory check for short descriptions, missing action cues, unstructured long bodies, repeated instruction lines, and undocumented template-input context. It is read-only and non-blocking; technical validity remains owned by `prompt-validate`.

### Fixed

- Added a Linux/WSL Qt GUI preflight before `QApplication` construction. It checks the bundled `xcb` platform plugin for unresolved system libraries and returns controlled Ubuntu/Debian recovery guidance instead of letting Qt terminate with a generic plugin error. It performs no package installation or host mutation, skips explicit non-xcb/Wayland/headless paths, and keeps Windows/macOS behavior unchanged.
- Removed the duplicate top-level `QVBoxLayout` in `SettingsDialog`, eliminating its Qt runtime warning without changing the dialog's widget hierarchy.
- Local read-only catalog commands `catalog-check`, `prompt-show`, and `prompt-find` now keep LiteLLM offline availability state without emitting startup warnings. Their text output remains operator-focused, and `catalog-check --json` now remains parseable JSON when no LLM model is configured; generation and execution paths retain their offline guidance.
- Added the provider-free **Instant Fit Judgment v1** cue across the existing retrieval → inspect path: GUI result rows and detail, plus text-mode `prompt-find` and `prompt-show`, now show only persisted usage/rating evidence or an explicit `No run evidence yet`. JSON shapes, ranking, persistence, and provider configuration remain unchanged. The GUI history controller now reads the canonical `list_executions_for_prompt()` seam rather than a non-production method name.
- Reconciled `uv.lock` with `pyproject.toml` release metadata so the editable `prompt-manager` lock entry now reports `0.23.0`; `uv lock --check` is again a reproducible environment gate.

### Changed

- Reconciled the active status and near-term plan after the 2026-09-20–22 CLI delivery set. The delivered deterministic CLI tools are recorded as closed asset-supporting work; new CLI/provider/chain/integration expansion remains blocked pending a separate product decision.
- Clarified the developer quality contract: `pyright main.py config models` is the blocking CI scope, while full configured strict Pyright is a non-blocking debt scan until a separately approved expansion is green.

### Added

- Added `prompt-compare <left> <right> [--json]`, a deterministic provider-free comparison of two current prompt assets. It reports selected metadata/state differences, unified body diff, Jinja variable sets and parse findings, direct fork lineage direction, and persisted usage/rating/quality counters without rendering, providers, embeddings, history reads, or mutations.

- Added `prompt-test <uuid-or-exact-name> --suite PATH [--json]`, a deterministic provider-free regression runner for local Jinja prompt templates. JSON suites define unique case IDs, variable maps, and exact expected output; results report only case status/reasons by default, without model calls, persistence, or prompt-body disclosure.

- Added `prompt-validate <uuid-or-exact-name> [--json]`, a deterministic provider-free check of one persisted prompt. It reports detected template variables and validates blank name/description, empty body, Jinja syntax, local related-prompt references, and blank or duplicate tags without rendering, provider calls, embedding access, or mutation.

- Added `catalog-check [--json]`, a deterministic read-only catalog-integrity pass for prompts and chains. It reports duplicate exact names/bodies, invalid template syntax, broken related-prompt references, missing stored embeddings, and chain steps referencing missing prompts; error findings return a nonzero result while warnings remain non-blocking.

- Added `prompt-random`, a read-only CLI command that displays one randomly selected local prompt through the existing readable prompt-detail view; it makes no provider calls or repository changes and reports a clear empty-catalog response.

- Added a local durable prompt activity ledger for successful asset mutations: `created`, `updated`, `forked`, `restored`, and `deleted` events now retain prompt ID, UTC timestamp, and CLI/GUI origin without storing prompt bodies. Catalog import, scenario refresh, fork, and version restore explicitly record CLI origin; existing GUI domain paths use the GUI default. Search, filters, reads, and keystrokes remain untracked.

- Added the packaged `prompt-manager` console entrypoint. Wheels now include the CLI, `main.py`, prompt templates, and the default config template; `python -m main` remains supported from a repository checkout.
- Added `prompt-show --json --full` as an explicit complete-record opt-in. Default `prompt-show --json` now omits the raw `ext4` embedding vector and returns bounded embedding presence/dimension metadata; `--full` requires `--json`.
- Added semantic natural-language retrieval to `prompt-find <query>` through the existing suggestion seam, while retaining bounded result limits and explicit category/tag/source/active filters after ranking.
- Added a tracked `config/logging.conf.example` fallback while making `config/logging.conf` a local ignored override, so host-specific logging levels no longer block repository synchronization.
- Added `prompt-restore-version <version-id> --confirm` as a guarded CLI restore surface that updates the live prompt from one snapshot while preserving prior history and recording a new version; text and `--json` output identify the restored source snapshot and current asset.
- Unified `prompt-show`, `prompt-history`, `prompt-render`, `prompt-version-list`, `prompt-lineage`, and `prompt-fork` resolution through a UUID-or-unique-exact-name contract; duplicate names now require an explicit UUID rather than selecting an arbitrary prompt.
- Restored prompt updates now roll back the live SQLite prompt when version persistence fails, preserving the prior asset state and version history.
- Added `prompt-lineage <prompt-id-or-name>` as a read-only CLI view of a prompt's parent fork and child variants; text and `--json` output expose persisted lineage link IDs and creation timestamps without changing prompt assets, and duplicate exact names require an explicit UUID.
- Added `prompt-fork <prompt-id-or-name> --name "..."` as a bounded mutating CLI surface for creating a named variant without changing its source; it accepts an optional commit message and emits structured parent→child lineage with `--json`.
- Added `prompt-version-diff <base-version-id> <target-version-id>` as a read-only CLI comparison surface for two snapshots of the same prompt; text and `--json` output expose both version identities, changed fields, and the unified prompt-body diff without changing the live asset.
- Added `prompt-version-list <prompt-id-or-name>` as a read-only CLI surface for inspecting a prompt's version snapshots with bounded `--limit` and deterministic `--json` output; records expose version number, snapshot ID, timestamp, parent version, and commit message without changing the current prompt.
- Added `prompt-render <prompt-id-or-name>` as a provider-free CLI surface for rendering and validating local Jinja prompt variables from `--variables-json` or `--variables-file`; `--validate-only` supports readiness checks without emitting prompt text, while `--json` returns a deterministic result with detected variables, missing values, errors, and rendered text when valid.

### Fixed

- Replaced the flat root CLI help with a compact task-grouped card. It uses `COMMAND` in usage instead of repeating every command, keeps long command names with their descriptions, and directs users to command-specific help.
- Made default text `prompt-show` output readable and copy-friendly: metadata now has a clear operator layout, descriptions wrap at a bounded width, and non-empty prompt context is enclosed in blank-line-separated `<prompt_body>` / `</prompt_body>` delimiters. JSON output remains unchanged.
- Restored query-first ordering for `prompt-find <query>`: the command now sends the original natural-language query directly to semantic search and preserves its rank, while explicit metadata filters still apply afterwards. Intent-hinted, user-personalized ranking remains available through `suggest` and GUI recommendations.
- Aligned the CLI help and checked-in prompt-import sample with the implemented contract: `prompt-show` now advertises UUID-or-exact-name resolution, and `prompt-add` examples use the importer-visible `context` prompt-body field.
- Restored the prior SQLite prompt when synchronous Chroma embedding persistence fails during `update_prompt()`, then re-raised the storage error so a prompt asset cannot advance while its derived semantic-index record remains stale.

### Changed

- Improved text-mode `prompt-history` readability: each execution now has a distinct ASCII record block, and request, response, and error bodies render in separately labelled sections while preserving multiline content. JSON output remains unchanged.

- Added one bounded **description-match action clarity v1** follow-up on the existing prompt-list seam so visible description matches now expose `Matched in description` and the same `Inspect before reuse` handoff used for source/scenario matches, while preserving ranking, retrieval, persistence, and detail-view semantics.
- Added one bounded **detail-to-edit continuity v1** refinement on the existing inspect/detail seam so `WorkspaceHistoryController` now maps the refine-first decision `Refine before reuse` to the concrete next action `Edit Prompt before reuse`, matching the already-shipped shared detail-widget handoff cue without changing decision logic, widget structure, or any other next-action branch.
- Completed the bounded **search/filter narrowing completeness cue v1** slice on the existing `PromptFilterPanel` seam so the always-visible narrowing summary now also reflects active category and minimum-quality constraints alongside the already-shipped search, tag, and favorites cues, without changing filter semantics, ranking, search flow, or persistence.
- Aligned the remaining fork-lineage-only detail provenance wording with the existing shared decision-provenance family so the prompt detail widget now frames that case as `Decision basis: Based on fork lineage only.` while preserving the already-shipped limited-evidence and comparable-evidence wording.
- Reframed the canonical product SSOT roadmap so PromptManager now explicitly prioritizes **retrieval-to-action confidence**, **inspect/detail as a decision surface**, and **reuse/refine/fork continuity** ahead of broader trust-infrastructure, execution, and automation expansion, while keeping the asset-first product identity unchanged.
- Clarified the active prompt-chain rollout ledger so remaining wording debt is now explicitly limited to opportunistic cleanup in supporting notes, while the shipped backend-managed bounded recent-history seam and release `0.22.25` stay treated as closed work.
- Added one bounded **workbench run-to-refine trust cues v1** slice so Workbench run status now points to the current refinement focus after each preview run, explains when fallback request selection came from a variable, prompt goal, or generic request, and keeps feedback-save messaging aligned with the same focus cue without widening the workflow beyond the existing workbench run/history seam.
- Added one bounded **workbench persistent refinement summary cue v1** slice so Workbench now keeps the last run's refinement focus visible in the always-on summary label and preserves that cue across helper actions like Brainstorm and AI Peek, without adding new panels or expanding the workflow beyond the existing workbench summary/helper seam.
- Added one bounded **workbench refinement cue neutral reset guard v1** slice so focused Workbench coverage now explicitly proves a fresh blank session clears any previously visible persistent refinement focus and returns the summary label to its neutral state, without changing runtime behavior because the reset seam already worked correctly.
- Added one bounded **workbench template restart continuity guard v1** slice so focused Workbench coverage now explicitly proves switching into a fresh template session replaces any stale persistent refinement focus with the template's own neutral summary, without changing runtime behavior because the template restart seam already reset correctly.
- Added one bounded **workbench wizard restart continuity guard v1** slice so Workbench wizard updates now clear any stale persistent refinement focus before rendering the wizard-owned summary, and focused coverage explicitly proves the summary returns to wizard content instead of leaking the prior run's cue.
- Added one bounded **workbench helper-to-run continuity guard v1** slice so focused Workbench coverage now explicitly proves a fresh preview run after Brainstorm or AI Peek replaces the older helper-carried refinement cue with the new run's own summary and status messaging, without widening behavior beyond the existing helper/run seam.
- Added one bounded **workbench feedback-after-helper continuity guard v1** slice so focused Workbench coverage now explicitly proves saving feedback after a helper-assisted follow-up run still targets the latest run's refinement focus and feedback payload, rather than any stale helper-carried context.

## [0.22.25] - 2026-05-08

### Added

- Added one bounded **prompt chain recent-history alignment v1** so prompt chains now expose one shared backend-managed bounded recent-run seam across backend, GUI, and CLI: the GUI recent-runs panel now reads manager history instead of a panel-local session ledger, `prompt-chain-show` keeps a lightweight recent-run section, and the new `prompt-chain-history` command adds bounded `--chain-id` / `--limit` / `--json` inspection without implying durable persistence across restarts.

- Closed the bounded **Prompt Chain semantics / recent-history alignment** cycle in the active rollout ledger by marking backend-owned `run_status`, explicit `final_step_*` vs `terminal_step_*`, and unified GUI/CLI recent-history consumption as delivered, while narrowing docs language from older `persisted history` wording to the current process-local backend-managed recent-history seam.

- Closed the bounded **Prompt Chain Clarity / Continuity** cycle by marking `docs/plans/2026-04-29-prompt-chain-clarity-continuity-roadmap.md` complete after shipping the full planned batch: GUI step-handoff continuity, clearer `Final chain result` wording, a guard-only neutral reset proof, and calmer CLI output cues for `prompt-chain-show` / `prompt-chain-run`, all kept on existing prompt-chain presentation seams without chain-engine expansion or product repositioning.

- Added one bounded **prompt chain CLI output legibility v1** on the existing prompt-chain show/run console seam so `prompt-chain-show` now renders calmer step structure lines (`Prompt:` / `Failure:`) and `prompt-chain-run` now distinguishes `Input to chain`, `Final chain result`, and `Chain outputs`, improving terminal readability without changing chain execution logic or introducing a new API/export surface.

- Added one bounded **prompt chain neutral empty-state / reset guard pack v1** on the existing Chain run-result seam so focused dialog coverage now proves clearing results returns the pane to a neutral empty state and a second run replaces prior result cues instead of appending stale text, while leaving runtime behavior unchanged because the seam already reset correctly.

- Added one bounded **prompt chain final-output emphasis v1** on the existing Chain run-result seam so the terminal summary block now renders as `Final chain result` instead of `Chain summary`, making the end result easier to distinguish from intermediate step output without changing chain execution logic, persistence, or CLI behavior.

- Added one bounded **active narrowing summary cue v1** on the existing prompt-library filter-panel seam so operators now see one always-visible summary that stays calm in the broad state (`Showing all prompts`) and flips to a compact combined narrowing cue when search/filter constraints are active, without changing ranking, persistence, or broader prompt-list semantics.

- Added one bounded **search-query continuity cue v1** on the existing prompt-library filter/search seam so the active narrowing summary now reflects the live search text and resets cleanly to `Showing all prompts` when search is cleared, without changing ranking, persistence, or CLI/headless behavior.

- Added one bounded **neutral reset-state guard pack v1** on the existing prompt-library filter seam so regression coverage now explicitly proves the combined search + tag + favorites narrowing summary returns to `Showing all prompts` after the full reset path, while leaving runtime behavior unchanged because the seam already reset cleanly.

- Added one bounded **prompt chain run handoff clarity v1** on the existing Chain run-result seam so later successful steps now explicitly show `Input from previous step output`, making the linear step-to-step flow easier to read without changing chain execution logic, storage, or branching behavior.

- Closed the bounded **Prompt-Library Search / Filter Continuity** cycle by marking `docs/plans/2026-04-29-prompt-library-search-filter-continuity-roadmap.md` done after shipping one small operator-facing summary cue cycle: combined narrowing visibility, live search-query continuity, and a guard-only neutral reset proof, all kept on the existing filter/search seam without changing ranking, persistence, or broader retrieval architecture.

- Added one bounded **prompt-history status/window filters v1** slice so operators and local AI assistants can now narrow `prompt-history <prompt_id-or-name>` with `--status <success|failed>` and `--window-days <n>`, keeping console evidence review focused on exact execution outcomes and bounded recent windows while composing with the existing `--limit` and `--json` output.

- Closed the bounded **CLI / API Console Access** cycle by marking `docs/plans/2026-04-29-cli-api-console-access-roadmap.md` done after shipping the full read-first console surface set: `prompt-show`, `prompt-find`, deterministic JSON output for both reads, and `prompt-history` with structured output plus bounded status/window filters, all kept on the existing product model without adding a separate API/backend layer.

- Added one bounded **prompt-history JSON output v1** slice so operators and local AI assistants can now inspect read-only per-prompt execution evidence as structured JSON with `prompt-history <prompt_id-or-name> --json`, including canonical prompt fields, prompt-level analytics when available, and recent execution records in a deterministic pretty-printed payload.

- Added one bounded **prompt-history CLI seam v1** slice so operators and local AI assistants can now inspect read-only per-prompt execution evidence with `prompt-history <prompt_id-or-name>`, including aggregate execution metrics when available plus recent execution rows with status, duration, rating, model, token totals, request text, response preview, and error details.

- Added one bounded **prompt-find source/active filters v1** slice so operators and local AI assistants can now narrow `prompt-find <query>` results with `--source <value>` and `--active <true|false>`, using exact case-insensitive source matching plus deterministic active-state filtering that composes with the existing text query, `--limit`, `--json`, and category/tag filters.

- Added one bounded **prompt-find category/tag filters v1** slice so operators and local AI assistants can now narrow `prompt-find <query>` results with `--category <value>` and `--tag <value>`, using exact case-insensitive matching that composes with the existing text query, `--limit`, and `--json` output.

- Added one bounded **prompt-find JSON output v1** slice so operators and local AI assistants can now read deterministic structured prompt lists from the console with `prompt-find <query> --json`, reusing canonical `prompt.to_record()` entries in a pretty-printed JSON array while preserving existing query semantics and `--limit` behaviour.

- Added one bounded **prompt-show JSON output v1** slice so operators and local AI assistants can now read one prompt as structured JSON with `prompt-show <prompt_id-or-name> --json`, reusing the canonical `prompt.to_record()` payload for deterministic console consumption.

- Added one bounded **prompt-find CLI seam v1** so operators and local AI assistants can now list prompts from the console with `prompt-find <query>`, using case-insensitive matching over `name`, `description`, `category`, and `tags`, a default `--limit 10`, and a compact deterministic output format `id | name | [category] | tags`.

- Expanded the bounded **prompt-show CLI seam v1** so operators and local AI assistants can now read one prompt asset from the console by UUID or exact prompt name via `prompt-show <prompt_id-or-name>`, while keeping the same deterministic text output for `id`, `name`, `description`, `category`, `tags`, `source`, `active`, and `context` when present, and returning exit code `4` when no exact UUID or name match is found.

- Added one bounded **prompt-show CLI seam v1** so operators and local AI assistants can now read one prompt asset from the console by UUID via `prompt-show <prompt_id>`, with deterministic text output covering `id`, `name`, `description`, `category`, `tags`, `source`, `active`, and `context` when present, plus explicit exit codes for invalid identifiers (`5`) and missing prompts (`4`).

- Closed the bounded **Capture / Reopen / Refine Entry Clarity** cycle by marking `docs/plans/2026-04-29-capture-reopen-refine-entry-clarity-roadmap.md` done after shipping the four planned slices: a raw-input posture cue for `Quick Capture`, a reopen continuity cue for `Recent Prompts`, a calmer advisory-entry summary for `Promote Draft`, and a guard proving those entry cues remain dialog-local by design.
- Added one bounded **entry-clarity locality guard** in `tests/test_retrieval_cues_parity.py` so the shipped `Quick Capture`, `Recent Prompts`, and `Promote Draft` entry cues are now explicitly locked as dialog-local wording and kept out of shared analytics fields like `decision_summary`, `next_action_summary`, and `freshness_summary`, without changing runtime behavior or widening into CLI/headless parity.
- Added one bounded **Promote Draft advisory entry wording v1** refinement in the existing `Promote Draft` dialog so the generic similar-match summary now explicitly says `Review an existing match or continue promoting this draft as a new prompt.`, improving entry-point clarity without changing similarity scoring, button semantics, or introducing a duplicate-management workflow.
- Added one bounded **Recent reopen intent cue v1** refinement in the existing `Recent Prompts` dialog so the top summary now makes the reopen posture more explicit (`...to continue refining it.`), improving operator clarity for returning to recent prompt assets without changing ordering, persistence, or turning the dialog into a history browser.
- Added one bounded **Quick Capture entry clarity v1** cue in the existing `Quick Capture` dialog so operators now see a compact always-visible reminder that the dialog accepts a raw prompt/query and only performs bounded cleanup of obvious outer wrappers before saving the draft, without changing capture semantics, storage, or introducing a richer preprocessing workflow.
- Added a new operator-facing `prompt-add` CLI command as a friendly alias for adding or updating prompts from JSON on the command line. It supports the same `--dry-run` preview and `--no-overwrite` safety controls as `catalog-import` while making the single-prompt workflow more obvious.
- Extended `prompt-add` so operators can also create one prompt directly from inline CLI flags like `--name`, `--description`, and `--prompt-text`, without preparing a JSON file first.
- Extended `prompt-add` again with `--json` and `--from-stdin` so a single prompt payload can be passed directly as a JSON string or piped from standard input while still using the same catalog-import backend.
- Added `prompt-add --input-file` as an explicit single-payload file alias for operators who want file-based input without relying on the positional PATH form.
- Added prompt-add payload validation before importer execution so malformed JSON inputs now fail early with explicit missing-field or non-object entry errors instead of a vague zero-change preview.
- Added a checked-in sample payload at `examples/prompt-import-example.json` so operators have a ready-to-run JSON template for CLI prompt creation.
- Added a new `catalog-import` CLI command so operators can add normal prompts to the local catalog from JSON without using the GUI. The command supports non-destructive `--dry-run` previews, imports a single JSON prompt object or a directory of JSON files through the existing catalogue importer, and updates same-name prompts by default unless `--no-overwrite` is supplied.
- Documented the new JSON import path in `README.md` as the recommended CLI-first way to seed the prompt catalog.
- Closed the bounded `Workspace Handoff Continuity` cycle on the existing `PromptActionsController.open_prompt_in_workspace()` seam by landing three guard-only slices that verify the already-shipped operator cues without changing runtime behavior, storage, analytics flow, or workflow semantics: the generic workspace handoff still seeds the prompt body without executing and keeps one explicit validate/refine next step, the stale-validation variant remains intentionally stronger than the generic handoff hint, and the handoff status/toast path stays action-local without leaking into copy / execute / detect analytics side effects.
- Closed the bounded `Prompt Actions Clarity` cycle on the existing prompt-actions seam by adding guard-only coverage for the already-shipped action wording: `Show Description` empty-state guidance remains explicitly verified as covered by existing behavior, while new focused prompt-actions tests now lock the shipped distinctions between `Duplicate Prompt` vs `Fork Prompt`, `Similar Prompts` vs direct execution / ordinary search language, and `Execute Prompt` vs `Execute as Context…`, without changing runtime behavior, storage, or workflow semantics.
- Added one bounded retrieval/discovery confidence pass on the existing prompt-list model seam so active-search rows can now expose `Matched in scenario` for promoted matching scenario previews and `Matched in title` for visible title-only match paths, while preserving the earlier `Matched in source` cue and keeping ranking, persistence, and CLI/headless behavior unchanged by design.
- Added one focused retrieval/discovery ledger closure for the prompt-list guard pack by reconciling the stale roadmap `pending` marker to the current tested reality: the intended reset-on-clear, inactive-search no-op, prompt-list cue/preview parity, and state-specific negative guards are already covered by the existing prompt-list model/coordinator regression set, so no extra runtime seam or CLI/headless expansion was introduced.
- Added one bounded retrieval/discovery reason cue on the existing prompt-list model seam so active-search rows that promote a credible source preview can now expose `Matched in source` via `PromptListModel.MatchReasonRole`, improving search-result legibility without changing ranking, persistence, or widening into a new retrieval workflow.
- Added one bounded Recent-row metadata visibility pass in the existing `Recent Prompts` dialog so each recent entry now shows a visible second line with compact `Modified ... • Category: ...` context, improving reopen choice clarity without new persistence, ranking, or workflow changes.
- Added one bounded tag-filter visibility pass in the existing prompt-library filter panel so the active tag state now stays visible as a compact `Tag filter: ...` cue, improving retrieval clarity without changing filter semantics, persistence, or widening into a filter redesign.
- Added one bounded filter-state continuity cue in the same prompt-library filter panel so active search now makes the disabled sort path explicit with `Sort locked during search`, improving list-reading continuity without changing search, ranking, or persistence semantics.
- Added one bounded filter-cue locality guard closure in `tests/test_retrieval_cues_parity.py` so the prompt-library helper cues (`Tag filter: ...`, `Sort locked during search`) are explicitly locked to the GUI filter-panel seam and kept out of shared analytics/headless fields such as `decision_summary`, `next_action_summary`, and `freshness_summary`, without changing runtime behavior or widening into CLI parity work.
- Added one bounded description-availability clarity pass on the existing `Show Description` action so prompts with no saved description now keep the current dialog title while adding one compact next-step hint (`Inspect the prompt body or add a short description for faster reuse.`), improving inspect/reuse readiness without changing metadata, storage, or detail-flow structure.
- Added one bounded execute-as-context empty-state clarity pass on the existing `Execute as Context…` action so prompts without a stored body now keep that action disabled but expose a compact tooltip explaining the requirement (`Execute as Context requires a stored prompt body. Add prompt text before using this action.`), improving reuse legibility without changing execution behavior, storage, or workflow structure.
- Added one bounded fork-action clarity pass on the existing `Fork Prompt` action so the prompt context menu now exposes a compact tooltip (`Create a fork linked to this prompt and open it for editing.`), making the lineage-preserving reuse path easier to distinguish from plain duplication without changing fork behavior, storage, or editor flow.
- Added one bounded similar-prompts action clarity pass on the existing `Similar Prompts` action so the prompt context menu now exposes a compact tooltip (`Show recommendation results for prompts similar to this one.`), making the recommendation path easier to distinguish from ordinary search without changing callback behavior, ranking, or presenter flow.
- Added one bounded duplicate-prompt action clarity pass on the existing `Duplicate Prompt` action so the prompt context menu now exposes a compact tooltip (`Create an editable copy of this prompt without fork lineage.`), making plain duplication easier to distinguish from forking without changing callback behavior, editor flow, or storage.
- Added one bounded execute-prompt action clarity pass on the existing `Execute Prompt` action so the prompt context menu now exposes a compact tooltip (`Run this prompt immediately using its stored text.`), making immediate execution easier to distinguish from context execution without changing execution flow, enable/disable rules, or storage.

### Changed

- Clarified `docs/README-DEV.md` so PromptManager quality expectations are now explicitly split into three layers: blocking release/merge gate (matching `.github/workflows/quality-gates.yml`), required bounded slice verification for touched work, and non-blocking debt scans / Pyright expansion probes for roadmap planning.
- Synced developer docs with the currently enforced type-checking scope by replacing stale wording that still implied the older `pyright main.py config` gate; the documented CI baseline now matches the real workflow command `pyright main.py config models`.
- Tightened the ordinary prompt-list search status so active text-search matches now surface `Showing search results — inspect a prompt for reuse details.`, giving one bounded handoff hint toward inspect without changing ranking, persistence, or turning ordinary search into a second recommendation layer.
- Tightened the similar-result list status cue so `show_similar_prompts()` now explicitly says `Showing similar prompts for '<name>'. Recommendation results only — inspect a prompt for reuse details.`, making recommendation-mode retrieval easier to distinguish from ordinary text search while also giving one bounded handoff hint toward inspect, without changing ranking, persistence, or adding a new results screen.
- Added one bounded retrieval/discovery trust-state cue on the existing prompt-list coordinator seam so prompt loading now exposes compact operator posture labels — `Browsing all prompts`, `Showing search results`, `No matches for search`, and `Search unavailable` — without changing ranking, persistence, presenter workflow, or widening into a new retrieval surface.
- Tightened inspect/detail no-history fallback so prompts with no recorded runs now keep the calm `Reuse as-is` decision while explicitly surfacing `Validate before reuse` as the next step, without adding synthetic evidence, new panels, or separate empty-state UI.
- Shortened inspect/detail `Decision` provenance wording so the existing cue now reads `Based on latest 2 comparable runs`, `Based on limited run evidence`, or `Based on fork lineage only`, keeping the same provenance logic and surface while making the source cue easier to scan.
- Tightened inspect/detail limited-evidence `Recommended next action` wording so thin-evidence paths now stay better aligned to evidence strength: fresh single-run prompts keep the neutral `Evidence: only one run available`, while stale/no-history and comparison-gap paths continue to use action-oriented guidance such as `Validate before reuse`, `Run another version before comparing`, `Add ratings before comparing`, and `Run again before comparing`.

## [0.22.24] - 2026-04-27

### Added

- Closed the current PromptManager delivery cycle as release `0.22.24`, consolidating the recent bounded inspect/detail, run-evidence, workspace-handoff, CLI-parity, and roadmap/SSOT sync work into one shipped version.

- Added one bounded **Recommended Next Action Cue v1** in the shared inspect/detail flow so prompts now surface a compact `Recommended next action:` cue derived only from existing lineage and run evidence, helping operators decide whether to reuse, refine, fork, or compare without adding new persistence, screens, or workflow branches.

### Changed

- Reordered the CLI `--print-settings` summary into a trust-first layout so the `Diagnostics` block now appears before raw path and provider details, keeping `Overall status`, precedence/source labels, and next-step guidance visible at the top of the validation flow.
- Tightened the top-level README positioning so PromptManager reads more clearly as a **local-first home for prompt assets**, with validation, history, analytics, chains, sharing, and other broader surfaces framed as supporting or secondary rather than co-equal product centers.
- Tightened inspect/detail `Recommended next action` wording so the compare path now uses `Compare before validating reuse` instead of the older `Compare runs before reuse`, making the operator guidance align better with the validation-first reuse posture.
- Tightened inspect/detail `Recommended next action` wording so the refine path now uses the same operator-facing phrase as the decision cue (`Refine before reuse`) instead of the more technical `Refine candidate` label.
- Tightened inspect/detail `Recommended next action` rendering so the cue now stays hidden when it would duplicate the visible `Decision` recommendation, preserving the bounded decision-support posture without adding new state, labels, or workflow branches.
- Tightened inspect/detail stale single-run guidance so prompts with only older validation evidence now keep the safe `Reuse as-is` decision while upgrading the next step to `Validate before reuse`.

### Fixed

- Tightened the shared detail action-handoff seam so the direct-reuse `Copy Prompt` cue no longer overrides the existing template-variable workspace cue when a template prompt is otherwise marked `Reuse as-is`, preserving the validation-first and variable-fill guidance on the same local widget seam.
- Tightened inspect/detail last-run evidence wording so the shared/template run summary now keeps `via <model>` attached to the leading `Last run: <status>` fact instead of splitting it into a detached fragment, making the summary read in a cleaner operator-first order while keeping comparison evidence and validation freshness on the existing seam only.
- Added one focused regression guard for the shared detail duplicate-suppression path so a previously hidden `Recommended next action` cue now stays suppressed again when the same `Decision` text returns after a temporary clear, without changing runtime behavior or adding new UI state.
- Added one bounded limited-evidence provenance cue so inspect/detail fallback decisions can now surface `Decision based on limited run evidence` when history exists but comparable run evidence is still too thin, keeping the explanation on the existing decision-support seam without adding persistence, review workflow, or a new panel.
- Added one bounded template-detail parity guard for the stale single-run inspect path so both detail surfaces are now explicitly locked to show the same `Reuse as-is`, `Decision based on limited run evidence`, `Validation freshness: stale`, and `Validate before reuse` cues without adding any new runtime seam or workflow.
- Added one bounded selection-clear regression guard on the existing workspace-history inspect seam so clearing the current prompt now stays explicitly locked to remove stale limited-evidence provenance, `Validate before reuse`, and `Validation freshness: stale` cues from both shared detail surfaces without adding any new runtime state or workflow.
- Added one bounded stale-validation-aware workspace handoff refinement so `Open in Workspace` now upgrades its existing status hint to `Prompt ready in workspace. Latest validation is stale — run current prompt before refining.` when the latest validation evidence is stale, while keeping the non-executing handoff and existing workspace toast unchanged.
- Added one bounded CLI/headless parity pass for evaluation cues so `history-analytics` can now surface compact per-prompt `decision`, `next`, and `freshness` lines from the same shared execution-summary semantics already used in inspect/detail, without introducing a separate CLI scoring model, new persistence, or divergent wording.
- Tightened inspect/detail governance posture by adding one bounded provenance cue under the existing decision summary, so decision-support surfaces can now explain whether a recommendation comes from `latest 2 comparable runs` or `fork lineage only` without introducing a review panel, extra persistence, or a second evidence model.
- Added one bounded replace-path inspect cue so clearly regressed candidate runs can now surface `Keep baseline` with the compact next step `Prefer baseline before reuse`, keeping the guidance inside the existing decision/next-action seams without approvals, new persistence, or a separate review workflow.
- Added one bounded validation-freshness inspect cue so latest run evidence can now append `Validation freshness: recent` or `Validation freshness: stale` to the existing run summary when `executed_at` is already available, without adding schedulers, background policy, or a separate validation panel.
- Tightened inspect/detail evaluation posture so prompts with run history but insufficient comparable evidence no longer fall through to a confident `Reuse as-is` next step; they now surface bounded missing-evidence guidance such as `Evidence: only one run available`, `Evidence: no comparable baseline yet`, `Evidence: missing rating for comparison`, or `Evidence: missing duration for comparison` using only existing run/history fields.
- Added one bounded matched-baseline inspect cue so equal latest/baseline runs now surface `Matched baseline` with a validation-first `Validate before reuse` recommendation, while non-equal compatible runs keep the compare path.
- Refined bounded compare-path inspect guidance so compatible unequal runs now distinguish `Compare improved run` with `Validate improved run before reuse` from `Compare regressed run` with `Validate baseline before reuse`, without changing run-history persistence or the existing run-summary evidence.
- Removed the dead legacy `Safe to compare` next-action mapping branch after the compare-cue split, and added a focused regression guard so stale wording now falls back safely instead of surfacing outdated compare instructions.
- Hardened inspect/detail workspace handoff guidance so opening a prompt in the workspace now also shows one bounded status hint (`Prompt ready in workspace. Run current prompt to validate before refining.`), keeping the non-executing reuse flow intact while making the expected next validation step explicit.
- Hardened shared inspect/detail cue recovery so a hidden duplicate `Recommended next action` now reappears if the matching `Decision` cue is later cleared, keeping bounded guidance visible after state transitions without adding new surfaces or persistence.
- Hardened inspect/detail next-action and run-evidence parity across the shared and template detail surfaces by centralizing the bounded decision-to-action mapping, preserving clean state when selection clears, and extending focused regression guards for fallback mappings, template-detail parity, and negative parity paths.
- Tightened CLI trust-first validation coverage so `--print-settings` now has focused regression guards proving `Next steps` stays inside the top `Diagnostics` block and ahead of raw config sections during remediation flows.

## [0.22.23] - 2026-04-12

### Added

- Added one bounded **Scenario-Matched Preview Priority v1** pass to the existing main prompt list so active plain-text search can prefer the first credible matching stored scenario over a non-matching generic description, while preserving the existing source-match override, no-search preview order, and single-line preview contract.
- Added one bounded **Favorites v1** slice so operators can mark a prompt as favorite from the shared detail flow, persist that prompt-local favorite state through the existing prompt storage path, and use one `Favorites only` filter in the existing prompt list surface without widening into collections, saved sets, pinning, or management panels.
- Added one bounded **Single-Turn User Prefix Strip v1** cleanup step in Quick Capture so a pasted prompt wrapped as one obvious outer `User:` turn can be stored without that wrapper, while `Assistant:`, `System:`, and transcript-like multi-turn input remain unchanged.
- Added one bounded **Body-Lead Preview Fallback v1** pass in the shared preview seam so prompts with weak or empty description/scenario/source metadata can still show one compact preview derived from the stored prompt body, without changing search ranking, list layout, or Quick Capture behavior.
- Added one bounded **Template Variable State Highlight v1** pass in `Template Preview` so each existing variable input now shows subtle local missing vs schema-invalid vs neutral styling without adding panels, buttons, helper text blocks, or workflow changes.
- Added one bounded **Usage Confidence Cue v1** in the shared detail view so prompts that already saw real use can show one quiet `Reuse signal: used N time(s)` cue from the existing `usage_count`, without adding analytics, ranking, or a new metrics panel.
- Added one bounded **Edit Dialog Promote Draft Shortcut v1** so draft prompts being edited can hand off directly into the existing `Promote Draft` flow without backing out to the detail view, using one safe apply-first confirm when unsaved changes exist.
- Added one bounded **Source-Matched Preview Priority v1** pass to the existing main prompt list so an active plain-text search can let a credible matching `Source: ...` cue become the preview line without changing no-search preview priority, ranking, filtering, selection, or list layout.
- Added one bounded **Search Match Highlight v1** pass to the existing main prompt list so active plain-text search can subtly emphasize matching text already visible in the title row and bounded preview line without changing ranking, filtering, selection, or list layout.
- Added one bounded **Template Workspace Handoff Cue v1** in the shared prompt detail flow so `Open in Workspace` explains that Workspace is the next handoff path for filling detected template variables while keeping button labels, action semantics, and the existing plain-prompt tooltip behavior unchanged.
- Added one bounded **Likely Duplicate Cue v1** in the `Promote Draft` advisory flow so matching normalized draft/existing prompt bodies surface a stronger `Likely duplicate` warning and selected-action wording without blocking `Promote as New` or widening into a duplicate-management workflow.
- Added one bounded **Duplicate Reason Cue v1** in the `Promote Draft` advisory flow so the currently selected `Likely duplicate` or `Very close match` can explain itself with one short reason in the advisory summary without adding row-level noise, a compare screen, or score-heavy UI.
- Added one bounded **Prompt Label Strip v1** normalization step in Quick Capture so a single obvious outer `Prompt:`, `User prompt:`, or `System prompt:` wrapper is removed before storing while ambiguous, empty, and transcript-like input remains unchanged.
- Added one bounded **Template Variable Cue v1** in the shared prompt detail flow so prompts with detected template variables surface one compact `Requires variables: ...` cue without widening into a template dashboard, metadata dump, or new panel.
- Added one bounded **Template Missing Variables Cue v1** in `Template Preview` so valid templates with incomplete inputs show one compact `Missing variables: ...` blocker summary near the existing preview/status surface without adding autofill, a wizard, or a new validation panel.
- Added one bounded **Blockquote Unwrap v1** normalization step in Quick Capture so a fully quoted pasted prompt can lose one obvious outer `>` wrapper before storing while mixed or effectively empty quoted input remains unchanged.

### Fixed

- Added focused regression coverage for active-search scenario-priority preview behavior, including matching-scenario promotion over a non-matching description, unchanged source-match precedence, matching-description retention, and preview highlight spans on the chosen scenario line.
- Added focused regression coverage for Favorites v1 across prompt-model serialization, repository persistence, shared detail toggle wiring, and favorites-only list filtering while keeping the slice local to prompt storage, detail action, and list filtering.
- Added one bounded **Favorites-only visibility v1** refinement on the existing filter-panel seam so `Favorites only` now keeps an always-visible helper cue (`Favorites filter: all prompts` / `Favorites filter: favorites only`) without changing favorites filtering semantics, ranking, or persistence.
- Added one bounded **Favorite-toggle continuity hint v1** refinement on the shared detail seam so the add-favorite tooltip now points operators to later retrieval through `Favorites only`, without changing favorite persistence, button behavior, or list filtering semantics.
- Added focused regression coverage for Single-Turn User Prefix Strip v1, including stripped inline/multiline `User:` cases and unchanged bare, transcript-like, `Assistant:`, and `System:` inputs.
- Added focused regression coverage for Body-Lead Preview Fallback v1, including body-fallback rendering when metadata is weak, unchanged stronger preview-priority paths, weak-body silence, and similar-match row reuse through the shared preview helper.
- Added focused regression coverage for template-preview variable state styling, including missing, schema-invalid, and corrected-neutral transitions at the existing widget seam.
- `Execute as Context` no longer duplicates the prompt body as both system instructions and an extra `Context:` block in the user payload, and now runs through one transient context-execution path that sends the prompt body as context and the entered task as the user request.
- LiteLLM execution no longer sends `reasoning` payloads to `gpt-4.1`, preventing Azure `400 Bad Request` failures on that model family while keeping reasoning-effort payloads for supported reasoning models such as `gpt-5` and `o*`.
- Added focused regression coverage for bounded usage-confidence cue rendering, including visible plural/singular wording and clean zero-usage silence.
- Added focused regression coverage for the draft-only editor handoff path, including visible shortcut gating, unsaved-change confirm handling, and save-then-promote flow reuse.
- Prompt search failures now preserve one sanitized backend detail line in the existing `Unable to search prompts` popup path when Chroma returns a useful message, while noisy traceback-only failures still fall back to the generic search error text.
- Added focused regression coverage for active-search source-priority preview behavior, including no-search fallback stability, weak-source guardrails, and preview-role refresh when search changes the chosen preview text.
- Added focused regression coverage for active-search and no-search prompt-list highlight behavior, including bounded title/preview match spans and delegate emphasis-run rendering.
- Added focused regression coverage for template-aware workspace handoff tooltips, including bounded variable-summary rendering and unchanged plain-prompt tooltip behavior.
- Added focused regression coverage for likely-duplicate promote-time advisory behavior, including stronger summary/button wording and precedence over the ordinary `Very close match` cue when normalized bodies are equal.
- Added focused regression coverage for bounded selected-match reason cues in `Promote Draft`, including likely-duplicate, very-close, weak-match, and non-selected-row cleanliness paths.
- Added focused regression coverage for Quick Capture prompt-label stripping, including stripped inline/multiline allowed labels and unchanged ambiguous, empty, and transcript-like inputs.
- Added focused regression coverage for shared detail template-variable cues, including visible, absent, and bounded-summary rendering paths.
- Added focused regression coverage for bounded template-preview missing-variable summaries, including compact `+N` rendering, clean preview-ready state, and syntax-error precedence.
- Added focused regression coverage for Quick Capture blockquote unwrapping, including single-line, multiline, mixed-content, and effectively-empty quoted input paths.

## [0.22.22] - 2026-04-11

### Added

- Added bounded **Quick Reuse** actions to the prompt detail view so operators can use one obvious `Copy Prompt` action for the stored prompt body or open it in the workspace without auto-running it.
- Clarified the bounded **Quick Capture** source field as simple source/provenance while continuing to store it on the draft prompt via the existing `source` path.
- Added one compact **When to use** cue to the prompt detail view when existing prompt data already contains a short credible usage signal (for example a saved scenario, description, or example text).
- Added bounded **Title Quality v1** for draft-origin prompts so Quick Capture and Draft Promote can derive or preserve short readable titles using one shared deterministic heuristic without widening the prompt model.
- Added a bounded **Retrieval Preview v1** secondary line to the main prompt list when existing description, scenario, or source data already provides a short credible distinguishing signal.
- Added one bounded **Similar Match Preview v1** cue to the Draft Promote advisory list so similar existing prompts expose a short visible distinguishing signal before the operator decides to open one or continue promoting as new.
- Added one bounded **Context Lead Usage Cue v1** fallback in the detail view so `When to use` can reuse a short credible lead-in from the prompt body when saved scenario, description, and example cues are absent.
- Added one bounded **Reuse Payload Tooltip v1** pass in the detail view so `Copy Prompt` and `Open in Workspace` explain their actual payload semantics, including disabled copy and description-only workspace fallback states.
- Added one bounded **Credible Source Cue v1** consistency pass so the detail view hides low-signal technical source markers and reuses the same credible-source logic already used by retrieval-preview paths.
- Added one bounded **Fence Unwrap v1** normalization step in Quick Capture so a pasted prompt wrapped in one obvious outer markdown code fence is stored as usable inner prompt text instead of raw wrapper noise.
- Added one bounded **Similarity Strength Cue v1** in the Draft Promote advisory list so very close existing matches surface a quiet visible `Very close match` cue without exposing raw numeric scores in the row, the advisory summary nudges more clearly when such a close match exists, the open-existing button copy strengthens to `Open Very Close Match` for the selected very-close case, and the calmer baseline wording now uses `Open Existing Match`.
- Added bounded **Catalog Readability Typography v1** across the shared prompt-list/detail catalog surfaces so retrieval preview rows keep a readable base font size and the shared detail widget uses slightly larger default typography for the title and key inspection text.

### Changed

- Clarified backlog and restart-document alignment so `Compare / Fork Clarity` is treated as delivered baseline work, the default next target shifts to `README / Positioning Cleanup`, and the top-level README keeps execution/analytics breadth framed as supporting rather than product-center behavior.
- Tightened the README below the fold so detailed feature sections are grouped by product role, making the prompt asset workflow clearly primary while execution, analytics, chains, sharing, voice, and other broader surfaces stay documented as supporting or secondary.

### Fixed

- Removed legacy `requirements.txt` and `requirements-dev.txt` from the repo so installation guidance now flows through `pyproject.toml` via `pip install -e .` / `pip install -e .[dev]` or the equivalent `uv pip install -e .` / `uv pip install -e .[dev]` flows, and aligned GUI dependency messages plus README/developer docs with that single-source setup.
- Unified body-only prompt copy labels on the prompt actions menu and prompt version history dialog under the shared `Copy Prompt` wording, while leaving distinct payload actions such as `Copy Snapshot` unchanged.
- Tightened prompt-detail clipboard reuse so `Copy Prompt` copies only the stored prompt body and no longer falls back to description-only payloads.
- Added focused regression coverage for the prompt-detail quick reuse happy path, including clipboard copy semantics and non-executing workspace handoff.
- Added focused regression coverage for quick-capture source input, source visibility in the inspect path after promote, and the existing draft-promotion source-preservation path.
- Added focused regression coverage for visible/absent usage cues and stable bounded rendering in the existing prompt detail flow.
- Added focused regression coverage for draft-title normalization in the bounded Quick Capture and Draft Promote seam, including placeholder/raw-title improvement and manual-title preservation.
- Added focused regression coverage for the bounded visible similarity-strength cue in the Draft Promote advisory list, including visible and absent row-level cue states, threshold-bound behavior, stronger summary copy for very close matches, and stronger open-existing button copy for the selected very-close case.
- Added focused regression coverage for the bounded catalog readability pass, including prompt-list preview font sizing and shared detail-widget readable default typography.
- Clarified fork lineage surfaces so new forks start at a visible `v1` baseline and fork summaries prefer `Forked from <prompt name>` over raw UUIDs when the parent prompt can be resolved.
- Added one bounded fork-difference cue in the prompt detail flow so forked prompts can show a compact `Changed from parent: ...` summary for meaningful parent-field changes without introducing a diff UI or new compare workflow.
- Upgraded `cryptography` from `46.0.6` to `46.0.7` to clear the current GitHub Dependabot advisory for `CVE-2026-39892` / `GHSA-p423-j2cm-9vmq`.

## [0.22.21] - 2026-04-04

### Added

- Added an advisory similar-prompt check to the **Promote Draft** flow so operators can review a short list of likely existing prompt assets before promoting a captured draft as a new catalog item.

### Fixed

- Added focused regression coverage for the bounded promote-time similarity paths, including no-match, some-match, continue-as-new, and open-existing behavior.

## [0.22.20] - 2026-04-04

### Added

- Added a bounded **Promote Draft** workflow that lets operators turn a quick-captured draft into a reusable prompt asset from the existing detail flow using the current update/persistence path.

### Fixed

- Added focused regression coverage for the draft-promotion happy path, including removal of the active draft marker while preserving existing provenance metadata.

## [0.22.19] - 2026-04-04

### Fixed

- Upgraded `litellm` from `1.80.7` to `1.83.0` to clear currently open GitHub Dependabot runtime advisories affecting vulnerable pre-`1.83.0` releases.
- Upgraded `cryptography` from `46.0.5` to `46.0.6` to clear the open DNS name-constraint validation advisory for older versions.

## [0.22.18] - 2026-04-04

### Added

- Added a compact **Quick Capture** flow that saves pasted raw prompt/query text as a draft prompt record using the existing catalog persistence, then opens the created record directly in the editor/detail workflow.
- Added a bounded **Recent** reopen flow from the main toolbar, backed by deterministic `last_modified` ordering with stable tie-breakers and no new persistence.
- Added always-visible prompt inspection cues in the detail view so captured/reopened prompts surface draft status, source, and last-modified metadata without opening the raw metadata panel.
- Added product-boundary documentation for the local-first prompt-asset posture, including a boundary SSOT, an alignment audit, and slice briefs/implementation notes for the 2026-04-04 core-loop alignment work.

### Changed

- Changed the prompt detail inspection line to render `last_modified` in a compact human-readable UTC format instead of raw ISO timestamps.
- Made **Quick Capture** the primary new-item toolbar action while keeping the full prompt creation and workbench flows available from the same menu.

### Fixed

- Added focused regression coverage for quick-capture draft creation handoff, recent prompt reopen ordering/selection, and detail-view inspection cues to keep the new core-loop UX bounded and stable.

## [0.22.17] - 2025-12-11

### Added

- Workspace prompt output and chat panes now support configurable font families, sizes, and colours (default `#B5CFED`). Settings UI exposes the controls, environment bindings exist for runtime configuration, and persistence ensures the preferences survive restarts.

## [0.22.16] - 2025-12-10

### Removed

- Deleted unused `typings/` and `unused/` directories and removed the associated `stubPath`/`extraPaths` configuration from Pyright now that no custom stubs are shipped.

## [0.22.15] - 2025-12-09

### Fixed

- LiteLLM offline and embedding checks now surface specific `PROMPT_MANAGER_*` environment variables in warnings, fall back to deterministic embeddings when credentials are missing, and keep the GUI/CLI in a safe offline state.
- Redis cache availability no longer raises during bootstrap; the Settings dialog and maintenance Redis tab display high-contrast banners indicating disabled or error states, with refresh controls gated when the cache is unavailable.

## [0.22.14] - 2025-12-08

### Added

- Introduced comprehensive token usage tracking: repository analytics now aggregate prompt/completion/total tokens, the `HistoryPanel` renders a dedicated Tokens column plus CSV/export fields, and the workspace result header reports per-run metrics along with rolling session totals.
- Added session + overall token summaries to the main workspace label and analytics dashboard, and exposed `PromptManager.get_token_usage_totals()` for CLI/GUI consumers so `python -m main history-analytics` can print window/overall token breakdowns alongside success rates.
- Updated README/README-DEV/CLI docs to describe the new tracking surfaces, ensuring teams know where to inspect per-run costs and how the session label reflects spend without leaving the desktop app.

## [0.22.13] - 2025-12-08

### Fixed

- Silenced LiteLLM's outstanding Pydantic ConfigDict deprecation spam (tracked in [BerriAI/litellm#9731](https://github.com/BerriAI/litellm/issues/9731)) and Python 3.13's new sqlite `ResourceWarning` for GC-closed connections during pytest + coverage runs by adding scoped `filterwarnings` entries so CI logs stay clean until upstream fixes land.

## [0.22.11] - 2025-12-07

### Added

- Added Rentry as the third share provider: `core.sharing.RentryProvider` now handles CSRF/token negotiation against `https://rentry.co/api/new` (per the [official CLI README](https://github.com/radude/rentry/blob/master/README.md), retrieved 2025-12-07), surfaces edit-code management notes via the GUI share controller, registers alongside ShareText/PrivateBin during bootstrap, and includes unit tests + documentation updates so contributors know the new workflow.

## [0.22.12] - 2025-12-07

### Added

- Added Google Programmable Search as the fifth web search provider: `PromptManagerSettings` now accepts `web_search_provider="google"` along with `PROMPT_MANAGER_GOOGLE_API_KEY` and `PROMPT_MANAGER_GOOGLE_CSE_ID`, the factory wires a `GoogleWebSearchProvider` that calls `https://www.googleapis.com/customsearch/v1` (per [developers.google.com/custom-search/v1/using_rest](https://developers.google.com/custom-search/v1/using_rest), retrieved 2025-12-07), GUI settings/tooltips and CLI summaries surface the new credentials, persistence guards keep both values out of `config.json`, and tests cover JSON/env loads plus provider success/error parsing.
- Updated README, README-DEV, and `docs/web_search_plan.md` with the new env vars, provider lists, and API documentation, ensuring contributors know how to configure Google Programmable Search alongside Exa/Tavily/Serper/SerpApi and how Random fan-out incorporates whichever providers have secrets configured.

## [0.22.10] - 2025-12-07

### Added

- Added PrivateBin as the second share provider: `core.sharing.PrivateBinProvider` now encrypts prompt/result payloads with PBKDF2 + AES-256-GCM before uploading via the PrivateBin JSON-LD API ([docs](https://github.com/PrivateBin/PrivateBin/wiki/API), retrieved 2025-12-07); the GUI registers it alongside ShareText, CLI summaries and README/README-DEV document the new `PROMPT_MANAGER_PRIVATEBIN_*` settings, and unit tests cover payload construction plus error handling.

## [0.22.9] - 2025-12-07

### Added

- Added SerpApi as the fourth web search provider: `PromptManagerSettings` now accepts `web_search_provider="serpapi"` with a `PROMPT_MANAGER_SERPAPI_API_KEY`/`SERPAPI_API_KEY` secret, the factory wires a `SerpApiWebSearchProvider`, tooltip copy and the settings dialog gained a SerpApi option, CLI/settings summaries mask the new credential, runtime persistence skips the secret, and tests cover HTTP success/error flows plus env loading and JSON persistence.
- Updated README, README-DEV, and `docs/web_search_plan.md` with the SerpApi configuration details and cited [serpapi.com/search-api](https://serpapi.com/search-api) (retrieved 2025-12-07) so contributors know how to issue `GET https://serpapi.com/search` with `q`/`num`/localization parameters and parse the resulting `organic_results`.

## [0.22.8] - 2025-12-07

### Added

- Added Serper.dev as the third web search provider: `PromptManagerSettings` now accepts `web_search_provider="serper"` along with a `PROMPT_MANAGER_SERPER_API_KEY`/`SERPER_API_KEY` secret, the factory wires a `SerperWebSearchProvider`, and random fan-out rotates between whichever of Exa/Tavily/Serper have credentials at runtime (tests cover HTTP success/error flows and configuration loading).
- Extended the Settings dialog Integrations tab, runtime settings service, GUI tooltips, persistence guards, CLI summaries, and `.env` helpers so Serper keys can be managed in-memory alongside Exa/Tavily without ever touching disk.
- Updated README, README-DEV, and `docs/web_search_plan.md` with the new provider, env var matrix, and API references (Elastic AutoGen tutorial + Rui Ramos Serper quickstart) so contributors know how to request `https://google.serper.dev/search` with `X-API-KEY` headers and parse the `organic` documents.

## [0.22.7] - 2025-12-07

### Added

- Added Tavily as the second web search provider: `PromptManagerSettings` now accepts `web_search_provider="tavily"` plus a `PROMPT_MANAGER_TAVILY_API_KEY`/`TAVILY_API_KEY` secret, the factory builds a Tavily-backed provider when selected, and `python -m main --print-settings` surfaces masked credentials for both providers.
- Extended the Settings dialog Integrations tab, runtime settings service, CLI summaries, and persistence guards so operators can enter/manage Tavily keys in-memory alongside Exa.
- Documented the new provider in README/README-DEV, refreshed the web search integration plan with Tavily API details (`docs.tavily.com/documentation/api-reference/endpoint/search`, retrieved 2025-12-07), and updated `.memo` knowledge for future contributors.
- Added Tavily-focused unit tests covering provider parsing, HTTP failure handling, and configuration loading to keep parity with the existing Exa coverage.
- Introduced a "Random" web search provider option that rotates calls between Exa and Tavily whenever both keys are configured (and falls back to the available provider), including GUI/CLI copy and tests documenting the behaviour.

## [0.22.6] - 2025-12-06

### Changed

- Simplified prompt chains to accept a single plain-text input that automatically flows through each step: the Chain tab now drops JSON variable editors and schema panels in favour of a persistent text field, the editor trims away per-step templates/conditions, and the CLI replaces `--vars-*` flags with `--input`/`--input-file`.
- Chain execution results and streaming previews now display the raw input text rather than JSON payloads, and the CLI/GUI both reflect the new failure-handling flag per step (defaulting to “stop chain”).

## [0.22.5] - 2025-12-05

### Added

- Prompt chain executions now share the default-on “Use web search” enrichment: the Chain tab exposes a persisted checkbox, the CLI gained a `--no-web-search` override, and the backend injects provider snippets ahead of every step when a web search service is configured.

## [0.22.4] - 2025-12-05

### Added

- Embedded the Prompt Chain manager directly inside the main window as a **Chain** tab (next to Template) so operators can review/import/run chains without opening a separate dialog.

### Removed

- Removed the redundant Prompt Chains toolbar button now that the Chain tab is always visible.

## [0.22.3] - 2025-12-04

### Added

- Captured the staged Exa integration plan in `docs/web_search_plan.md` and implemented a provider-agnostic web search service with an Exa-backed provider plus PromptManager wiring so future workflows can issue live searches.
- Extended the configuration layer, CLI summary, runtime settings service, and persistence guards with `web_search_provider`/`EXA_API_KEY` awareness to keep credentials in memory only while still surfacing provider health in `python -m main --print-settings`.
- Added an **Integrations** tab to the Settings dialog so operators can pick the active provider and enter their Exa API key without editing environment variables; values flow through the runtime settings service and remain transient on disk.
- Workspace toolbar now includes a default-on “Use web search” checkbox; when enabled and Exa is configured, prompt executions automatically fetch the top summaries/highlights from the web and prepend them to the request so runs include fresh context. Uncheck it to force offline-only behaviour per run.

### Changed

- Workspace web context enrichment now includes every available snippet/highlight returned by the provider and, whenever the combined snippets exceed ~5,000 words, compacts them via the configured fast LiteLLM model before prepending to prompt executions.

## [0.22.2] - 2025-12-04

### Added

- Introduced a native Prompt Chain editor dialog so operators can create, edit, and delete chains inside the GUI, complete with schema fields, ordered step management, and per-step condition controls.
- Wired the Prompt Chains manager to the new editor, added toolbar actions for New/Edit/Delete, and documented the workflow so teams no longer need to hand-edit JSON for routine changes.

## [0.22.1] - 2025-12-04

### Added

- Added a **Prompt Chains** toolbar button and management dialog so operators can review chain descriptions, steps, and variable schemas inside the GUI, import JSON definitions, and run chains with busy-indicator wrapped execution plus toast-confirmed refresh/import flows.
- Introduced a shared `chain_from_payload` helper that powers both the CLI (`prompt-chain-apply`) and the new GUI import action, ensuring JSON validation rules stay in sync across surfaces.

## [0.22.0] - 2025-12-04

### Added

- Introduced prompt chain data models, repository storage, and a PromptManager mixin so multi-step workflows can sequence prompts with JSON-schema validated variables, per-step history logging, and notification tracking.
- Added `prompt-chain-list`, `prompt-chain-show`, `prompt-chain-apply`, and `prompt-chain-run` CLI commands to manage chain definitions from JSON files, inspect step wiring, and execute chains with inline or file-provided variables.
- Updated README and developer guide with prompt chaining guidance, including JSON templates and feature overviews, ensuring teams can deploy the new automation workflow without reading code.

## [0.21.0] - 2025-12-03

### Added

- Added a LiteLLM text-to-speech model configuration (GUI + JSON/env support) so upcoming voice playback flows can target dedicated TTS endpoints without overloading the fast/inference chat models.
- Added a speaker button to the workspace result overlay that streams LiteLLM text-to-speech audio for the last run whenever `PROMPT_MANAGER_LITELLM_TTS_MODEL` and Qt Multimedia support are available.
- Added a LiteLLM TTS streaming toggle (default on) so audio playback can begin while LiteLLM streams bytes; fall back to full-file playback by setting `PROMPT_MANAGER_LITELLM_TTS_STREAM=false`.

## [0.20.0] - 2025-11-29

### Added

- Introduced the **Enhanced Prompt Workbench**: a dedicated modal workspace with a guided wizard, block palette, improved template editing, template variable dialogs, CodexExecutor Brainstorm/Peek/Run loops, and live history/feedback logging. Launch it via the new 🆕 toolbar button to scaffold prompts from scratch, remix existing templates, or iterate through runs before exporting into the catalogue.

### Changed

- Template preview widget now exposes programmatic variable population/refresh hooks so the Workbench (and future tooling) can keep placeholder forms in sync without user typing.
- Workbench runs accept empty “Test input” fields by reusing sample variable values or the prompt goal, keeping iterative flows moving without boilerplate text.

## [0.19.1] - 2025-11-29

### Added

- Added a dedicated Prompt Template Editor dialog (available from the main toolbar) with per-workflow editors, inline validation, and reset controls so operators can adjust LiteLLM system prompts without opening the full settings surface.

### Changed

- Settings application logic now supports partial updates, enabling focused dialogs (like the new template editor) to persist their data without clobbering unrelated runtime options.

## [0.19.0] - 2025-11-28

### Added

- Added an **Analytics** tab to the GUI that visualises usage frequency, LiteLLM model cost breakdowns, benchmark success, and intent success trends with switchable bar/line charts, adjustable look-back windows, and one-click CSV export; embedding health summaries now live alongside the charts.
- Extended the `diagnostics` CLI with an `analytics` target plus `--window-days`, `--prompt-limit`, `--dataset`, and `--export-csv` flags so terminal users can build the same dashboard snapshot (including embedding health) and persist datasets to CSV.
- Introduced a `core.analytics_dashboard` helper and new repository aggregate queries for model usage/benchmark stats, enabling future surfaces to reuse the same execution/benchmark/embedding metrics.

### Changed

- Diagnostics documentation and README sections now highlight both `diagnostics embeddings` and `diagnostics analytics`, clarifying how to obtain vector health checks or exportable performance snapshots.

## [0.18.0] - 2025-11-28

### Added

- Added a bordered **Share** panel beneath the prompt action buttons that lets users pick the data scope (body only, body + description, body + description + scenarios), optionally include metadata, and then choose a provider. The first provider ships via ShareText and automatically copies the resulting link to the clipboard while logging usage analytics.

### Changed

- Version bumped to `0.18.0` to reflect the new sharing workflow and UI changes.

## [0.17.9] - 2025-11-28

### Added

- Added an execution benchmark workflow powered by `PromptManager.benchmark_prompts`, a new CLI command (`python -m main benchmark …`), and summary output that surfaces duration/token usage plus existing history analytics so prompt authors can compare models without leaving the terminal.
- Added scenario refresh APIs (`PromptManager.refresh_prompt_scenarios`) with matching CLI (`python -m main refresh-scenarios <prompt_id>`) and a **Refresh Scenarios** button in the prompt detail pane so stored usage examples stay in sync with the latest LiteLLM suggestions.
- Extended the maintenance dialog with a **Category Health** table driven by new repository analytics, exposing per-category prompt counts, activation ratios, success rates, and last execution timestamps for rapid taxonomy audits; README/README-DEV now document the panel.
- Added a **Create Backup Snapshot** control to the maintenance dialog plus a `PromptManager.create_data_snapshot` helper so admins can zip the SQLite DB, Chroma directory, and a manifest before running destructive reset tasks; README/README-DEV document the workflow.

### Added

- ResponseStyle records now include a `prompt_part` classification so entries can represent response styles, system snippets, output formatters, or any other prompt component; the SQLite schema, repository helpers, and tests were updated accordingly.

### Changed

- The GUI Response Styles tab has been renamed to **Prompt Parts**, the dialog now captures the prompt part type, and detail/export views display the new metadata so teams can curate all prompt fragments from a single surface; README/README-DEV were refreshed to document the workflow.

## [0.17.8] - 2025-11-27

## [0.17.7] - 2025-11-26

### Added

- Added a pinned `pytest-xdist` dev dependency so the default `pytest -n auto` workflow can run under the project's managed environment without relying on globally installed packages.

## [0.17.6] - 2025-11-25

### Added

- Introduced a reusable `core.templating` module that wraps Jinja2 with strict undefined handling, custom `truncate`/`slugify`/`json` filters, and optional JSON Schema or Pydantic validation helpers so any surface can safely render prompt templates.
- Added a live **Template Preview** pane to the GUI workspace that renders the selected prompt with pasted JSON variables, validates payloads against optional schemas, and highlights missing/invalid fields inline before execution.
- Documented the new workflow in README/README-DEV and bundled `Jinja2` plus `jsonschema` in the dependency manifests.

## [0.17.5] - 2025-11-24

### Added

- Prompt description generation now falls back to a deterministic summary (built from name, category, tags, and a trimmed context snippet) whenever LiteLLM is unavailable or errors, keeping workflows moving even without external API access.
- History logging captures richer execution context—prompt metadata, runtime config (model, streaming, conversation length), and future response-style details—by extending `HistoryTracker.record_success` with a structured `context` payload.

## [0.17.4] - 2025-11-23

### Added

- Added a **Similar** action to the prompt list context menu that runs an embedding-based lookup and populates the prompt catalogue view with recommendations, helping users discover existing solutions before adding duplicates.
- Introduced a **Body size (long-short)** sort option so catalogues can be ordered by prompt body length when hunting for comprehensive templates or trimming oversized entries.
- Added a **Rating (high-low)** sort so teams can bubble the highest-rated prompts to the top when sharing favourites during reviews or audits.

## [0.17.3] - 2025-11-23

### Added

- Surfaced a **Prompt Templates** tab in the settings dialog that lists every LiteLLM system prompt (name, description, scenario, refinement) with inline editors, so teams can tailor the guidance without editing code.
- Added Reset and Reset-all controls that restore the baked-in defaults with a single click, making it safe to experiment with custom templates.
- Persist prompt template overrides via settings/configuration, propagate them through the factory, and ensure LiteLLM helpers respect the overrides immediately without restarting the app.

## [0.17.2] - 2025-11-22

### Changed

- Execute-as-context now remembers the most recent task description across sessions, pre-filling the dialog with whatever the user last entered so repetitive workflows stay fast even after restarting the app.

## [0.17.1] - 2025-11-22

### Added

- Added a **Clear** control to the workspace toolbar that immediately resets the pasted code form, Output tab, and chat transcript, ensuring users can begin a new workflow without manually clearing multiple panes.
- Updated README guidance so the new action is documented alongside Detect/Suggest/Run workflows.

## [0.17.0] - 2025-11-22

### Added

- Introduced a first-class **PromptCategory** data model with SQLite persistence, a `prompt_categories` table, and repository CRUD helpers, enabling teams to manage taxonomies without editing code.
- Added a `CategoryRegistry` that seeds defaults, loads optional JSON overrides (`PROMPT_MANAGER_CATEGORIES_PATH`/`PROMPT_MANAGER_CATEGORIES`), and exposes manager APIs for listing/creating/updating/toggling categories.
- Extended the GUI with a **Manage** button beside the category filter that opens the new Category Manager dialog (create/edit/archive flows plus inline validation).

### Changed

- Prompts now store a `category_slug` alongside the human-readable label; legacy records are backfilled automatically and prompt filters use the slug for stability.
- Prompt creation/update flows normalise categories through the registry so renames/archives propagate instantly across the catalogue.
- README and settings documentation now cover the taxonomy workflow and configuration hooks.

## [0.16.0] - 2025-11-22

### Removed

- Retired the Task Template feature entirely: removed the dataclass, SQLite schema, repository/manager APIs, GUI controls, dialogs, telemetry events, and tests. Quick actions now serve as the single way to seed the workspace with starter text, and documentation/settings have been updated accordingly.

## [0.15.2] - 2025-11-22

### Added

- Surfaced a dedicated LiteLLM embedding model field in the settings dialog and configuration persistence so semantic search can target any provider-supported embedding endpoint without editing JSON manually.

### Changed

- Switched the default embedding backend to LiteLLM, wiring the Prompt Manager to generate real embeddings (via `text-embedding-3-large` by default) instead of the deterministic hash stub, and updated documentation/templates to reflect the new requirement.
- LiteLLM embeddings no longer fall back to the conversational fast model when no embedding model is configured, preventing accidental 400s from completion-only deployments and keeping semantic search aligned with the configured embedding endpoint.

## [0.15.1] - 2025-11-19

### Changed

- Removed the Diff tab from the GUI result pane, dropped the supporting diff preview utility/tests, and refreshed documentation so executions now focus on the Output and Chat views.

## [0.15.0] - 2025-11-22

### Added

- Introduced **Response Style** data model with SQLite persistence, CRUD APIs, and repository/manger tests covering happy-path and failure handling.
- Added a dedicated Response Style tab (adjacent to Prompts/History/Notes) with New/Edit/Delete workflows, clipboard/markdown/export helpers, and a detail pane highlighting tone, voice, and formatting guidelines for the selected preset.
- Response Style dialog now accepts a single pasted phrase and auto-generates required metadata (name, description, format instructions, initial example) on save for rapid capture.
- Added a **Notes** tab beside Prompts/History that stores one-field prompt notes with create/edit/delete actions, clipboard copy, Markdown preview, and export-to-file support powered by the new PromptNote model.

### Changed

- Updated dialogs module to include a dedicated Response Style editor that mirrors the task template UX, ensuring reusable formatting guidance can be authored without touching the database.
- Refreshed README to document the Response Style registry feature.

## [0.14.0] - 2025-11-18

### Added

- Introduced *internal modularisation* of the **core.prompt_manager** component.
  - Converted former monolithic `core/prompt_manager.py` into a package.
  - Added `core/exceptions.py` centralising shared exception classes.
  - Added facades:
    - `core/prompt_manager/storage.PromptStorage` (persistence wrapper).
    - `core/prompt_manager/execution.PromptExecutor` (LLM execution wrapper).
    - `core/prompt_manager/engineering.PromptEngineerFacade` (prompt refinement wrapper).

### Changed

- Updated `core/prompt_manager/__init__.py` to re‑export new facades and
  maintain backward compatibility for existing imports.
- Bumped project version to **0.14.0** in `pyproject.toml`.

### Fixed

- Resolved test collection error in `gui/dialogs.py` when imported outside the
  `gui` package by adding a fallback import path.

## [0.13.14] - 2025-11-05

- Packaged a default Prompt Manager icon and set it as the Qt application/window icon so Windows builds display branded taskbar and shell visuals out of the box.
- Styled chat transcripts with a tinted background on user turns to improve visual separation during ongoing conversations.
- Added a settings control for choosing the user chat bubble colour, allowing teams to align the transcript with their theme.
- Introduced a light/dark theme toggle in the settings dialog and apply palette updates across the application.
- Updated the Info dialog to show the application icon and credit Icons8 as the icon source.

## [0.13.13] - 2025-11-05

- Added a dedicated LiteLLM inference model configuration alongside the existing fast model so future workflows can route tasks to latency-appropriate endpoints.
- Updated the settings dialog with tabbed navigation and dual model inputs while keeping secret handling unchanged.
- Introduced a LiteLLM routing matrix so each workflow can target the fast or inference tier independently from the settings dialog or JSON configuration.

## [0.13.12] - 2025-11-22

- Removed the `catalog-import` CLI command while keeping the GUI import workflow; catalogue entries can still be applied from JSON via the Import button, with export remaining available via CLI and GUI.
- Simplified documentation to reflect the GUI-focused import flow and removed references to automatic catalogue seeding.
- Added a Data Reset tab to the maintenance dialog with guarded actions to clear the SQLite prompt database, wipe Chroma embeddings, or reset all application data without touching settings.

## [0.13.11] - 2025-11-22

- Added an exit toolbar icon (and `Ctrl+Q` shortcut) that closes the GUI gracefully by running shutdown hooks before quitting.

## [0.13.10] - 2025-11-22

- Added a LiteLLM streaming execution mode with optional token callbacks so prompt runs can surface incremental output while histories persist aggregated responses.
- Introduced a `litellm_stream` configuration flag, surfaced it via the CLI settings summary, and extended documentation with environment variable guidance.
- Added a GUI toggle for LiteLLM streaming and live output updates in the workspace result pane.

## [0.13.9] - 2025-11-05

- Removed explicit LiteLLM timeouts across prompt execution, engineering, metadata generation, and embedding calls so long-running requests rely on provider defaults instead of failing after fixed client deadlines.

## [0.13.8] - 2025-11-22

- Added a Duplicate Prompt action to the prompt list context menu that opens a pre-filled editor for cloning existing entries before saving.

## [0.13.7] - 2025-11-22

- Added an Info dialog to the GUI toolbar that links to the author's GitHub profile and surfaces system CPU/architecture details alongside the project's open source license summary.
- Added an Execute Prompt action to the prompt list context menu that populates the workspace text window and runs the selection immediately via the configured AI backend.

## [0.13.6] - 2025-11-22

- Added a prompt catalogue overview on the Maintenance tab with live counts for prompts, categories, tags, stale entries, and recent updates, plus a manual refresh control.
- Exposed prompt catalogue statistics via `PromptManager.get_prompt_catalogue_stats` so other tooling can reuse the aggregated metrics.

## [0.13.5] - 2025-11-22

- Added a **Copy to Text Window** control in the GUI result pane that rehydrates the latest output into the workspace editor for rapid follow-up prompts without manual copying.
- Updated documentation to reference the new control and clarify the result workflow sequence.

## [0.13.4] - 2025-11-19

- Added scenario generation to the prompt editor, including a LiteLLM-backed generator with heuristic fallback when AI assistance is disabled.
- Persist usage scenarios in SQLite and surface them alongside the prompt body in the detail pane.
- Updated the GUI to display saved scenarios beneath each prompt body and refreshed documentation to describe the workflow.

## [0.13.3] - 2025-11-02

- Stop forwarding LiteLLM `drop_params` directives to Azure/OpenAI providers; configured keys are now stripped locally before requests, preventing `Unknown parameter: 'drop_params'` failures during prompt execution.
- Adjust LiteLLM fallback retries to reuse the stripped parameter set without injecting unsupported fields back into follow-up requests.
- Added optional `litellm_reasoning_effort` configuration so reasoning-capable models (gpt-4.1, o-series, gpt-5) can request `minimal`, `medium`, or `high` effort without code changes.
- Automatically switch embeddings to LiteLLM when an `embedding_model` is configured so semantic sync uses your OpenAI embedding choice out of the box.

## [0.13.2] - 2025-11-17

- Removed the bundled default prompt catalogue and associated packaging assets; catalogue imports now require an explicit JSON file or directory.
- Removed the `catalog_path` configuration knob; startup no longer consults settings for catalogue imports, and the GUI/CLI now require explicit paths each time.
- Added an Apply button to the prompt editor so changes can be saved without closing the dialog.
- LiteLLM name/description generators now retry without unsupported parameters (e.g., `max_tokens`) when models reject them.
- Added `litellm_drop_params` configuration support and propagate it through prompt execution, metadata generation, and prompt engineering so LiteLLM can pre-drop unsupported parameters per official guidance.

## [0.13.1] - 2025-11-16

- Applied palette-aware borders to the main Prompt Manager window and settings dialog so both stay visually distinct across light and dark themes.

## [0.13.0] - 2025-11-16

- Added a Render Output action in the GUI result pane that opens LLM responses as rendered Markdown within a dedicated preview window.
- Introduced a reusable markdown preview dialog so other workflows can surface formatted content without leaving the application.
- Updated project documentation to cover the new viewing option and guide users towards the Markdown preview button.

## [0.12.0] - 2025-11-15

- Added a LiteLLM-backed prompt engineering workflow that analyses and refines prompt bodies using the new meta-prompt ruleset.
- Exposed a **Refine** button in the prompt editor dialog that applies the improved prompt and surfaces analysis, checklist items, and warnings to the user.
- Introduced unit tests covering the prompt engineering helper and manager integration, plus updated documentation to describe the new capability.

## [0.11.1] - 2025-11-15

- Removed LiteLLM API key loading from JSON configuration files to prevent accidental secret leaks; credentials must now be supplied via environment variables or a secret manager.
- Added a checked-in `config/config.template.json` with non-secret defaults and scrubbed the local example config.
- Updated the settings dialog and documentation so LiteLLM API keys are never persisted to disk and existing configs remain valid.
- Enhanced `python -m main --print-settings` to display filesystem health checks and mask LiteLLM API keys while confirming model configuration.

## [0.11.0] - 2025-11-12

- Enabled multi-turn chat continuation in the GUI with **Continue Chat** / **End Chat** controls and a dedicated chat transcript tab.
- Persisted full conversations alongside each execution record and surfaced them in the history panel for review and export.
- Extended the LiteLLM execution pipeline to accept conversation context so follow-up turns reuse prior exchanges reliably.

## [0.10.0] - 2025-11-11

- Added a reusable notification centre with task tracking helpers and GUI integration (status indicator, history dialog).
- Surfaced detailed feedback for prompt execution, name/description generation, and embedding sync operations through notifications.

## [0.9.0] - 2025-11-11

- Tracked prompt usage in a single-user profile persisted to SQLite, powering personalised categories, tags, and recent history.
- Biased intent suggestions with stored preferences so frequently used categories surface first in GUI and CLI queries.
- Added regression tests for profile persistence along with lightweight collection stubs to keep factories decoupled from Chroma.
- Softened LiteLLM/Azure content filter failures with concise messaging and fallback-friendly handling in the GUI.

## [0.8.5] - 2025-11-10

- Added a keyboard-driven command palette (`Ctrl+K` / `Ctrl+Shift+P`) with quick actions mapped to common prompt workflows.
- Introduced configurable quick action shortcuts (`Ctrl+1`–`Ctrl+4`) and prompt matching logic for explain, debug, document, and enhance flows.
- Allowed users to define custom quick actions via settings/config JSON (including hints, templates, shortcuts, and prompt IDs) and added unit tests for the palette utilities.

## [0.8.4] - 2025-11-10

- Added automatic language detection and syntax highlighting to the GUI query workspace.
- Introduced reusable detection utilities and covered them with unit tests.
- Updated documentation to describe the highlighted workspace behaviour.

## [0.8.3] - 2025-11-10

- Added an Output/Diff view in the GUI result panel to compare generated text with the original request.
- Introduced a shared diff preview helper so other surfaces can reuse the same comparison logic.
- Covered the diff helper with unit tests to guard against regressions.
- Updated documentation to reflect the new diff viewer workflow.

## [0.8.2] - 2025-11-09

- Added prompt execution rating workflow in the GUI, storing per-run ratings and surfacing averaged quality scores in prompt details and filters.
- Persisted rating aggregates in SQLite with automatic migrations and updated CLI/manual saves to refresh prompt quality metrics.
- Extended history views, exports, and analytics logging to include captured ratings.

## [0.8.1] - 2025-11-09

- Wrapped the GUI prompt detail pane in a scrollable container to respect compositor size constraints on Wayland and avoid crashes when maximising the window with long prompt bodies selected.

## [0.7.0] - 2025-11-07

- Added configurable embedding backends (LiteLLM and sentence-transformers) with deterministic fallback and new settings/env variables.
- Introduced GUI workspace actions for intent detection, prompt suggestion, and clipboard copying.
- Split optional dependencies into extras (`cache`, `llm`, `embeddings`, `dev`) and refreshed installation docs/requirements.
- Added `python -m main suggest` CLI command to verify semantic retrieval results from the configured embedding backend.
- Logged intent workspace interactions to `data/logs/intent_usage.jsonl` for lightweight UX analytics.
- Added `python -m main usage-report` command to summarise logged workspace activity for feedback review.
- Auto-generate prompt names and descriptions via LiteLLM when the creation dialog fields are left blank.
- Added LiteLLM API version wiring (including Azure `AZURE_OPENAI_API_VERSION` alias) across settings, manager wiring, and generators.

## [0.8.0] - 2025-11-08

- Added LiteLLM-backed prompt execution with automatic history logging to the new `prompt_executions` table.
- Introduced `HistoryTracker` utilities and repository APIs for retrieving recent execution history per prompt or globally.
- Extended `PromptManager` with an `execute_prompt` workflow, public history accessors, and error handling for unavailable LiteLLM credentials.
- Updated the PySide6 GUI with **Run Prompt** / **Copy Result** actions and a result pane that surfaces execution metadata.
- Added a GUI execution history dialog showing recent runs, durations, and failure details with copyable request/response payloads.
- Added **Save Result** controls that let users annotate and persist the latest response manually, plus a filterable history tab with inline note editing and CSV export.
- Recorded prompt executions in analytics via the GUI usage logger and expanded unit tests to cover repository, history, and manager execution flows.

## [0.6.0] - 2025-11-06

- Added a lightweight intent classifier that biases semantic search results and surfaces top recommendations directly in the GUI.
- Introduced `catalog-import` and `catalog-export` CLI commands with diff previews, optional dry-run mode, and JSON/YAML export support.
- Extended the GUI toolbar with Import/Export actions and a catalogue diff dialog that mirrors the CLI workflow.
- Implemented structured catalogue diff planning to guard against accidental overwrites and provide richer logging.
- Added regression tests for catalogue diff/export, the new CLI commands, and intent-aware prompt suggestions.

## [0.5.0] - 2025-11-05

- Import the packaged prompt catalogue (or a user-supplied JSON directory) into SQLite and ChromaDB on startup.
- Add category, tag, and minimum-quality filters to the GUI alongside seeded prompt metadata.
- Provide LiteLLM-backed prompt-name suggestions derived from context when creating entries.
- Added in-app Settings dialog to configure catalogue path and LiteLLM credentials with persistence to `config/config.json`.
- Clarify the prompt editor by renaming the context field to “Prompt Body” in dialogs and detail views.
- Expose configurable `catalog_path` setting and environment variable override.
- Package the built-in catalogue for distribution and provide catalogue import helpers with unit tests.

## [0.4.1] - 2025-11-05

- Promote GUI launch to the default `python -m main` behaviour with `--no-gui` opt-out.
- Add graceful shutdown hooks for the `PromptManager` background worker and backends.
- Split GUI requirements into an optional extra (`pip install .[gui]`) and dedicated requirements file.
- Suppress noisy Chroma PostHog telemetry while keeping collection initialisation intact.
- Improve packaging metadata and configure setuptools package discovery for `pip install .`.
- Extend tests to cover GUI dependency fallbacks, offscreen detection, and manager shutdown.
