"""Bounded, provider-free CLI diagnosis before normal application startup."""

from __future__ import annotations

import csv
import json
import logging
import os
import sqlite3
import sys
import tempfile
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from config import SettingsError, load_settings
from config.settings import _read_dotenv_values  # pyright: ignore[reportPrivateUsage]

if TYPE_CHECKING:
    from config import PromptManagerSettings

Status = Literal["OK", "WARN", "FAIL", "SKIP"]

_ENVIRONMENT_VARIABLES = {
    "litellm_model": ("PROMPT_MANAGER_LITELLM_MODEL", "LITELLM_MODEL"),
    "litellm_inference_model": (
        "PROMPT_MANAGER_LITELLM_INFERENCE_MODEL",
        "LITELLM_INFERENCE_MODEL",
    ),
    "litellm_api_key": (
        "PROMPT_MANAGER_LITELLM_API_KEY",
        "LITELLM_API_KEY",
        "AZURE_OPENAI_API_KEY",
    ),
    "litellm_api_base": (
        "PROMPT_MANAGER_LITELLM_API_BASE",
        "LITELLM_API_BASE",
        "AZURE_OPENAI_ENDPOINT",
    ),
    "litellm_api_version": (
        "PROMPT_MANAGER_LITELLM_API_VERSION",
        "LITELLM_API_VERSION",
        "AZURE_OPENAI_API_VERSION",
    ),
    "embedding_model": ("PROMPT_MANAGER_EMBEDDING_MODEL", "EMBEDDING_MODEL"),
}


@dataclass(frozen=True)
class Check:
    """One bounded diagnostic result without user data or secrets."""

    id: str
    status: Status
    code: str
    message: str
    next_step: str | None = None


def _environment_presence(variable_names: tuple[str, ...]) -> dict[str, list[str] | None]:
    """Return present variable names by scope without reading values into reports."""
    result: dict[str, list[str] | None] = {
        "process": [
            name for name in variable_names if (os.getenv(name) or "").strip()
        ],
        "user": None,
        "machine": None,
    }
    if sys.platform != "win32":
        return result

    import winreg

    registry_locations = {
        "user": (winreg.HKEY_CURRENT_USER, r"Environment"),
        "machine": (
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
        ),
    }
    for scope, (hive, key_path) in registry_locations.items():
        present: list[str] = []
        try:
            with winreg.OpenKey(hive, key_path, 0, winreg.KEY_READ) as key:
                for name in variable_names:
                    try:
                        value, _ = winreg.QueryValueEx(key, name)
                    except OSError:
                        continue
                    if str(value).strip():
                        present.append(name)
        except OSError:
            result[scope] = None
            continue
        result[scope] = present
    return result


def _missing_setting_guidance(field: str) -> str | None:
    """Explain when a Windows environment variable exists outside this process."""
    variable_names = _ENVIRONMENT_VARIABLES.get(field, ())
    presence = _environment_presence(variable_names)
    process_names = presence["process"] or []
    user_names = presence["user"] or []
    machine_names = presence["machine"] or []
    if process_names:
        return (
            f"{field} environment variable is present in this process but not effective; "
            "check whether the explicit JSON configuration overrides it"
        )
    if user_names or machine_names:
        scopes = []
        if user_names:
            scopes.append("Windows User")
        if machine_names:
            scopes.append("Windows Machine")
        return (
            f"{field} is set in {' and '.join(scopes)} environment variables but is absent "
            "from this process; open a new PowerShell window and rerun doctor"
        )
    return None


def _config_source() -> tuple[bool, bool]:
    """Return (explicit config selected, effective config file exists)."""
    explicit = os.getenv("PROMPT_MANAGER_CONFIG_JSON") or _read_dotenv_values().get(
        "PROMPT_MANAGER_CONFIG_JSON"
    )
    if explicit:
        return True, Path(explicit).expanduser().is_file()
    return False, (Path("config") / "config.json").is_file()


def _storage_write_check(identifier: str, path: Path, label: str) -> Check:
    """Probe effective file creation/write/delete access without touching app data."""
    directory = path
    missing_directory = not directory.exists()
    if missing_directory:
        # On first run, the application creates storage directories itself. Probe
        # the nearest existing ancestor without creating the configured directory.
        directory = directory.parent
        while not directory.exists() and directory != directory.parent:
            directory = directory.parent
    if not directory.is_dir():
        return Check(
            identifier,
            "FAIL",
            f"{label}_DIRECTORY_UNAVAILABLE",
            f"{label} storage directory and writable parent are unavailable",
            "Check the configured storage path and its parent directories",
        )

    probe_path: str | None = None
    try:
        descriptor, probe_path = tempfile.mkstemp(prefix=".promptmanager-doctor-", dir=directory)
        with os.fdopen(descriptor, "wb") as probe:
            probe.write(b"PromptManager doctor storage probe\n")
            probe.flush()
        Path(probe_path).unlink()
    except OSError:
        if probe_path is not None:
            try:
                Path(probe_path).unlink(missing_ok=True)
            except OSError:
                pass
        return Check(
            identifier,
            "FAIL",
            f"{label}_STORAGE_NOT_WRITABLE",
            f"{label} storage directory does not allow temporary file creation, writing, and cleanup",
            "Grant the running user create, write, and delete access to the configured storage directory",
        )

    if missing_directory:
        return Check(
            identifier,
            "WARN",
            f"{label}_DIRECTORY_NOT_CREATED",
            f"{label} storage directory does not exist; nearest existing parent allows temporary writes",
            f"The application must be able to create {label.lower()} storage during startup",
        )
    return Check(
        identifier,
        "OK",
        f"{label}_STORAGE_WRITABLE",
        f"{label} storage directory allows temporary file creation, writing, and cleanup",
    )


def _catalog_check(db_path: Path) -> Check:
    """Read existing SQLite metadata without opening any writing connection."""
    if not db_path.exists():
        return Check(
            "local_catalog",
            "WARN",
            "DB_NOT_CREATED",
            "Local catalog has not been created yet",
            "Start PromptManager to create the local catalog",
        )
    if not db_path.is_file():
        return Check(
            "local_catalog",
            "FAIL",
            "DB_NOT_FILE",
            "Catalog path is not a file",
            "Choose a valid database path in your configuration",
        )
    # immutable=1 prevents creation of -shm and -wal, but deliberately ignores
    # uncheckpointed WAL content; do not claim a current snapshot in that case.
    wal = Path(f"{db_path}-wal")
    if wal.exists() and wal.stat().st_size:
        return Check(
            "local_catalog",
            "FAIL",
            "DB_WAL_UNVERIFIED",
            "Existing catalog has uncheckpointed WAL data; read-only check deferred",
            "Close catalog writers and run doctor again after a checkpoint",
        )
    try:
        uri = db_path.resolve().as_uri() + "?mode=ro&immutable=1"
        with sqlite3.connect(uri, uri=True, timeout=1) as connection:
            tables = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='prompts'"
                )
            }
        if "prompts" not in tables:
            return Check(
                "local_catalog",
                "FAIL",
                "DB_SCHEMA_MISSING",
                "Existing SQLite catalog is missing the prompts table",
                "Inspect the database schema or select the correct catalog",
            )
    except (sqlite3.Error, OSError, ValueError):
        return Check(
            "local_catalog",
            "FAIL",
            "DB_UNREADABLE",
            "Existing catalog metadata cannot be read",
            "Check the database file and run doctor again",
        )
    return Check(
        "local_catalog",
        "OK",
        "DB_METADATA_READABLE",
        "Existing SQLite catalog metadata readable (records not audited)",
    )


def _embedding_check(settings: PromptManagerSettings) -> Check:
    backend = (settings.embedding_backend or "deterministic").strip().lower()
    azure_embedding = str(settings.embedding_model or "").lower().startswith("azure/")
    missing: list[str] = []
    if backend in {"litellm", "openai"}:
        if not settings.embedding_model:
            missing.append("embedding_model")
        if not settings.litellm_api_key:
            missing.append("litellm_api_key")
        if azure_embedding and not settings.litellm_api_base:
            missing.append("litellm_api_base")
        if azure_embedding and not settings.litellm_api_version:
            missing.append("litellm_api_version")
    if missing:
        fields = ", ".join(missing)
        guidance = next(
            (
                hint
                for field in missing
                if (hint := _missing_setting_guidance(field)) is not None
            ),
            None,
        )
        return Check(
            "search_embeddings",
            "WARN",
            "EMBEDDING_NOT_CONFIGURED",
            f"Embedding probe skipped; missing required setting(s): {fields}"
            + (f". {guidance}" if guidance else ""),
            guidance or f"Configure {fields} before retrying the embedding probe",
        )
    return Check(
        "search_embeddings",
        "SKIP",
        "EMBEDDING_NOT_PROBED",
        "Embedding backend and vector index not probed",
        "Inspect the embedding backend separately before relying on semantic search",
    )


def _model_check(settings: PromptManagerSettings) -> Check:
    models = (settings.litellm_model, settings.litellm_inference_model)
    azure_model = any(str(model).lower().startswith("azure/") for model in models if model)
    missing: list[str] = []
    if not any(models):
        missing.append("litellm_model or litellm_inference_model")
    if not settings.litellm_api_key:
        missing.append("litellm_api_key")
    if azure_model and not settings.litellm_api_base:
        missing.append("litellm_api_base")
    if azure_model and not settings.litellm_api_version:
        missing.append("litellm_api_version")
    if missing:
        fields = ", ".join(missing)
        guidance = next(
            (
                hint
                for field in missing
                if (hint := _missing_setting_guidance(field)) is not None
            ),
            None,
        )
        return Check(
            "model_execution",
            "WARN",
            "LLM_NOT_CONFIGURED",
            f"Model probe skipped; missing required setting(s): {fields}"
            + (f". {guidance}." if guidance else ""),
            guidance or f"Configure {fields} before retrying the model probe",
        )
    return Check(
        "model_execution",
        "SKIP",
        "LLM_NOT_PROBED",
        "Model execution configured but not probed",
        "Run a separately approved model acceptance check if execution is needed",
    )


def _provider_failure_check(identifier: str, prefix: str, exc: Exception) -> Check:
    """Classify common provider failures without printing exception contents."""
    status_code = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if not isinstance(status_code, int):
        status_code = getattr(response, "status_code", None)
    kind = type(exc).__name__.lower()
    if status_code in {401, 403}:
        suffix, message, next_step = (
            "AUTHENTICATION_FAILED",
            "Provider rejected authentication or access for the configured model",
            "Check the API key, account permissions, and model access",
        )
    elif status_code == 404:
        suffix, message, next_step = (
            "MODEL_NOT_FOUND",
            "Provider could not find the configured model, deployment, or endpoint",
            "Check the model/deployment name and provider endpoint",
        )
    elif status_code == 429:
        suffix, message, next_step = (
            "RATE_LIMITED",
            "Provider rate-limited the diagnostic request",
            "Check provider quota and retry after the limit resets",
        )
    elif status_code in {408, 504} or "timeout" in kind:
        suffix, message, next_step = (
            "TIMEOUT",
            "Provider did not respond before the diagnostic timeout",
            "Check endpoint reachability and provider response time",
        )
    elif status_code in {502, 503} or any(token in kind for token in ("connection", "network")):
        suffix, message, next_step = (
            "PROVIDER_UNREACHABLE",
            "Could not reach the configured provider endpoint",
            "Check DNS, network access, and the configured endpoint",
        )
    elif status_code in {400, 422}:
        suffix, message, next_step = (
            "REQUEST_REJECTED",
            "Provider rejected the diagnostic request for this model configuration",
            "Check model compatibility and required provider parameters",
        )
    else:
        suffix, message, next_step = (
            "PROBE_FAILED",
            "Provider probe failed; exception details were omitted",
            "Check provider configuration and sanitized application logs",
        )
    return Check(identifier, "FAIL", f"{prefix}_{suffix}", message, next_step)


def _live_model_check(settings: PromptManagerSettings) -> Check:
    """Send one bounded synthetic completion request without persisting its response."""
    readiness = _model_check(settings)
    if readiness.code == "LLM_NOT_CONFIGURED":
        return readiness
    from core.litellm_adapter import get_completion

    model = settings.litellm_inference_model or settings.litellm_model
    request: dict[str, object] = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 8,
        "temperature": 0,
        "timeout": 15,
        "num_retries": 0,
        "api_key": settings.litellm_api_key,
    }
    if settings.litellm_api_base:
        request["api_base"] = settings.litellm_api_base
    if settings.litellm_api_version:
        request["api_version"] = settings.litellm_api_version
    try:
        completion, _ = get_completion()
        response = completion(**request)
        choices = (
            response.get("choices")
            if isinstance(response, dict)
            else getattr(response, "choices", None)
        )
        if not isinstance(choices, (list, tuple)) or not choices:
            raise ValueError("Completion response has no choices")
        first = choices[0]
        message = (
            first.get("message") if isinstance(first, dict) else getattr(first, "message", None)
        )
        content = (
            message.get("content")
            if isinstance(message, dict)
            else getattr(message, "content", None)
        )
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Completion response has no text")
    except Exception as exc:  # provider exceptions can include credentials and raw response text
        return _provider_failure_check("model_execution", "LLM", exc)
    return Check(
        "model_execution",
        "OK",
        "LLM_EXECUTION_REACHABLE",
        "Model completed a synthetic request successfully; response was discarded",
    )


def _diagnose() -> tuple[dict[str, object], list[Check]]:
    explicit, exists = _config_source()
    try:
        settings_logger = logging.getLogger("prompt_manager.settings")
        previous_level = settings_logger.level
        settings_logger.setLevel(logging.ERROR)
        try:
            settings = load_settings()
        finally:
            settings_logger.setLevel(previous_level)
    except SettingsError:
        config_check = Check(
            "config",
            "FAIL",
            "CONFIG_INVALID",
            "Effective configuration missing or invalid",
            "Check the selected configuration file and settings",
        )
        checks = [
            config_check,
            Check("local_catalog", "SKIP", "CONFIG_REQUIRED", "Catalog location unknown"),
            Check("search_embeddings", "SKIP", "CONFIG_REQUIRED", "Embedding settings unknown"),
            Check("model_execution", "SKIP", "CONFIG_REQUIRED", "Model settings unknown"),
        ]
    else:
        if not exists and not explicit:
            config_check = Check(
                "config",
                "WARN",
                "DEFAULT_CONFIG_ABSENT",
                "Using valid effective defaults without a config file",
            )
        else:
            config_check = Check("config", "OK", "CONFIG_VALID", "Effective settings valid")
        checks = [
            config_check,
            _catalog_check(settings.db_path),
            _storage_write_check("catalog_storage", settings.db_path.parent, "Catalog"),
            _storage_write_check("vector_storage", settings.chroma_path, "Vector index"),
            _embedding_check(settings),
            _model_check(settings),
        ]

    required_failed = any(
        check.status == "FAIL"
        for check in checks
        if check.id in {"config", "local_catalog", "catalog_storage", "vector_storage"}
    )
    status: Status = (
        "FAIL"
        if required_failed
        else "WARN"
        if any(check.status in {"WARN", "SKIP"} for check in checks)
        else "OK"
    )
    next_step = next(
        (check.next_step for check in checks if check.status == "FAIL" and check.next_step),
        None,
    )
    if next_step is None:
        next_step = next(
            (check.next_step for check in checks if check.status == "WARN" and check.next_step),
            None,
        )
    if next_step is None:
        next_step = "Use the local catalog; run specific checks for deeper diagnostics"
    return {
        "schema_version": 1,
        "command": "doctor",
        "ok": not required_failed,
        "status": status,
        "checks": [asdict(check) for check in checks],
        "next_step": next_step,
    }, checks


def _diagnose_catalog() -> dict[str, object]:
    """Run the existing integrity rules on a separate read-only catalog adapter."""
    from core.catalog_check import run_catalog_check
    from core.repository.read_only_catalog import CatalogReadError, read_existing_catalog

    try:
        settings_logger = logging.getLogger("prompt_manager.settings")
        previous_level = settings_logger.level
        settings_logger.setLevel(logging.ERROR)
        try:
            settings = load_settings()
        finally:
            settings_logger.setLevel(previous_level)
    except SettingsError:
        return {
            "schema_version": 1,
            "command": "doctor catalog",
            "ok": False,
            "status": "FAIL",
            "report": None,
            "code": "CONFIG_INVALID",
            "next_step": "Check the selected configuration file",
        }
    if not settings.db_path.exists():
        summary = {"prompts": 0, "chains": 0, "errors": 0, "warnings": 0}
        return {
            "schema_version": 1,
            "command": "doctor catalog",
            "ok": True,
            "status": "WARN",
            "report": {"summary": summary, "issues": []},
            "code": "DB_NOT_CREATED",
            "next_step": "Start PromptManager to create the local catalog",
        }
    try:
        prompts, chains = read_existing_catalog(settings.db_path)
        result = run_catalog_check(prompts, chains)
    except CatalogReadError:
        return {
            "schema_version": 1,
            "command": "doctor catalog",
            "ok": False,
            "status": "FAIL",
            "report": None,
            "code": "DB_UNREADABLE",
            "next_step": "Check the existing catalog and retry after closing writers",
        }
    # The legacy checker may quote names or Jinja lines in its messages. Keep
    # issue identifiers and severities, but never echo source text in doctor.
    report = {
        "summary": result.to_record()["summary"],
        "issues": [
            {
                "code": issue.code,
                "severity": issue.severity,
                "prompt_ids": issue.prompt_ids,
                "chain_id": issue.chain_id,
            }
            for issue in result.issues
        ],
    }
    return {
        "schema_version": 1,
        "command": "doctor catalog",
        "ok": result.error_count == 0,
        "status": "FAIL" if result.error_count else "WARN" if result.warning_count else "OK",
        "report": report,
        "code": "CATALOG_ISSUES" if result.error_count else "CATALOG_CHECKED",
        "next_step": "Review reported catalog issue codes"
        if result.issues
        else "Catalog records passed",
    }


def _live_embedding_check(settings: PromptManagerSettings) -> tuple[Check, int | None]:
    """Probe only the configured remote backend with one synthetic embedding request."""
    import math

    from core.embedding import LiteLLMEmbeddingFunction
    from core.litellm_adapter import get_embedding

    backend = (settings.embedding_backend or "deterministic").strip().lower()
    if backend not in {"litellm", "openai"}:
        return (
            Check(
                "search_embeddings",
                "SKIP",
                "EMBEDDING_LIVE_UNSUPPORTED",
                "Live probe supports LiteLLM only; vector index not inspected",
                "Use the offline readiness check for this backend",
            ),
            None,
        )
    if _embedding_check(settings).code == "EMBEDDING_NOT_CONFIGURED":
        return (
            Check(
                "search_embeddings",
                "WARN",
                "EMBEDDING_NOT_CONFIGURED",
                "Embedding backend configuration incomplete; no probe was run",
                "Configure embedding credentials and model before retrying",
            ),
            None,
        )
    try:
        embedding, _ = get_embedding()
        request: dict[str, object] = {
            "model": settings.embedding_model,
            "input": ["Prompt Manager diagnostics probe"],
            "api_key": settings.litellm_api_key,
            "timeout": 15,
            "num_retries": 0,
        }
        if settings.litellm_api_base:
            request["api_base"] = settings.litellm_api_base
        if settings.litellm_api_version:
            request["api_version"] = settings.litellm_api_version
        response = embedding(**request)
        payload = LiteLLMEmbeddingFunction._extract_payload(response)  # pyright: ignore[reportPrivateUsage]
        data = LiteLLMEmbeddingFunction._extract_data_array(payload)  # pyright: ignore[reportPrivateUsage]
        if len(data) != 1:
            raise ValueError("Unexpected embedding count")
        vector = LiteLLMEmbeddingFunction._extract_embedding_vector(data[0], 0)  # pyright: ignore[reportPrivateUsage]
        if not vector or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in vector
        ):
            raise ValueError("Invalid embedding vector")
    except Exception as exc:  # provider exceptions can include credentials and raw response text
        return _provider_failure_check("search_embeddings", "EMBEDDING", exc), None
    return (
        Check(
            "search_embeddings",
            "OK",
            "EMBEDDING_BACKEND_REACHABLE",
            "Embedding backend returned a usable vector; vector index not inspected",
        ),
        len(vector),
    )


def _diagnose_focused(command: str, *, details: bool, live: bool = False) -> dict[str, object]:
    """Diagnose one selected capability; live checks use synthetic provider requests."""
    explicit, exists = _config_source()
    settings_logger = logging.getLogger("prompt_manager.settings")
    previous_level = settings_logger.level
    settings_logger.setLevel(logging.ERROR)
    try:
        settings = load_settings()
    except SettingsError:
        settings = None
    finally:
        settings_logger.setLevel(previous_level)
    if settings is None:
        config = Check(
            "config",
            "FAIL",
            "CONFIG_INVALID",
            "Effective configuration missing or invalid",
            "Check the selected configuration file and settings",
        )
    elif not explicit and not exists:
        config = Check(
            "config",
            "WARN",
            "DEFAULT_CONFIG_ABSENT",
            "Using valid effective defaults without a config file",
        )
    else:
        config = Check("config", "OK", "CONFIG_VALID", "Effective settings valid")
    live_check, dimension = (
        _live_embedding_check(settings)
        if live and command == "embeddings" and settings is not None
        else (None, None)
    )
    model_check = (
        _live_model_check(settings)
        if live and command == "model" and settings is not None
        else _model_check(settings)
        if command == "model" and settings is not None
        else None
    )
    vector_report = _diagnose_index() if command == "embeddings" else None
    vector_check: Check | None = None
    if vector_report is not None:
        index_status = vector_report.get("status", "FAIL")
        if index_status not in {"OK", "WARN", "FAIL", "SKIP"}:
            index_status = "FAIL"
        index_code = str(vector_report.get("code", "INDEX_CHECK_FAILED"))
        vector_check = Check(
            "vector_index",
            cast("Status", index_status),
            index_code,
            (
                "Vector-index metadata is inconsistent with the catalog"
                if index_code == "INDEX_METADATA_MISMATCH"
                else "Vector-index metadata status checked; HNSW vectors and search quality remain unverified"
            ),
            str(vector_report.get("next_step") or "Review vector-index metadata status"),
        )
    checks = [config]
    if vector_check is not None:
        checks.append(vector_check)
    if command == "embeddings":
        selected = live_check or (
            _embedding_check(settings)
            if settings is not None
            else Check(
                "search_embeddings", "SKIP", "CONFIG_REQUIRED", "Embedding settings unknown"
            )
        )
        checks.append(selected)
    elif command == "model":
        selected = model_check or Check(
            "model_execution", "SKIP", "CONFIG_REQUIRED", "Model settings unknown"
        )
        checks.append(selected)
    else:
        selected = config
    required_failed = any(check.status == "FAIL" for check in checks)
    status: Status = (
        "FAIL"
        if required_failed
        else "WARN"
        if any(check.status in {"WARN", "SKIP"} for check in checks)
        else "OK"
    )
    report: dict[str, object] = {
        "schema_version": 1,
        "command": f"doctor {command}",
        "ok": not required_failed,
        "status": status,
        "checks": [asdict(check) for check in checks],
        "next_step": next(
            (check.next_step for check in checks if check.status == "FAIL" and check.next_step),
            None,
        )
        or next(
            (check.next_step for check in checks if check.status == "WARN" and check.next_step),
            None,
        )
        or selected.next_step,
    }
    if command in {"embeddings", "model"}:
        fields = (
            ("embedding_model", "litellm_api_key", "litellm_api_base", "litellm_api_version")
            if command == "embeddings"
            else (
                "litellm_model",
                "litellm_inference_model",
                "litellm_api_key",
                "litellm_api_base",
                "litellm_api_version",
            )
        )
        report["environment_variable_presence"] = {
            field: _environment_presence(_ENVIRONMENT_VARIABLES[field]) for field in fields
        }
    if command == "config" and details and settings is not None:
        # Only allowlisted constant labels and booleans: config paths, DSNs,
        # model names, sources and free-form validator text can carry secrets.
        report["details"] = {
            "source": "explicit" if explicit else "default",
            "config_file_present": exists,
            "credential_present": bool(settings.litellm_api_key),
            "model_configured": bool(settings.litellm_model),
            "inference_model_configured": bool(settings.litellm_inference_model),
            "embedding_model_configured": bool(settings.embedding_model),
            "api_base_configured": bool(settings.litellm_api_base),
            "api_version_configured": bool(settings.litellm_api_version),
            "database_path_configured": bool(settings.db_path),
            "vector_path_configured": bool(settings.chroma_path),
            "environment_variable_presence": {
                field: _environment_presence(names)
                for field, names in _ENVIRONMENT_VARIABLES.items()
            },
        }
    if command == "embeddings" and live:
        report["probe"] = {
            "performed": dimension is not None or selected.code == "EMBEDDING_PROBE_FAILED",
            "backend_dimension": dimension,
            "vector_index": vector_report.get("code") if vector_report else "not_inspected",
        }
    if command == "model" and live:
        report["probe"] = {
            "performed": selected.code in {"LLM_EXECUTION_REACHABLE", "LLM_PROBE_FAILED"},
            "response_content_disclosed": False,
        }
    return report


def _diagnose_index() -> dict[str, object]:
    """Compare exact stored prompt IDs with Chroma metadata IDs, never HNSW."""
    from core.repository.read_only_catalog import CatalogReadError, read_existing_catalog
    from core.repository.read_only_index import IndexReadError, read_index_metadata_ids

    settings_logger = logging.getLogger("prompt_manager.settings")
    previous_level = settings_logger.level
    settings_logger.setLevel(logging.ERROR)
    try:
        settings = load_settings()
    except SettingsError:
        settings = None
    finally:
        settings_logger.setLevel(previous_level)

    result: dict[str, object] = {
        "schema_version": 1,
        "command": "doctor index",
        "ok": False,
        "status": "FAIL",
        "code": "CONFIG_INVALID",
        "report": None,
        "next_step": "Check the selected configuration file and settings",
    }
    if settings is None:
        return result
    if not settings.db_path.exists():
        result.update(
            ok=True,
            status="WARN",
            code="DB_NOT_CREATED",
            next_step="Start PromptManager to create the local catalog",
        )
        return result
    try:
        prompts, _ = read_existing_catalog(settings.db_path)
    except CatalogReadError:
        result.update(code="DB_UNREADABLE", next_step="Check the existing catalog")
        return result
    if not settings.chroma_path.exists():
        result.update(
            ok=True,
            status="WARN",
            code="INDEX_NOT_CREATED",
            next_step="Index metadata not available; no consistency claim",
        )
        return result
    try:
        index_ids = read_index_metadata_ids(settings.chroma_path)
    except IndexReadError:
        result.update(
            code="INDEX_UNREADABLE",
            next_step="Check existing index metadata without starting a writer",
        )
        return result
    expected_ids = {str(prompt.id) for prompt in prompts if prompt.ext4}
    missing = expected_ids - index_ids
    extra = index_ids - expected_ids
    result["report"] = {
        "catalog_embedded": len(expected_ids),
        "index_metadata": len(index_ids),
        "matching_ids": len(expected_ids & index_ids),
        "missing_index_ids": len(missing),
        "extra_index_ids": len(extra),
        "vector_index": "not_verified",
        "observation": "best_effort_no_shared_snapshot",
    }
    if missing or extra:
        result.update(
            code="INDEX_METADATA_MISMATCH",
            next_step="Close catalog/index writers and repeat before considering explicit repair",
        )
    else:
        result.update(
            ok=True,
            status="WARN",
            code="INDEX_METADATA_MATCH",
            next_step="Best-effort metadata match; vector index and search remain unverified",
        )
    return result


def _diagnose_analytics(export_csv: Path | None, *, live: bool = False) -> dict[str, object]:
    """Summarize stored counts; only an explicit live request probes the backend."""
    from core.repository.read_only_analytics import read_execution_counts
    from core.repository.read_only_catalog import CatalogReadError

    settings_logger = logging.getLogger("prompt_manager.settings")
    previous_level = settings_logger.level
    settings_logger.setLevel(logging.ERROR)
    try:
        settings = load_settings()
    except SettingsError:
        settings = None
    finally:
        settings_logger.setLevel(previous_level)
    code, status, summary = "ANALYTICS_REPORTED", "OK", None
    if settings is None:
        code, status = "CONFIG_INVALID", "FAIL"
    elif not settings.db_path.exists():
        code, status = "DB_NOT_CREATED", "WARN"
        summary = {"total_runs": 0, "success_runs": 0}
    else:
        try:
            summary = read_execution_counts(settings.db_path)
        except CatalogReadError:
            code, status = "DB_UNREADABLE", "FAIL"

    report: dict[str, object] = {
        "schema_version": 1,
        "command": "doctor analytics",
        "kind": "report_not_health",
        "ok": status != "FAIL",
        "status": status,
        "code": code,
        "report": summary,
        "exported": False,
        "next_step": "Review stored execution counts"
        if summary is not None
        else "Check local catalog",
    }
    if export_csv is not None and summary is not None:
        try:
            with export_csv.open("x", newline="", encoding="utf-8") as destination:
                writer = csv.DictWriter(destination, fieldnames=("total_runs", "success_runs"))
                writer.writeheader()
                writer.writerow(
                    {"total_runs": summary["total_runs"], "success_runs": summary["success_runs"]}
                )
        except FileExistsError:
            report.update(
                ok=False, status="FAIL", code="EXPORT_EXISTS", next_step="Choose a new CSV path"
            )
        except OSError:
            report.update(
                ok=False, status="FAIL", code="EXPORT_FAILED", next_step="Check CSV destination"
            )
        else:
            report["exported"] = True
    if live and report["ok"] and code == "ANALYTICS_REPORTED":
        assert settings is not None
        check, dimension = _live_embedding_check(settings)
        report["probe"] = {
            "performed": dimension is not None or check.code == "EMBEDDING_PROBE_FAILED",
            "backend_dimension": dimension,
            "vector_index": "not_inspected",
            "code": check.code,
            "status": check.status,
        }
        if check.status == "FAIL":
            report.update(ok=False, status="FAIL", code=check.code, next_step=check.next_step)
        elif check.status in {"WARN", "SKIP"}:
            report.update(status="WARN", code=check.code, next_step=check.next_step)
    return report


def _asset_report(
    command: str,
    code: str,
    *,
    summary: dict[str, object] | None = None,
    issues: list[dict[str, str]] | None = None,
    prompt_id: str | None = None,
    ok: bool = True,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "command": command,
        "ok": ok,
        "status": "OK" if ok and not issues else "WARN" if ok else "FAIL",
        "code": code,
        "report": None
        if summary is None
        else {"prompt_id": prompt_id, "summary": summary, "issues": issues or []},
        "next_step": (
            "Review finding codes"
            if issues
            else "Check input and retry"
            if not ok
            else "No action needed"
        ),
    }


def _diagnose_prompt(reference: str, action: str, suite: Path | None) -> dict[str, object]:
    """Run only deterministic prompt checks on a read-only catalog snapshot."""
    from core.prompt_linting import lint_prompt
    from core.prompt_testing import parse_prompt_test_suite, run_prompt_test_suite
    from core.prompt_validation import validate_prompt
    from core.repository.read_only_catalog import CatalogReadError, read_existing_catalog

    command = f"doctor prompt {action}"
    settings_logger = logging.getLogger("prompt_manager.settings")
    previous_level = settings_logger.level
    settings_logger.setLevel(logging.ERROR)
    try:
        settings = load_settings()
    except SettingsError:
        return _asset_report(command, "CONFIG_INVALID", ok=False)
    finally:
        settings_logger.setLevel(previous_level)
    try:
        prompts, _ = read_existing_catalog(settings.db_path)
    except CatalogReadError:
        return _asset_report(command, "DB_UNREADABLE", ok=False)
    try:
        prompt_id = uuid.UUID(reference)
    except (ValueError, TypeError):
        prompt_id = None
    if prompt_id is not None:
        matches = [prompt for prompt in prompts if prompt.id == prompt_id]
        if not matches:
            matches = [prompt for prompt in prompts if prompt.name == reference]
    else:
        matches = [prompt for prompt in prompts if prompt.name == reference]
    if not matches:
        return _asset_report(command, "PROMPT_NOT_FOUND", ok=False)
    if len(matches) != 1:
        return _asset_report(command, "PROMPT_AMBIGUOUS", ok=False)
    prompt = matches[0]
    if action == "validate":
        validation = validate_prompt(prompt, (item.id for item in prompts))
        issues = [{"code": issue.code, "severity": issue.severity} for issue in validation.issues]
        return _asset_report(
            command,
            "PROMPT_VALIDATED",
            summary={"errors": validation.error_count, "warnings": validation.warning_count},
            issues=issues,
            prompt_id=str(prompt.id),
            ok=validation.valid,
        )
    if action == "lint":
        lint = lint_prompt(prompt)
        issues = [{"code": issue.code, "severity": issue.severity} for issue in lint.issues]
        return _asset_report(
            command,
            "PROMPT_LINTED",
            summary={"warnings": lint.warning_count},
            issues=issues,
            prompt_id=str(prompt.id),
        )
    if action == "test" and suite is not None:
        try:
            with suite.open("r", encoding="utf-8") as source:
                source_text = source.read(65537)
            if len(source_text) > 65536:
                return _asset_report(command, "SUITE_INVALID", ok=False)
            raw = json.loads(source_text)
            cases = parse_prompt_test_suite(raw)
            if len(cases) > 64 or any(len(case.expected) > 16384 for case in cases):
                return _asset_report(command, "SUITE_INVALID", ok=False)
        except (OSError, ValueError, UnicodeError):
            return _asset_report(command, "SUITE_INVALID", ok=False)
        from core.templating import DoctorFixtureRenderer

        tested = run_prompt_test_suite(
            prompt, cases, suite_path="(local)", renderer=DoctorFixtureRenderer()
        )
        issues = [
            {"code": "TEST_FAILED", "severity": "error"}
            for case in tested.cases
            if case.status == "failed"
        ]
        return _asset_report(
            command,
            "PROMPT_TESTED",
            summary={
                "total": tested.case_count,
                "passed": tested.passed_count,
                "failed": tested.failed_count,
            },
            issues=issues,
            prompt_id=str(prompt.id),
            ok=tested.ok,
        )
    return _asset_report(command, "INVALID_ACTION", ok=False)


def _diagnose_chain(path: Path) -> dict[str, object]:
    """Validate a chain definition using the production pure model parser."""
    from models.prompt_chain_model import chain_from_payload

    command = "doctor chain validate"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Not a mapping")
        payload = cast("dict[str, object]", raw)
        chain = chain_from_payload(payload)
        if not chain.steps:
            raise ValueError("No steps")
    except (OSError, UnicodeError, ValueError, TypeError, KeyError):
        return _asset_report(command, "CHAIN_INVALID", ok=False)
    return _asset_report(command, "CHAIN_VALID", summary={"step_count": len(chain.steps)})


_CATALOG_ISSUE_LABELS = {
    "CAT001": "Duplicate exact prompt name",
    "CAT002": "Duplicate normalized prompt body",
    "CAT003": "Invalid template syntax",
    "CAT004": "Invalid related prompt reference",
    "CAT005": "Missing stored embedding vector",
    "CAT006": "Chain references missing prompt steps",
}


def _print_catalog_text_report(report: dict[str, object]) -> None:
    """Show sanitized catalog counts and findings without embedding raw JSON."""
    summary = cast("dict[str, int]", report["summary"])
    counts = (
        ("prompts", "prompt"),
        ("chains", "chain"),
        ("errors", "error"),
        ("warnings", "warning"),
    )
    print(
        "Catalog: "
        + ", ".join(
            f"{summary[key]} {label}{'' if summary[key] == 1 else 's'}" for key, label in counts
        )
    )
    issues = cast("list[dict[str, object]]", report["issues"])
    if not issues:
        return
    print("Issues:")
    for issue in issues:
        code = str(issue["code"])
        label = _CATALOG_ISSUE_LABELS.get(code, "Catalog finding")
        line = f"  - {str(issue['severity']).upper()} {code}: {label}"
        chain_id = issue["chain_id"]
        if chain_id is not None:
            line += f"; chain ID: {chain_id}"
        prompt_ids = cast("list[str] | tuple[str, ...]", issue["prompt_ids"])
        if prompt_ids:
            shown = prompt_ids[:10]
            line += f"; prompt IDs: {', '.join(shown)}"
            if len(prompt_ids) > len(shown):
                line += f" (+{len(prompt_ids) - len(shown)} more; use --json for all IDs)"
        print(line)


def run_doctor(
    *,
    json_output: bool = False,
    command: str | None = None,
    details: bool = False,
    live: bool = False,
    export_csv: Path | None = None,
    action: str | None = None,
    reference: str | None = None,
    suite: Path | None = None,
    path: Path | None = None,
) -> int:
    """Emit a sanitized report, using only temporary write probes for storage paths."""
    try:
        if command == "index":
            index_report = _diagnose_index()
            if json_output:
                print(json.dumps(index_report, ensure_ascii=False))
            else:
                print(f"Doctor index metadata: {index_report['status']} ({index_report['code']})")
                if index_report["report"] is not None:
                    print(json.dumps(index_report["report"], ensure_ascii=False))
                print(f"Next: {index_report['next_step']}")
            return 0 if index_report["ok"] else 1
        if command == "catalog":
            catalog_report = _diagnose_catalog()
            if json_output:
                print(json.dumps(catalog_report, ensure_ascii=False))
            else:
                print(f"Doctor catalog: {catalog_report['status']} ({catalog_report['code']})")
                if catalog_report["report"] is not None:
                    _print_catalog_text_report(cast("dict[str, object]", catalog_report["report"]))
                print(f"Next: {catalog_report['next_step']}")
            return 0 if catalog_report["ok"] else 1
        if command == "analytics":
            analytics_report = _diagnose_analytics(export_csv, live=live)
            if json_output:
                print(json.dumps(analytics_report, ensure_ascii=False))
            else:
                print(f"Doctor analytics (report, not health): {analytics_report['status']}")
                if analytics_report["report"] is not None:
                    print(json.dumps(analytics_report["report"], ensure_ascii=False))
                if "probe" in analytics_report:
                    probe = analytics_report["probe"]
                    assert isinstance(probe, dict)
                    print(f"Embedding probe: {probe['status']} ({probe['code']})")
                print(f"Next: {analytics_report['next_step']}")
            return 0 if analytics_report["ok"] else 1
        if command in {"prompt", "chain"}:
            asset = (
                _diagnose_prompt(reference or "", action or "", suite)
                if command == "prompt"
                else _diagnose_chain(path or Path(""))
            )
            if json_output:
                print(json.dumps(asset, ensure_ascii=False))
            else:
                print(f"{asset['command']}: {asset['status']} ({asset['code']})")
                if asset["report"] is not None:
                    print(json.dumps(asset["report"], ensure_ascii=False))
                print(f"Next: {asset['next_step']}")
            return 0 if asset["ok"] else 1
        if command in {"config", "embeddings", "model"}:
            focused = _diagnose_focused(command, details=details, live=live)
            if json_output:
                print(json.dumps(focused, ensure_ascii=False))
            else:
                print(f"Doctor {command}: {focused['status']}")
                raw_checks = focused["checks"]
                if isinstance(raw_checks, list):
                    for item in cast("list[object]", raw_checks):
                        if isinstance(item, dict):
                            print(f"{item['status']} {item['id']}: {item['message']}")
                if "details" in focused:
                    print(json.dumps(focused["details"], ensure_ascii=False))
                print(f"Next: {focused['next_step'] or 'No action needed'}")
            return 0 if focused["ok"] else 1
        report, checks = _diagnose()
    except Exception:  # unexpected failures must not expose sensitive exception text
        import sys

        if json_output:
            print(
                json.dumps(
                    {"code": "DOCTOR_INSPECTION_ERROR", "message": "Inspection could not finish"}
                ),
                file=sys.stderr,
            )
        else:
            print("Doctor: inspection could not finish", file=sys.stderr)
        return 3
    if json_output:
        print(json.dumps(report, ensure_ascii=False))
    else:
        catalog = next(check for check in checks if check.id == "local_catalog")
        model = next(check for check in checks if check.id == "model_execution")
        print(f"Doctor: Local catalog {catalog.status}; Model execution {model.status}")
        for check in checks:
            print(f"{check.status:4} {check.id} — {check.message}")
        print(f"Next: {report['next_step']}")
        print("Details: prompt-manager doctor --help")
    return 0 if report["ok"] else 1
