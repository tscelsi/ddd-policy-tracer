"""Public package exports for document acquisition workflows.

Exports resolve lazily so that importing a lightweight submodule, such as the
Hansard SQLite repositories the completion API reads, does not pull in the
acquisition CLI and its scraping and PDF dependencies.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .cli import run_cli
    from .domain import SourceDocument
    from .service_layer import (
        AcquisitionReport,
        get_source_document_versions,
        ingest_source_documents,
    )

_EXPORTS = {
    "AcquisitionReport": ".service_layer",
    "SourceDocument": ".domain",
    "get_source_document_versions": ".service_layer",
    "ingest_source_documents": ".service_layer",
    "run_cli": ".cli",
}

__all__ = [
    "AcquisitionReport",
    "SourceDocument",
    "get_source_document_versions",
    "ingest_source_documents",
    "run_cli",
]


def __getattr__(name: str) -> Any:  # noqa: ANN401
    """Import a public export from its submodule on first access."""
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module_name, __name__), name)
