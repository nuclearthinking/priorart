"""Core layer: stable errors, the search request vocabulary, explicit/default
workspace resolution, response envelopes, service config and the indexing
job vocabulary.

Modules outside this package import only the names re-exported here.
"""

from __future__ import annotations

from .app import APP_VERSION, code_identity, source_tree_digest
from .config import Config
from .contracts import Envelope
from .errors import (
    AMBIGUOUS_WORKSPACE,
    DAEMON_MISMATCH,
    DAEMON_PROFILE_MISMATCH,
    DAEMON_STOP_FAILED,
    HANDLE_CLOSED,
    INDEX_NOT_READY,
    INDEX_PROFILE_MISMATCH,
    INVALID_ARGUMENT,
    JOB_NOT_FOUND,
    JOB_REPOSITORY_MISMATCH,
    REPOSITORY_NOT_FOUND,
    REPOSITORY_NOT_SELECTED,
    WORKSPACE_SCOPE_MISMATCH,
    PriorartError,
)
from .git import git_ls_files, git_output, is_worktree_root
from .jobs import (
    ACTIVE_STATES,
    FAILURE_JOB_INTERRUPTED,
    FAILURE_REFRESH_FAILED,
    FAILURE_WRITER_BUSY,
    FINAL_STATES,
    JOB_CANCELLED,
    JOB_COMPLETED,
    JOB_DEGRADED,
    JOB_FAILED,
    JOB_INTERRUPTED,
    JOB_QUEUED,
    JOB_RUNNING,
    MODE_INCREMENTAL,
    MODE_REBUILD,
    Job,
    mode_covers,
    new_job_id,
)
from .resolver import ResolvedRepo, canonical_root, resolve_repo
from .search import (
    SEARCH_INTENTS,
    SEARCH_LANGS,
    SEARCH_MODES,
    SearchIntent,
    SearchMode,
    validate_map_request,
    validate_search_request,
)
from .text import bounded_body

__all__ = [
    "ACTIVE_STATES",
    "AMBIGUOUS_WORKSPACE",
    "APP_VERSION",
    "DAEMON_MISMATCH",
    "DAEMON_PROFILE_MISMATCH",
    "DAEMON_STOP_FAILED",
    "FAILURE_JOB_INTERRUPTED",
    "FAILURE_REFRESH_FAILED",
    "FAILURE_WRITER_BUSY",
    "FINAL_STATES",
    "HANDLE_CLOSED",
    "INDEX_NOT_READY",
    "INDEX_PROFILE_MISMATCH",
    "INVALID_ARGUMENT",
    "JOB_CANCELLED",
    "JOB_COMPLETED",
    "JOB_DEGRADED",
    "JOB_FAILED",
    "JOB_INTERRUPTED",
    "JOB_NOT_FOUND",
    "JOB_QUEUED",
    "JOB_REPOSITORY_MISMATCH",
    "JOB_RUNNING",
    "MODE_INCREMENTAL",
    "MODE_REBUILD",
    "REPOSITORY_NOT_FOUND",
    "REPOSITORY_NOT_SELECTED",
    "SEARCH_INTENTS",
    "SEARCH_LANGS",
    "SEARCH_MODES",
    "WORKSPACE_SCOPE_MISMATCH",
    "Config",
    "Envelope",
    "Job",
    "PriorartError",
    "ResolvedRepo",
    "SearchIntent",
    "SearchMode",
    "bounded_body",
    "canonical_root",
    "code_identity",
    "git_ls_files",
    "git_output",
    "is_worktree_root",
    "mode_covers",
    "new_job_id",
    "resolve_repo",
    "source_tree_digest",
    "validate_map_request",
    "validate_search_request",
]
