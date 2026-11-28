"""Repository runtime registry.

A handle exists per canonical worktree root and index profile; the registry
lock protects only lookup/creation and never spans git, SQL, parsing or
inference. Model clients are shared across handles (one service profile),
and every reader call opens its own connection — there is no shared
mutable connection whose transaction one call could roll back for another.
Search arguments are validated once here through the core vocabulary, so
the embedded and daemon paths return the same structured errors.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path

from .core import (
    HANDLE_CLOSED,
    INDEX_NOT_READY,
    JOB_NOT_FOUND,
    JOB_REPOSITORY_MISMATCH,
    Config,
    Job,
    PriorartError,
    is_worktree_root,
    resolve_repo,
    validate_map_request,
    validate_search_request,
)
from .indexing import JobManager, journal_job
from .models import EmbedCache, ModelClients, embedding_space_id
from .retrieval import (
    IndexSummary,
    map_symbols_rows,
    published_epoch,
    published_file_state,
    published_summary,
    search,
    status_summary,
    status_text,
)
from .storage import (
    StoreProfile,
    embed_cache_path,
    ensure_worktree_dir,
    initialize_writer,
    known_roots,
    open_reader,
    profile_id,
    prune_dead_worktrees,
    store_path,
    worktree_dir,
)

# how often the daemon deletes the stores of worktrees that are gone
GC_INTERVAL_SECONDS = 3600.0


class RepoHandle:
    """One repository: its store, its jobs, its model collaborators."""

    def __init__(
        self,
        root: Path,
        config: Config,
        models: ModelClients,
        embed_cache: EmbedCache | None = None,
    ) -> None:
        self.root = Path(root)
        self.config = config
        self.models = models
        self.embed_cache = embed_cache
        self.embed_space_id = (
            embedding_space_id(config) if embed_cache is not None and models.dense_enabled else ""
        )
        self.profile = StoreProfile(
            embed_dim=config.embed_dim,
            embed_model=config.embed_model,
            embed_input_format=config.embed_input_format,
        )
        self.worktree_directory = worktree_dir(config.index_dir, self.root)
        self.store = store_path(
            self.worktree_directory,
            profile_id(config.embed_model, config.embed_dim, config.embed_input_format),
        )
        self._jobs: JobManager | None = None
        self._init_mutex = threading.Lock()
        self._watcher_stop = None
        self._closed = False
        self._wake = threading.Event()
        self.last_used = time.monotonic()
        self._last_wake = 0.0
        # set by the registry: starts (or joins) the initial refresh when a
        # search finds no published index
        self.bootstrap: Callable[[], tuple[Job, str]] | None = None

    def touch(self) -> None:
        """Record a request and wake the watcher out of its idle backoff.

        At most one wake per watch interval: a burst of searches must not
        turn into one watcher tick per search.
        """
        now = time.monotonic()
        self.last_used = now
        if now - self._last_wake >= self.config.watch_interval:
            self._last_wake = now
            self._wake.set()

    def busy(self) -> bool:
        """True while an indexing job of this workspace is queued or running."""
        jobs = self._jobs
        return jobs is not None and jobs.active()

    def enable_auto_refresh(self, submit) -> None:
        """Start the background watcher if auto-freshness is configured."""
        with self._init_mutex:
            if self._watcher_stop is not None or self.config.watch_interval <= 0:
                return
            from .indexing.watcher import start_watcher

            self._watcher_stop = start_watcher(
                self.root,
                str(self.root),
                self._published_file_state,
                submit,
                interval=self.config.watch_interval,
                debounce=self.config.watch_debounce,
                content_interval=self.config.watch_content_interval,
                idle_interval=self.config.watch_idle_interval,
                wake=self._wake,
            )

    def _published_file_state(self) -> dict[str, tuple[int, int, str]] | None:
        """File state of the last publication, or ``None`` when absent."""
        reader = open_reader(self.store, self.profile)
        if reader is None:
            return None
        try:
            if not published_epoch(reader, str(self.root)):
                return None
            return published_file_state(reader, str(self.root))
        finally:
            reader.close()

    # -- readers -----------------------------------------------------------

    def reader(self):
        """Open the published store for one call, or ``None`` when absent."""
        return open_reader(self.store, self.profile)

    def search(  # noqa: PLR0913 - explicit search contract arguments
        self,
        query: str,
        k: int = 10,
        mode: str = "balanced",
        intent: str = "implementation",
        *,
        path_glob: str | None = None,
        lang: str | None = None,
    ):
        # one structured guard shared by the embedded and daemon paths
        validate_search_request(k, mode, intent, lang=lang)
        reader = self.reader()
        if reader is None or not published_epoch(reader, str(self.root)):
            if reader is not None:
                reader.close()
            raise self._not_ready()
        fast = mode == "fast"
        deep = mode == "deep"
        # balanced keeps generative expansion off by default: one raw query
        # embedding plus cheap lexical variants; deep enables the bounded
        # generative expansion and embeds all variants
        try:
            report = search(
                reader,
                str(self.root),
                query,
                k=k,
                expand_fn=self.models.expand if deep else None,
                embed_fn=None if fast else self.models.embed,
                rerank_fn=None if fast else self.models.rerank,
                pool_expansion=self.config.pool_expansion,
                candidate_limit=self.config.candidate_limit,
                query_cache=self.embed_cache,
                query_space_id=self.embed_space_id,
                intent=intent,
                exact_dispatch=not deep,
                deadline_seconds=self.config.search_deadline_seconds,
                # fast mode skips models on purpose: no dense channel is
                # expected, so its absence is neither a warning nor degraded
                dense_expected=not fast,
                path_glob=path_glob,
                lang=lang,
            )
        finally:
            reader.close()
        self._trigger_stale_refresh(report)
        return report

    def _trigger_stale_refresh(self, report) -> None:
        """Stale-while-revalidate: start a background refresh when HEAD moved."""
        if (
            self.bootstrap is None
            or self.config.watch_interval <= 0
            or not report.head
            or not report.current_head
            or report.head == report.current_head
        ):
            return
        try:
            job, submission = self.bootstrap()
        except (PriorartError, RuntimeError):
            return
        report.warnings.append(
            f"index head {report.head[:8]} lags HEAD {report.current_head[:8]}; "
            f"background refresh job {job.job_id} ({submission})"
        )

    def _not_ready(self) -> PriorartError:
        """INDEX_NOT_READY carrying the initial refresh it already started.

        A new worktree is the normal case for agents: the first search
        starts indexing itself, so the agent only polls the returned job.
        """
        job_id = None
        if self.bootstrap is not None:
            try:
                job_id = self.bootstrap()[0].job_id
            except PriorartError:
                job_id = None
        if job_id is None:
            return PriorartError(
                INDEX_NOT_READY,
                f"the index of {self.root} is not built yet; run refresh_index first",
                repo=str(self.root),
            )
        return PriorartError(
            INDEX_NOT_READY,
            f"the index of {self.root} is not built yet; job {job_id} is building it, "
            "poll get_index_job until lexical_ready, then retry",
            repo=str(self.root),
            job_id=job_id,
            next_action=(
                "Poll get_index_job with this repo and job_id until lexical_ready is true, "
                "then retry this call."
            ),
        )

    def status(self) -> IndexSummary:
        reader = self.reader()
        if reader is None:
            return IndexSummary(repo=str(self.root), state="absent")
        try:
            return status_summary(reader, str(self.root), dense=self.models.dense_enabled)
        finally:
            reader.close()

    def status_text(self) -> str:
        reader = self.reader()
        if reader is None:
            return f"repo: {self.root}\nstate: absent\nrun refresh_index to build it"
        try:
            return status_text(reader, str(self.root), dense=self.models.dense_enabled)
        finally:
            reader.close()

    def map_symbols(self, path_glob: str, limit: int = 100, offset: int = 0):
        validate_map_request(limit)
        reader = self.reader()
        if reader is None:
            raise self._not_ready()
        try:
            return map_symbols_rows(reader, str(self.root), path_glob, limit, offset)
        finally:
            reader.close()

    def index_metadata(self) -> dict:
        """Light published-state block for response envelopes."""
        reader = self.reader()
        if reader is None:
            return IndexSummary(repo=str(self.root), state="absent").payload()
        try:
            return published_summary(
                reader, str(self.root), dense=self.models.dense_enabled
            ).payload()
        finally:
            reader.close()

    # -- writer and jobs ---------------------------------------------------

    def refresh(
        self,
        *,
        rebuild: bool = False,
        paths: list[str] | None = None,
        include_submission: bool = False,
    ) -> Job | tuple[Job, str]:
        """Submit an indexing job; returns immediately with the job."""
        with self._init_mutex:
            if self._closed:
                raise PriorartError(
                    HANDLE_CLOSED, f"this priorart handle for {self.root} is closed"
                )
            if self._jobs is None:
                ensure_worktree_dir(self.config.index_dir, self.root)
                writer = initialize_writer(self.store, self.profile)
                try:
                    journal = initialize_writer(self.store, self.profile)
                except BaseException:
                    writer.close()
                    raise
                self._jobs = JobManager(
                    self.root,
                    journal_conn=journal,
                    writer_conn=writer,
                    embed_fn=self.models.embed,
                    lock_path=self.worktree_directory / "writer.lock",
                    embed_cache=self.embed_cache,
                    embed_space_id=self.embed_space_id,
                )
        return self._jobs.submit(
            rebuild=rebuild, paths=paths, include_submission=include_submission
        )

    def _journal_job(self, job_id: str) -> Job | None:
        """Job row from the on-disk journal (for restarted services)."""
        reader = self.reader()
        if reader is None:
            return None
        try:
            return journal_job(reader, job_id)
        finally:
            reader.close()

    def job(self, job_id: str) -> Job | None:
        manager = self._jobs
        return manager.get(job_id) if manager is not None else None

    def cancel_job(self, job_id: str) -> Job | None:
        manager = self._jobs
        return manager.cancel(job_id) if manager is not None else None

    def close(self) -> None:
        # snapshot under the mutex, act outside it: holding _init_mutex
        # across the 30s watcher join would deadlock a tick that is itself
        # blocked on the mutex inside refresh(), and the join would always
        # time out
        with self._init_mutex:
            stop, jobs = self._watcher_stop, self._jobs
            self._watcher_stop, self._jobs = None, None
            self._closed = True
        # the watcher must stop first: a late tick submitting into an
        # already-shut-down manager would strand the job at "queued"
        if stop is not None:
            stop()
        if jobs is not None:
            jobs.shutdown()


class RuntimeRegistry:
    """Resolves repositories to handles; never guesses the workspace."""

    def __init__(
        self,
        config: Config | None = None,
        *,
        default_repos: Iterable[Path] = (),
    ) -> None:
        self.config = config or Config()
        self.models = ModelClients(self.config)
        self._defaults = [Path(repo) for repo in default_repos]
        self._handles: dict[Path, RepoHandle] = {}
        self._cache: EmbedCache | None = None
        self._job_owners: dict[str, RepoHandle] = {}
        self._mutex = threading.Lock()
        self._next_gc = 0.0

    def resolve(self, repo: Path | str | None = None) -> RepoHandle:
        """Select exactly one repository for this call and return its handle."""
        if repo is not None:
            candidate = Path(repo)
            if candidate.is_absolute() and candidate.exists():
                with self._mutex:
                    cached = self._handles.get(candidate.resolve())
                    if cached is not None:
                        # touched under the lock: a sweep never closes a
                        # handle a caller has just been given
                        cached.touch()
                if cached is not None:
                    return cached
        resolved = resolve_repo(
            explicit=Path(repo) if repo is not None else None,
            defaults=self._defaults,
        )
        return self._handle(resolved.root)

    def _handle(self, root: Path) -> RepoHandle:
        with self._mutex:
            handle = self._handles.get(root)
            if handle is None:
                handle = RepoHandle(root, self.config, self.models, self._embed_cache())
                handle.enable_auto_refresh(
                    lambda paths, handle=handle: self.submit_refresh(handle, paths=paths)
                )
                handle.bootstrap = lambda handle=handle: self.submit_refresh(
                    handle, include_submission=True
                )
                self._handles[root] = handle
            handle.touch()
            return handle

    def _embed_cache(self) -> EmbedCache | None:
        """One shared cache file per service; opened lazily on first use."""
        if not self.models.dense_enabled:
            return None
        if self._cache is None:
            self._cache = EmbedCache(embed_cache_path(self.config.index_dir))
        return self._cache

    def submit_refresh(
        self,
        handle: RepoHandle,
        *,
        rebuild: bool = False,
        paths: list[str] | None = None,
        include_submission: bool = False,
    ) -> Job | tuple[Job, str]:
        result = handle.refresh(rebuild=rebuild, paths=paths, include_submission=include_submission)
        job = result[0] if include_submission else result
        with self._mutex:
            self._job_owners[job.job_id] = handle
        return result

    def get_job(self, job_id: str, repo: Path | str | None = None) -> tuple[RepoHandle, Job]:
        """Look up a job inside the explicitly resolved canonical repository."""
        with self._mutex:
            owner = self._job_owners.get(job_id)
        requested = self._job_requested_handle(repo, owner)
        if owner is not None and owner.root != requested.root:
            raise PriorartError(
                JOB_REPOSITORY_MISMATCH,
                f"job {job_id} belongs to {owner.root}, not {requested.root}.",
                job_id=job_id,
                repo=str(owner.root),
                resolved_repo=str(requested.root),
            )
        if owner is None:
            live = requested.job(job_id)
            if live is not None:
                with self._mutex:
                    self._job_owners[job_id] = requested
                return requested, live
            # a restarted service has no in-memory owner: the journal row is
            # the honest answer (reconciled as interrupted when mid-run)
            fallback = requested._journal_job(job_id)
            if fallback is not None:
                return requested, fallback
        if owner is None:
            raise PriorartError(
                JOB_NOT_FOUND,
                f"No indexing job {job_id} exists.",
                job_id=job_id,
                resolved_repo=str(requested.root),
            )
        job = owner.job(job_id)
        if job is None:
            raise PriorartError(
                JOB_NOT_FOUND,
                f"No indexing job {job_id} exists.",
                job_id=job_id,
                resolved_repo=str(requested.root),
            )
        return owner, job

    def _job_requested_handle(self, repo, owner: RepoHandle | None) -> RepoHandle:
        """Resolve a job repo, reusing only a proven canonical owner root."""
        if repo is not None and owner is not None:
            candidate = Path(repo)
            if candidate == owner.root:
                return owner
            if candidate.is_absolute() and candidate.exists():
                canonical = candidate.resolve()
                if canonical == owner.root:
                    return owner
        if repo is None and not self._defaults and owner is not None:
            # Internal callers already holding a submitted Job may omit repo.
            # Public MCP calls resolve an explicit/default repo before here.
            return owner
        return self.resolve(repo)

    def cancel_job(self, job_id: str, repo: Path | str | None = None) -> Job:
        """Request cancellation of a job owned by this service."""
        handle, job = self.get_job(job_id, repo)
        cancelled = handle.cancel_job(job_id)
        if cancelled is None:
            return job
        return cancelled

    def workspaces(self) -> dict:
        """Workspace candidates by origin; never changes any selection."""
        return {
            "configured": [str(Path(repo)) for repo in self._defaults],
            "known_indexed": [str(root) for root in known_roots(self.config.index_dir)],
        }

    def sweep(self, now: float | None = None) -> list[Path]:
        """Close idle or vanished workspaces and prune stores of dead ones.

        Agents open a worktree, work in it and drop it; without this every
        workspace ever resolved keeps its watcher, jobs and connections for
        the daemon's lifetime. A workspace with a queued or running job is
        never closed. Git runs outside the registry lock. Returns the roots
        whose handles were closed.
        """
        now = time.monotonic() if now is None else now
        idle = self.config.workspace_idle_seconds
        with self._mutex:
            roots = list(self._handles)
        dead = {root for root in roots if not is_worktree_root(root)}
        with self._mutex:
            stale = [
                handle
                for handle in self._handles.values()
                if not handle.busy()
                and (handle.root in dead or (idle > 0 and now - handle.last_used > idle))
            ]
            for handle in stale:
                del self._handles[handle.root]
            # the journal answers for jobs of closed handles
            self._job_owners = {
                job_id: owner for job_id, owner in self._job_owners.items() if owner not in stale
            }
            open_roots = list(self._handles)
            gc_due = now >= self._next_gc
            if gc_due:
                self._next_gc = now + GC_INTERVAL_SECONDS
        for handle in stale:
            handle.close()
        if gc_due:
            prune_dead_worktrees(self.config.index_dir, is_worktree_root, keep=open_roots)
        return [handle.root for handle in stale]

    def close(self) -> None:
        with self._mutex:
            handles = list(self._handles.values())
            cache, self._cache = self._cache, None
        for handle in handles:
            handle.close()
        if cache is not None:
            cache.close()
