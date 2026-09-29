"""Workspace lifecycle for agent worktrees.

Agents create and drop worktrees constantly: an idle or vanished workspace
must release its watcher, jobs and connections; stores of dead worktrees
are pruned; quiet watchers back off; WAL files stay bounded; the first
search of a new worktree starts its own initial refresh.
"""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from priorart import coordinator
from priorart.core import INDEX_NOT_READY, PriorartError, is_worktree_root
from priorart.core.config import Config
from priorart.indexing.watcher import start_watcher
from priorart.models.embed_cache import WAL_SIZE_LIMIT as CACHE_WAL_LIMIT
from priorart.models.embed_cache import EmbedCache
from priorart.registry import GC_INTERVAL_SECONDS, RepoHandle, RuntimeRegistry
from priorart.storage import StoreProfile, initialize_writer, prune_dead_worktrees, worktree_dir
from priorart.storage.store import WAL_SIZE_LIMIT
from tests.helpers import make_config, repo_with_files, wait_job

SAMPLE = {"src/app.py": "def lifecycle_target():\n    return 1\n"}
HOUR = 3600.0


def _registry(tmp_path: Path, **overrides) -> RuntimeRegistry:
    return RuntimeRegistry(make_config(tmp_path, **overrides))


def _indexed(registry: RuntimeRegistry, repo: Path) -> RepoHandle:
    handle = registry.resolve(repo)
    assert wait_job(registry, registry.submit_refresh(handle).job_id).state == "completed"
    return handle


# --- defaults ------------------------------------------------------------------


def test_lifecycle_defaults():
    config = Config(_env_file=None)
    assert config.workspace_idle_seconds == 900.0
    assert config.watch_idle_interval == 60.0
    assert config.watch_content_interval == 300.0
    assert GC_INTERVAL_SECONDS == HOUR
    assert coordinator.SWEEP_INTERVAL == 60.0


# --- WAL bound -------------------------------------------------------------------


def test_store_and_cache_bound_their_wal(tmp_path):
    assert WAL_SIZE_LIMIT == CACHE_WAL_LIMIT == 64 * 1024 * 1024
    conn = initialize_writer(tmp_path / "s.db", StoreProfile(embed_dim=4))
    try:
        assert conn.execute("PRAGMA journal_size_limit").fetchone()[0] == WAL_SIZE_LIMIT
    finally:
        conn.close()
    cache = EmbedCache(tmp_path / "cache.db")
    try:
        limit = cache._conn.execute("PRAGMA journal_size_limit").fetchone()[0]
        assert limit == CACHE_WAL_LIMIT
    finally:
        cache.close()


# --- worktree liveness -----------------------------------------------------------


def test_is_worktree_root(tmp_path):
    repo = repo_with_files(tmp_path / "repo", SAMPLE)
    assert is_worktree_root(repo.resolve())
    assert not is_worktree_root((repo / "src").resolve())
    pruned = tmp_path / "pruned"
    pruned.mkdir()
    (pruned / ".git").write_text("gitdir: /nonexistent/worktrees/pruned\n")
    assert not is_worktree_root(pruned)
    shutil.rmtree(repo)
    assert not is_worktree_root(repo)


# --- store pruning ---------------------------------------------------------------


def test_prune_removes_only_dead_unkept_stores(tmp_path):
    live = repo_with_files(tmp_path / "live", SAMPLE).resolve()
    dead = repo_with_files(tmp_path / "dead", SAMPLE).resolve()
    kept = repo_with_files(tmp_path / "kept", SAMPLE).resolve()
    registry = _registry(tmp_path)
    try:
        for repo in (live, dead, kept):
            _indexed(registry, repo)
    finally:
        registry.close()
    index_dir = tmp_path / "indexes"
    shutil.rmtree(dead)
    shutil.rmtree(kept)

    removed = prune_dead_worktrees(index_dir, is_worktree_root, keep=[kept])

    assert removed == [dead]
    assert not worktree_dir(index_dir, dead).exists()
    assert worktree_dir(index_dir, live).exists()
    assert worktree_dir(index_dir, kept).exists()


def test_prune_without_index_dir_is_a_noop(tmp_path):
    assert prune_dead_worktrees(tmp_path / "absent", is_worktree_root) == []


# --- registry sweep --------------------------------------------------------------


def test_sweep_closes_idle_workspace_and_answers_jobs_from_journal(tmp_path):
    repo = repo_with_files(tmp_path / "repo", SAMPLE).resolve()
    registry = _registry(tmp_path, workspace_idle_seconds=10.0)
    try:
        handle = registry.resolve(repo)
        job = wait_job(registry, registry.submit_refresh(handle).job_id)

        assert registry.sweep(now=handle.last_used + 5.0) == []
        assert registry.sweep(now=handle.last_used + 11.0) == [repo]
        assert handle._closed

        # the owner is gone; the journal still answers for the finished job
        owner, recovered = registry.get_job(job.job_id, repo)
        assert owner is not handle
        assert recovered.state == "completed"
        # the workspace reopens transparently
        assert registry.resolve(repo) is owner
    finally:
        registry.close()


def test_sweep_keeps_busy_and_disabled_workspaces(tmp_path):
    repo = repo_with_files(tmp_path / "repo", SAMPLE).resolve()
    registry = _registry(tmp_path, workspace_idle_seconds=10.0)
    try:
        handle = _indexed(registry, repo)
        handle.busy = lambda: True
        assert registry.sweep(now=handle.last_used + HOUR) == []
    finally:
        registry.close()

    registry = _registry(tmp_path, workspace_idle_seconds=0.0)
    try:
        handle = registry.resolve(repo)
        assert registry.sweep(now=handle.last_used + HOUR) == []
        assert registry.resolve(repo) is handle
    finally:
        registry.close()


def test_sweep_closes_vanished_workspace_and_prunes_its_store(tmp_path):
    repo = repo_with_files(tmp_path / "repo", SAMPLE).resolve()
    registry = _registry(tmp_path, workspace_idle_seconds=0.0)
    try:
        handle = _indexed(registry, repo)
        store_dir = worktree_dir(tmp_path / "indexes", repo)
        assert store_dir.exists()
        shutil.rmtree(repo)

        assert registry.sweep(now=handle.last_used) == [repo]
        assert not store_dir.exists()
    finally:
        registry.close()


def test_sweep_prunes_stores_once_per_interval(tmp_path, monkeypatch):
    calls: list[list[Path]] = []

    def fake_prune(_index_dir, _is_live, keep=()):
        calls.append(list(keep))
        return []

    monkeypatch.setattr("priorart.registry.prune_dead_worktrees", fake_prune)
    repo = repo_with_files(tmp_path / "repo", SAMPLE).resolve()
    registry = _registry(tmp_path)
    try:
        registry.resolve(repo)
        registry.sweep(now=1000.0)
        registry.sweep(now=1000.0 + GC_INTERVAL_SECONDS - 1)
        assert calls == [[repo]]
        registry.sweep(now=1000.0 + GC_INTERVAL_SECONDS)
        assert len(calls) == 2
    finally:
        registry.close()


def test_resolve_touches_the_handle(tmp_path):
    repo = repo_with_files(tmp_path / "repo", SAMPLE).resolve()
    registry = _registry(tmp_path, watch_interval=HOUR)
    try:
        handle = registry.resolve(repo)
        handle.last_used = handle._last_wake = 0.0
        handle._wake.clear()
        assert registry.resolve(repo) is handle
        assert handle.last_used > 0.0
        assert handle._wake.is_set()
        # a second request within the watch interval does not wake again
        handle._wake.clear()
        handle.last_used = 0.0
        assert registry.resolve(repo / "src") is handle
        assert handle.last_used > 0.0
        assert not handle._wake.is_set()
    finally:
        registry.close()


def test_touch_wakes_exactly_at_the_interval_boundary(tmp_path, monkeypatch):
    repo = repo_with_files(tmp_path / "repo", SAMPLE).resolve()
    handle = RepoHandle(repo, make_config(tmp_path, watch_interval=2.0), None)
    clock = iter([100.0, 102.0])
    monkeypatch.setattr("priorart.registry.time", SimpleNamespace(monotonic=lambda: next(clock)))
    handle._last_wake = 98.5
    handle.touch()  # 1.5 s after the last wake
    assert not handle._wake.is_set()
    assert handle.last_used == 100.0
    handle._last_wake = 100.0
    handle.touch()  # exactly one interval later
    assert handle._wake.is_set()
    assert handle._last_wake == 102.0


def test_busy_follows_active_jobs(tmp_path):
    repo = repo_with_files(tmp_path / "repo", SAMPLE).resolve()
    registry = _registry(tmp_path)
    try:
        handle = registry.resolve(repo)
        assert not handle.busy()  # no job manager yet
        job = wait_job(registry, registry.submit_refresh(handle).job_id)
        assert not handle.busy()
        for state in ("queued", "running"):
            handle._jobs._jobs[job.job_id].state = state
            assert handle.busy()
        handle._jobs._jobs[job.job_id].state = "completed"
    finally:
        registry.close()


# --- janitor ---------------------------------------------------------------------


def test_janitor_sweeps_at_start_and_stops(monkeypatch):
    monkeypatch.setattr(coordinator, "SWEEP_INTERVAL", 0.01)
    sweeps: list[float] = []

    class FakeRegistry:
        def sweep(self):
            sweeps.append(time.monotonic())
            if len(sweeps) == 1:
                raise RuntimeError("one bad sweep must not kill the janitor")

    stop = threading.Event()
    thread = threading.Thread(target=coordinator._sweep_until, args=(FakeRegistry(), stop))
    thread.start()
    deadline = time.monotonic() + 5
    while len(sweeps) < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    stop.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert len(sweeps) >= 3


# --- watcher backoff -------------------------------------------------------------


def _count_ticks(**kwargs) -> tuple[list[float], threading.Event, object]:
    ticks: list[float] = []

    def open_state():
        ticks.append(time.monotonic())

    wake = threading.Event()
    stop = start_watcher(
        Path("/nonexistent"),
        "/nonexistent",
        open_state,
        lambda _paths: None,
        interval=0.01,
        debounce=0.0,
        content_interval=999.0,
        wake=wake,
        **kwargs,
    )
    return ticks, wake, stop


def test_next_delay_doubles_caps_and_resets():
    from priorart.indexing.watcher import _next_delay

    delays = (2.0, 60.0)
    assert _next_delay(2.0, delays, reset=False) == 4.0
    assert _next_delay(40.0, delays, reset=False) == 60.0
    assert _next_delay(60.0, delays, reset=False) == 60.0
    assert _next_delay(60.0, delays, reset=True) == 2.0


def test_quiet_watcher_backs_off_and_wakes_on_request():
    ticks, wake, stop = _count_ticks(idle_interval=0.32)
    try:
        time.sleep(1.0)
        # 0.01, 0.02, 0.04 ... capped at 0.32: a handful of ticks, not ~100
        assert len(ticks) <= 12
        before = len(ticks)
        wake.set()
        deadline = time.monotonic() + 1.0
        while len(ticks) == before and time.monotonic() < deadline:
            time.sleep(0.005)
        assert len(ticks) > before, "a request did not wake the watcher"
    finally:
        stop()


def test_watcher_without_idle_interval_keeps_its_pace():
    ticks, _wake, stop = _count_ticks()
    try:
        time.sleep(0.5)
    finally:
        stop()
    assert len(ticks) >= 8


def test_watcher_stop_interrupts_a_long_backoff():
    _ticks, _wake, stop = _count_ticks(idle_interval=HOUR)
    time.sleep(0.2)
    started = time.monotonic()
    stop()
    assert time.monotonic() - started < 1.0


def test_detected_change_resets_the_backoff(tmp_path):
    repo = repo_with_files(tmp_path / "repo", SAMPLE).resolve()
    registry = _registry(tmp_path)
    try:
        handle = _indexed(registry, repo)
        ticks: list[float] = []

        def open_state():
            ticks.append(time.monotonic())
            return handle._published_file_state()

        submits: list[object] = []
        stop = start_watcher(
            repo,
            str(repo),
            open_state,
            submits.append,
            interval=0.01,
            debounce=0.0,
            content_interval=999.0,
            idle_interval=0.64,
        )
        try:
            time.sleep(1.2)  # the delay has grown to its cap
            (repo / "src/app.py").write_text("def lifecycle_target():\n    return 2\n")
            deadline = time.monotonic() + 3
            while not submits and time.monotonic() < deadline:
                time.sleep(0.01)
            assert submits
            changed_at = time.monotonic()
            time.sleep(0.3)
            # back at the base pace right after the change
            assert len([tick for tick in ticks if tick > changed_at]) >= 2
        finally:
            stop()
    finally:
        registry.close()


# --- first search bootstraps the index ------------------------------------------


def test_first_search_starts_the_initial_refresh(tmp_path):
    repo = repo_with_files(tmp_path / "repo", SAMPLE).resolve()
    registry = _registry(tmp_path)
    try:
        handle = registry.resolve(repo)
        with pytest.raises(PriorartError) as first:
            handle.search("lifecycle_target")
        details = first.value.payload()
        assert details["code"] == INDEX_NOT_READY
        assert "not built yet" in details["message"]
        assert "get_index_job" in details["next_action"]
        job = wait_job(registry, details["job_id"])
        assert job.state == "completed"
        assert handle.search("lifecycle_target").candidates
    finally:
        registry.close()


def test_map_symbols_on_absent_index_starts_the_refresh(tmp_path):
    repo = repo_with_files(tmp_path / "repo", SAMPLE).resolve()
    registry = _registry(tmp_path)
    try:
        handle = registry.resolve(repo)
        with pytest.raises(PriorartError) as err:
            handle.map_symbols("**")
        assert wait_job(registry, err.value.details["job_id"]).state == "completed"
    finally:
        registry.close()


def test_not_ready_without_bootstrap_asks_for_refresh(tmp_path):
    repo = repo_with_files(tmp_path / "repo", SAMPLE).resolve()
    config = make_config(tmp_path)
    registry = RuntimeRegistry(config)
    try:
        handle = RepoHandle(repo, config, registry.models)
        with pytest.raises(PriorartError, match="run refresh_index first") as err:
            handle.search("lifecycle_target")
        assert "job_id" not in err.value.details
    finally:
        registry.close()


def test_failed_bootstrap_falls_back_to_plain_not_ready(tmp_path):
    repo = repo_with_files(tmp_path / "repo", SAMPLE).resolve()
    registry = _registry(tmp_path)
    try:
        handle = registry.resolve(repo)
        handle.close()  # a closed handle refuses to start jobs
        with pytest.raises(PriorartError, match="run refresh_index first") as err:
            handle.search("lifecycle_target")
        assert "job_id" not in err.value.details
    finally:
        registry.close()


# --- CLI -------------------------------------------------------------------------


def test_cli_gc_removes_dead_stores(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from priorart.cli import app

    dead = repo_with_files(tmp_path / "dead", SAMPLE).resolve()
    registry = _registry(tmp_path)
    try:
        _indexed(registry, dead)
    finally:
        registry.close()
    shutil.rmtree(dead)
    monkeypatch.setenv("PRIORART_INDEX_DIR", str(tmp_path / "indexes"))

    result = CliRunner().invoke(app, ["gc"])

    assert result.exit_code == 0, result.output
    assert f"removed: {dead}" in result.output
    assert "1 stale store(s) removed" in result.output
    assert not worktree_dir(tmp_path / "indexes", dead).exists()
