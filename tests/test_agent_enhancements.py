"""Tests for agent-focused indexing and retrieval enhancements."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from priorart import server as server_mod
from priorart.core import SEARCH_LANGS, PriorartError
from priorart.indexing.parser import SUPPORTED_LANGS, parse_source
from priorart.registry import RuntimeRegistry
from priorart.retrieval import format_report
from tests.helpers import git, init_repo, make_config, repo_with_files


def _wait_refresh(registry: RuntimeRegistry, repo: Path):
    from priorart.core.jobs import FINAL_STATES

    handle = registry.resolve(repo)
    job = registry.submit_refresh(handle)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        _handle, current = registry.get_job(job.job_id, repo)
        if current.state in FINAL_STATES:
            assert current.lexical_ready
            return handle
        time.sleep(0.01)
    raise AssertionError("refresh job did not finish")


def test_supported_langs_matches_search_vocabulary():
    assert SEARCH_LANGS == SUPPORTED_LANGS


def test_module_docstrings_indexed_for_python_and_rust():
    py_init = b'"""Quota policy owner for model calls."""\n\n__all__ = ["QuotaPolicy"]\n\nclass QuotaPolicy:\n    pass\n'
    py_res = parse_source(py_init, "python", "src/syn/quota/__init__.py")
    modules = [s for s in py_res.symbols if s.kind == "module"]
    assert len(modules) == 1
    assert modules[0].name == "quota"
    assert modules[0].qualname == "src.syn.quota"
    assert "Quota policy owner" in modules[0].docstring
    assert modules[0].visibility == "public"

    rs_lib = b"//! Workspace snapshot storage and admission.\n\npub fn open() {}\n"
    rs_res = parse_source(rs_lib, "rust", "crates/hecate-git/src/lib.rs")
    rs_modules = [s for s in rs_res.symbols if s.kind == "module"]
    assert len(rs_modules) == 1
    assert rs_modules[0].name == "src"
    assert "Workspace snapshot storage" in rs_modules[0].docstring


def test_doc_comments_extracted_for_rust_go_and_typescript():
    rust_src = (
        b"/// Open an immutable workspace snapshot.\n"
        b"#[inline]\n"
        b"pub fn open_snapshot() {}\n\n"
        b"fn internal_helper() {}\n"
    )
    rust_syms = {s.name: s for s in parse_source(rust_src, "rust", "src/lib.rs").symbols}
    assert rust_syms["open_snapshot"].docstring == "Open an immutable workspace snapshot."
    assert rust_syms["open_snapshot"].visibility == "public"
    assert rust_syms["internal_helper"].visibility == "private"

    go_src = (
        b"package calc\n\n"
        b"// PriceQuote holds the computed total.\n"
        b"type PriceQuote struct{}\n\n"
        b"// CalculateTotal sums line items.\n"
        b"func CalculateTotal() {}\n\n"
        b"func helper() {}\n"
    )
    go_syms = {s.name: s for s in parse_source(go_src, "go", "calc.go").symbols}
    assert go_syms["PriceQuote"].docstring == "PriceQuote holds the computed total."
    assert go_syms["PriceQuote"].visibility == "public"
    assert go_syms["CalculateTotal"].docstring == "CalculateTotal sums line items."
    assert go_syms["helper"].visibility == "private"

    ts_src = (
        b"/**\n * Render the review summary panel.\n */\n"
        b"export function renderSummary() {}\n\n"
        b"function localHelper() {}\n"
    )
    ts_syms = {s.name: s for s in parse_source(ts_src, "typescript", "ui/panel.ts").symbols}
    assert ts_syms["renderSummary"].docstring == "Render the review summary panel."
    assert ts_syms["renderSummary"].visibility == "public"
    assert ts_syms["localHelper"].visibility == "private"


def test_python_visibility_respects_dunder_all_and_underscores():
    src = (
        b'__all__ = ["public_entry"]\n\n'
        b"def public_entry():\n    pass\n\n"
        b"def unexported_helper():\n    pass\n\n"
        b"def _private_helper():\n    pass\n"
    )
    syms = {s.name: s for s in parse_source(src, "python", "pkg/api.py").symbols}
    assert syms["public_entry"].visibility == "public"
    assert syms["unexported_helper"].visibility == "private"
    assert syms["private_helper" if "private_helper" in syms else "_private_helper"].visibility == (
        "private"
    )


def test_fts_bm25_weights_qualname_above_body_and_tracks_ref_counts(tmp_path):
    repo = repo_with_files(
        tmp_path / "repo",
        {
            "src/core/retry.py": (
                "def retry_provider_call():\n"
                "    return True\n\n"
                "def _retry_provider_call_impl():\n"
                "    return retry_provider_call()\n"
            ),
            "src/worker/a.py": "def run_a():\n    return retry_provider_call()\n",
            "src/worker/b.py": "def run_b():\n    return retry_provider_call()\n",
            "src/noise.py": (
                "def unrelated_noise():\n"
                "    # mentions retry_provider_call retry_provider_call in body\n"
                "    return retry_provider_call()\n"
            ),
        },
    )
    registry = RuntimeRegistry(make_config(tmp_path))
    try:
        handle = _wait_refresh(registry, repo)
        report = handle.search("retry provider call", k=5, mode="fast")
        assert report.candidates
        top = report.candidates[0]
        assert top.qualname == "retry_provider_call"
        assert top.visibility == "public"
        assert top.ref_count == 3
        rendered = format_report(report)
        assert "[3 refs]" in rendered
    finally:
        registry.close()


def test_search_filters_by_path_glob_and_lang_and_validates_lang(tmp_path):
    repo = repo_with_files(
        tmp_path / "repo",
        {
            "src/backend/auth.py": "def verify_token():\n    return True\n",
            "frontend/auth.ts": "export function verify_token() { return true; }\n",
        },
    )
    registry = RuntimeRegistry(make_config(tmp_path))
    try:
        handle = _wait_refresh(registry, repo)
        py_only = handle.search("verify_token", mode="fast", lang="python")
        assert [c.path for c in py_only.candidates] == ["src/backend/auth.py"]

        fe_only = handle.search("verify_token", mode="fast", path_glob="frontend/**")
        assert [c.path for c in fe_only.candidates] == ["frontend/auth.ts"]

        with pytest.raises(PriorartError) as err:
            handle.search("verify_token", mode="fast", lang="cobol")
        assert err.value.code == "INVALID_ARGUMENT"
        assert err.value.details["violations"] == [
            {"field": "lang", "input": "cobol", "accepted": list(SEARCH_LANGS)}
        ]
    finally:
        registry.close()

    mcp = server_mod.build_server(repo, config=make_config(tmp_path), embedded=True)
    result = asyncio.run(
        mcp.call_tool(
            "search_codebase",
            {
                "query": "verify_token",
                "mode": "fast",
                "path_glob": "frontend/**",
                "lang": "typescript",
            },
        )
    )
    assert not result.is_error
    data = result.structured_content["data"]
    assert data["path_glob"] == "frontend/**"
    assert data["lang"] == "typescript"
    assert [c["path"] for c in data["candidates"]] == ["frontend/auth.ts"]


def test_stale_while_revalidate_triggers_background_refresh_when_watch_enabled(tmp_path):
    repo = init_repo(tmp_path / "repo")
    (repo / "app.py").write_text("def initial_symbol():\n    return 1\n")
    git(repo, "add", "app.py")
    git(repo, "commit", "-q", "-m", "init")

    # Large watch_interval so the periodic watcher does not beat our search,
    # while auto-refresh (> 0) is enabled.
    registry = RuntimeRegistry(make_config(tmp_path, watch_interval=300.0))
    try:
        handle = _wait_refresh(registry, repo)
        (repo / "app.py").write_text("def initial_symbol():\n    return 2\n")
        git(repo, "add", "app.py")
        git(repo, "commit", "-q", "-m", "move head")

        report = handle.search("initial_symbol", mode="fast")
        assert report.candidates[0].qualname == "initial_symbol"
        assert any("background refresh job" in w for w in report.warnings)
    finally:
        registry.close()
