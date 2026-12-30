import ast
import functools
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

from core.config import get_app_version


@functools.lru_cache(maxsize=1)
def _get_test_py_files() -> tuple[Path, ...]:
    tests_dir = Path(__file__).resolve().parents[2] / "tests"
    return tuple(tests_dir.rglob("*.py"))


@functools.lru_cache(maxsize=None)
def _parse_ast_cached(py_file: Path) -> ast.Module | None:
    try:
        return ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    except (SyntaxError, UnicodeDecodeError):
        return None


def test_python_ast_compilation_and_hygiene():
    """
    Parses all repository Python files using the standard library `ast.parse`
    to guarantee zero syntax errors, malformed tokens, or invalid indentations.
    Additionally runs `ruff check --select F821` if ruff is available in the environment.
    """
    root_dir = Path(__file__).resolve().parents[2]
    targets = [
        "engine",
        "tests",
        "scripts",
        "config/skills",
        "main.py",
    ]

    failed_files: list[str] = []
    py_files_checked = 0

    for target_name in targets:
        target_path = root_dir / target_name
        if not target_path.exists():
            continue
        if target_path.is_file() and target_path.suffix == ".py":
            files = [target_path]
        else:
            files = list(target_path.rglob("*.py"))

        for py_file in files:
            py_files_checked += 1
            try:
                content = py_file.read_text(encoding="utf-8")
                ast.parse(content, filename=str(py_file))
            except Exception as e:
                failed_files.append(f"{py_file.relative_to(root_dir)}: {e}")

    assert py_files_checked > 0, "No python files found to check!"
    assert not failed_files, f"AST syntax/parsing errors found in {len(failed_files)} file(s):\n" + "\n".join(
        failed_files
    )

    # Optional Ruff full check if ruff is installed in the current environment
    try:
        ruff_check = subprocess.run(
            [sys.executable, "-m", "ruff", "--version"],
            cwd=root_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        if ruff_check.returncode == 0:
            res = subprocess.run(
                [sys.executable, "-m", "ruff", "check", "."],
                cwd=root_dir,
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"Ruff check failed:\n{res.stdout}\n{res.stderr}"
    except FileNotFoundError:
        pass


_DOC_LINK_PATTERN = re.compile(
    r"\[.*?\]\((file:///[^#\s\)]+|[^:\s\)]+\.(?:md|py|json|sql|txt|sh|csv|yaml|yml|png|jpg|jpeg|svg))(?:#[^)]*)?\)"
)
_ABSOLUTE_DRIVE_URI_PATTERN = re.compile(r"^file:///[a-zA-Z]:")


def _get_git_tracked_paths(root_dir: Path) -> tuple[frozenset[str], frozenset[str]] | None:
    """
    Returns `(tracked_files, tracked_dirs)` from `git ls-files -z` run in `root_dir`, where
    `tracked_files` holds POSIX repo-relative file paths and `tracked_dirs` holds every ancestor
    directory POSIX path of those files plus `"."`. Returns None when git is unavailable or fails.
    """
    try:
        result = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=root_dir,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    if result.returncode != 0:
        return None

    tracked_files: set[str] = set()
    tracked_dirs: set[str] = {"."}
    for entry in result.stdout.decode("utf-8", errors="surrogateescape").split("\0"):
        if not entry:
            continue
        posix_path = entry.replace("\\", "/")
        tracked_files.add(posix_path)
        parts = posix_path.split("/")
        for i in range(1, len(parts)):
            tracked_dirs.add("/".join(parts[:i]))
    return frozenset(tracked_files), frozenset(tracked_dirs)


def _find_doc_markdown_link_issues(
    root_dir: Path,
    md_files: list[Path],
    tracked_paths: tuple[frozenset[str], frozenset[str]] | None,
) -> tuple[list[str], list[str], list[str], int]:
    """
    Scans markdown files for local file links (file:///... and relative references) and classifies
    every target. Returns `(broken_links, untracked_links, absolute_uri_links, links_checked)`:

    - machine-specific absolute URIs (`file:///C:/...`) -> `absolute_uri_links`;
    - targets escaping `root_dir` or not existing on disk -> `broken_links`;
    - when `tracked_paths` is given, directory targets missing from `tracked_dirs` and file
      targets missing from `tracked_files` -> `untracked_links` (mirrors a clean CI checkout).
    """
    root_resolved = root_dir.resolve()
    broken_links: list[str] = []
    untracked_links: list[str] = []
    absolute_uri_links: list[str] = []
    links_checked = 0

    for doc_file in md_files:
        content = doc_file.read_text(encoding="utf-8")
        for match in _DOC_LINK_PATTERN.finditer(content):
            target = match.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            links_checked += 1
            entry = f"{doc_file.relative_to(root_dir).as_posix()} -> {target}"

            if _ABSOLUTE_DRIVE_URI_PATTERN.match(target):
                absolute_uri_links.append(entry)
                continue

            if target.startswith("file:///"):
                target_path = (root_dir / target[len("file:///") :].lstrip("/")).resolve()
            else:
                target_path = (doc_file.parent / target).resolve()

            if not target_path.is_relative_to(root_resolved) or not target_path.exists():
                broken_links.append(entry)
                continue

            if tracked_paths is not None:
                tracked_files, tracked_dirs = tracked_paths
                rel_posix = target_path.relative_to(root_resolved).as_posix()
                if target_path.is_dir():
                    if rel_posix not in tracked_dirs:
                        untracked_links.append(entry)
                elif rel_posix not in tracked_files:
                    untracked_links.append(entry)

    return broken_links, untracked_links, absolute_uri_links, links_checked


def _format_untracked_doc_links_error(untracked_links: list[str]) -> str:
    """Format the failure message for doc links pointing at git-untracked targets.

    Returns "" when there are no untracked links. Otherwise returns a header stating
    the count and clean-CI-checkout impact, the repo convention (plain backticks for
    gitignored/runtime-generated files; markdown links only for git-tracked files),
    and the newline-joined offending entries.
    """
    if not untracked_links:
        return ""
    return (
        f"Found {len(untracked_links)} file link(s) in documentation pointing at git-untracked targets "
        "(they would be missing on a clean CI checkout).\n"
        "Convention: use plain backticks (e.g. `path/to/file`) for gitignored or runtime-generated "
        "files, and markdown links ([...](...)) only for git-tracked repository files.\n"
        + "\n".join(untracked_links)
    )


def test_all_docs_markdown_file_links_exist_on_disk():
    """
    Scans all Markdown documentation files under docs/ and root README.md and verifies that every
    local file link (file:///... and relative file references) resolves to an existing, git-tracked
    file or directory inside the repository — mirroring what a clean CI checkout contains.
    """
    root_dir = Path(__file__).resolve().parents[2]
    docs_dir = root_dir / "docs"
    assert docs_dir.exists(), "docs/ directory does not exist!"

    md_files = list(docs_dir.rglob("*.md"))
    readme_file = root_dir / "README.md"
    if readme_file.exists():
        md_files.append(readme_file)
    assert len(md_files) > 0, "No markdown files found under docs/!"

    tracked_paths = _get_git_tracked_paths(root_dir)
    broken_links, untracked_links, absolute_uri_links, links_checked = _find_doc_markdown_link_issues(
        root_dir, md_files, tracked_paths
    )

    assert not broken_links, f"Found {len(broken_links)} broken file link(s) in documentation:\n" + "\n".join(
        broken_links
    )
    untracked_msg = _format_untracked_doc_links_error(untracked_links)
    assert not untracked_links, untracked_msg
    assert not absolute_uri_links, (
        f"Found {len(absolute_uri_links)} absolute machine-specific file:/// URI(s) in documentation "
        "(use repo-relative links like file:///path instead):\n" + "\n".join(absolute_uri_links)
    )
    assert links_checked > 0, "No markdown file links were checked!"


def test_doc_markdown_link_validator_flags_untracked_and_broken_links(tmp_path):
    """
    Pure dependency-injection checks for _find_doc_markdown_link_issues (zero monkeypatch):
    positive (tracked file + tracked directory links), negative (untracked-but-existing file,
    missing file, machine-specific absolute URI, root-escaping relative path), and the
    tracked_paths=None boundary (no untracked flagging without git data).
    """
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True)
    (docs_dir / "guide.md").write_text("# Guide\n", encoding="utf-8")
    state_dir = tmp_path / "data" / "state"
    state_dir.mkdir(parents=True)
    (state_dir / "runtime.json").write_text("{}\n", encoding="utf-8")

    doc = docs_dir / "index.md"
    doc.write_text(
        "\n".join(
            [
                "[guide](file:///docs/guide.md)",
                "[docs dir](file:///docs)",
                "[runtime](file:///data/state/runtime.json)",
                "[missing](file:///docs/missing.md)",
                "[windows](file:///C:/secret.md)",
                "[escape](../../outside.md)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    tracked_paths = (
        frozenset({"docs/guide.md", "docs/index.md"}),
        frozenset({".", "docs", "data", "data/state"}),
    )
    broken, untracked, absolute, checked = _find_doc_markdown_link_issues(tmp_path, [doc], tracked_paths)

    assert checked == 6, f"expected 6 links checked, got {checked}: {checked}"
    assert absolute == ["docs/index.md -> file:///C:/secret.md"], absolute
    assert sorted(broken) == sorted(
        [
            "docs/index.md -> file:///docs/missing.md",
            "docs/index.md -> ../../outside.md",
        ]
    ), broken
    assert untracked == ["docs/index.md -> file:///data/state/runtime.json"], untracked

    # Positive: tracked file link and tracked directory link produce zero issues.
    flagged_targets = {entry.split(" -> ", 1)[1] for entry in broken + untracked + absolute}
    assert "file:///docs/guide.md" not in flagged_targets
    assert "file:///docs" not in flagged_targets

    # Boundary: without git data (tracked_paths=None) nothing is flagged as untracked.
    broken_ng, untracked_ng, absolute_ng, checked_ng = _find_doc_markdown_link_issues(tmp_path, [doc], None)
    assert checked_ng == 6
    assert untracked_ng == []
    assert sorted(broken_ng) == sorted(broken)
    assert absolute_ng == absolute


def test_format_untracked_doc_links_error_convention_message():
    """T-2.3 Positive: _format_untracked_doc_links_error includes the offending entries and
    states the tracked-link vs. backtick-for-gitignored convention explicitly."""
    msg = _format_untracked_doc_links_error(["docs/index.md -> file:///data/state/runtime.json"])
    assert "docs/index.md -> file:///data/state/runtime.json" in msg
    assert "plain backticks" in msg
    assert "gitignored" in msg
    assert "git-tracked" in msg
    assert "clean CI checkout" in msg


def test_format_untracked_doc_links_error_empty_returns_empty_string():
    """T-2.3 Negative: _format_untracked_doc_links_error([]) returns \"\" (no message)."""
    assert _format_untracked_doc_links_error([]) == ""


def test_no_unittest_mock_introspection_in_production_code():
    """
    Ensures production modules do not inspect test runner mocks (assert_called, mock_calls)
    or probe sys.modules for test monkeypatches.
    """
    root_dir = Path(__file__).resolve().parents[2]
    prod_dirs = [
        root_dir / "engine" / "orchestration",
        root_dir / "engine" / "pipeline",
        root_dir / "engine" / "services",
        root_dir / "engine" / "core",
        root_dir / "engine" / "config_store",
        root_dir / "engine" / "agents",
        root_dir / "engine" / "nlp",
        root_dir / "engine" / "skills",
        root_dir / "engine" / "adapters",
        root_dir / "engine" / "api",
        root_dir / "config" / "skills",
    ]

    violations = []
    forbidden_tokens = ["assert_called", "mock_calls"]

    for p_dir in prod_dirs:
        if not p_dir.exists():
            continue
        for py_file in p_dir.rglob("*.py"):
            text = py_file.read_text(encoding="utf-8")
            for token in forbidden_tokens:
                if token in text:
                    violations.append(
                        f"{py_file.relative_to(root_dir)} contains forbidden test introspection token '{token}'"
                    )

    assert not violations, "\n".join(violations)


def _get_forbidden_patch_targets() -> frozenset[str]:
    """
    DEEP-420 (T-4.6): single source of truth for forbidden patch/monkeypatch targets —
    every uppercase path constant exported in core.paths.__all__ (derived dynamically so new
    constants are covered automatically), the non-core.paths module-level path aliases
    (SETTINGS_FILE, BACKUP_FILE, WORKSPACE_DIR, TOOLS_WORKSPACE_DIR, USAGE_STORE_FILE), plus
    the complete manager/service singleton set.
    """
    import core.paths as core_paths

    path_constants = {name for name in core_paths.__all__ if name.isupper()}
    # Non-core.paths module-level path aliases (config_store.agent_settings, core.config,
    # services.local_tools) that must stay forbidden patch targets even though the dynamic
    # core.paths.__all__ derivation cannot see them.
    path_aliases = {
        "SETTINGS_FILE",
        "BACKUP_FILE",
        "WORKSPACE_DIR",
        "TOOLS_WORKSPACE_DIR",
        "USAGE_STORE_FILE",
    }
    secrets = {
        "SLACK_BOT_TOKEN",
        "SLACK_SIGNING_SECRET",
        "ADMIN_USERNAME",
        "ADMIN_PASSWORD",
        "AUDIT_HMAC_SECRET",
    }
    singletons = {
        "settings_manager",
        "system_settings_manager",
        "app_settings_manager",
        "workflow_manager",
        "db_manager",
        "usage_tracker",
        "pricing_service",
        "thread_state_manager",
        "turn_checkpoint_store",
        "guardrail_service",
        "pii_masker",
        "skill_registry",
        "vector_store",
        "rag_sync_engine",
        "thread_notes_writer",
        "flat_history_recorder",
        "local_tools",
        "mcp_client_manager",
        "store_file",
        "thread_skills_manager",
        "spend_governance",
        "audit_logger",
        "slack_async_client",
        # Plan 299 (T-4.3): remaining cross-test module singletons/constants that must never
        # be patch()/monkeypatch targets — tests use their public reset/configure DI APIs.
        "startup_diagnostics",
        "ip_rate_limiter",
        "readiness_registry",
        "entity_resolver",
        "PROCESSED_EVENTS",
    }
    return frozenset(path_constants | path_aliases | secrets | singletons)


def test_forbidden_patch_targets_cover_core_paths_all_and_singletons():
    """DEEP-420 (T-4.6) unit assertion: the derived forbidden set contains every uppercase
    constant from core.paths.__all__ (incl. DB_PATH, LANCEDB_DIR, INVALID_SETTINGS_DIR,
    STARTUP_WARNINGS_FILE, PRESIDIO_SKILL_EXCLUSIONS_FILE) and the previously omitted
    singletons (settings_manager, thread_state_manager, turn_checkpoint_store,
    guardrail_service, pii_masker, skill_registry, vector_store, rag_sync_engine), plus the
    Plan 299 (T-4.3) additions (startup_diagnostics, ip_rate_limiter, readiness_registry,
    entity_resolver, PROCESSED_EVENTS)."""
    import core.paths as core_paths

    targets = _get_forbidden_patch_targets()
    for name in core_paths.__all__:
        if name.isupper():
            assert name in targets, f"core.paths.__all__ constant {name} missing from forbidden targets"
    # Non-core.paths path aliases must be present explicitly (the __all__ derivation above
    # cannot cover module-level aliases in other modules).
    for alias in ("SETTINGS_FILE", "BACKUP_FILE", "WORKSPACE_DIR", "TOOLS_WORKSPACE_DIR", "USAGE_STORE_FILE"):
        assert alias in targets, f"path alias {alias} missing from forbidden targets"
    for singleton in (
        "settings_manager",
        "thread_state_manager",
        "turn_checkpoint_store",
        "guardrail_service",
        "pii_masker",
        "skill_registry",
        "vector_store",
        "rag_sync_engine",
        "DB_PATH",
        "LANCEDB_DIR",
        "INVALID_SETTINGS_DIR",
        "STARTUP_WARNINGS_FILE",
        "PRESIDIO_SKILL_EXCLUSIONS_FILE",
        # Plan 299 (T-4.3): the previously omitted cross-test singletons/constants.
        "startup_diagnostics",
        "ip_rate_limiter",
        "readiness_registry",
        "entity_resolver",
        "PROCESSED_EVENTS",
    ):
        assert singleton in targets, f"{singleton} missing from forbidden targets"


def test_no_monkeypatch_setattr_on_module_paths_or_managers():
    """
    Ensures test files and conftest.py do not use monkeypatch.setattr on module-level path constants
    or manager singletons, enforcing dependency injection and IZVOR_* environment overrides instead.
    """
    import ast

    root_dir = Path(__file__).resolve().parents[2]

    forbidden_targets = _get_forbidden_patch_targets()

    violations = []

    for py_file in _get_test_py_files():
        tree = _parse_ast_cached(py_file)
        if tree is None:
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                is_setattr = False
                if isinstance(func, ast.Attribute) and func.attr == "setattr":
                    if isinstance(func.value, ast.Name) and func.value.id == "monkeypatch":
                        is_setattr = True

                if is_setattr and len(node.args) >= 2:
                    target_attr = None
                    arg1 = node.args[1]
                    if isinstance(arg1, ast.Constant) and isinstance(arg1.value, str):
                        target_attr = arg1.value.split(".")[-1]
                    elif isinstance(arg1, ast.Name):
                        target_attr = arg1.id

                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                        leaf = arg0.value.split(".")[-1]
                        if leaf in forbidden_targets:
                            target_attr = leaf

                    if target_attr and target_attr in forbidden_targets:
                        violations.append(
                            f"{py_file.relative_to(root_dir)}:{node.lineno} uses forbidden monkeypatch.setattr on '{target_attr}'"
                        )

    assert not violations, (
        f"Found {len(violations)} forbidden monkeypatch.setattr calls on path constants/managers:\n"
        + "\n".join(violations)
        + "\nUse manager.configure_paths() or dependency injection overrides instead."
    )


def test_no_monkeypatch_setenv_or_delenv():
    """
    Ensures that test files and fixtures do not use monkeypatch.setenv or monkeypatch.delenv,
    enforcing clean parameter injection or manager configure/override APIs instead.
    """
    import ast

    root_dir = Path(__file__).resolve().parents[2]

    violations = []

    for py_file in _get_test_py_files():
        tree = _parse_ast_cached(py_file)
        if tree is None:
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr in ("setenv", "delenv"):
                    if isinstance(func.value, ast.Name) and func.value.id == "monkeypatch":
                        violations.append(
                            f"{py_file.relative_to(root_dir)}:{node.lineno} uses forbidden monkeypatch.{func.attr}"
                        )

    assert not violations, (
        f"Found {len(violations)} forbidden monkeypatch.setenv/delenv calls in test suite:\n"
        + "\n".join(violations)
        + "\nUse manager configure_paths(), parameter injection, or config override functions instead."
    )


def test_zero_monkeypatch_usage_in_test_suite():
    """
    Enforces repository-wide prohibition of pytest monkeypatch fixture and monkeypatch calls.
    Tests must use dependency injection, manager configure_paths(), IZVOR_* overrides,
    or unittest.mock.patch instead.
    """
    import ast

    root_dir = Path(__file__).resolve().parents[2]

    violations = []

    for py_file in _get_test_py_files():
        if py_file.name == "test_code_hygiene.py":
            continue

        tree = _parse_ast_cached(py_file)
        if tree is None:
            continue

        for node in ast.walk(tree):
            # Check function definitions for 'monkeypatch' parameter
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for arg in node.args.args + node.args.kwonlyargs:
                    if arg.arg == "monkeypatch":
                        violations.append(
                            f"{py_file.relative_to(root_dir)}:{node.lineno} function '{node.name}' requests 'monkeypatch' fixture parameter"
                        )

            # Check calls on monkeypatch identifier
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute):
                    if isinstance(func.value, ast.Name) and func.value.id == "monkeypatch":
                        violations.append(
                            f"{py_file.relative_to(root_dir)}:{node.lineno} calls forbidden 'monkeypatch.{func.attr}'"
                        )

    assert not violations, (
        f"Found {len(violations)} forbidden monkeypatch usages in test suite:\n"
        + "\n".join(violations)
        + "\nUse manager configure_paths(), dependency injection, or unittest.mock.patch instead."
    )


def test_no_direct_private_module_attribute_assignment_in_tests():
    """
    DA-404: flags direct mutations of private attributes (`._*`) on non-`self` targets in test files
    (including nested subscripts, chained attributes, `del`, and mutating container calls).
    Tests must use the module's configure_*/reset_* DI APIs instead of mutating privates directly.
    """
    import ast

    root_dir = Path(__file__).resolve().parents[2]

    # Third-party library classes patched in tests (restored in finally); not Izvor module state.
    third_party_patch_attrs = {"_izvor_dual_xpath"}  # ddgs ENGINES yahoo-class patch flag used by web_tools
    mutating_methods = {
        "clear",
        "pop",
        "append",
        "extend",
        "update",
        "setdefault",
        "remove",
        "discard",
        "add",
    }

    def _root_name(expr: ast.AST) -> str | None:
        cur = expr
        while isinstance(cur, (ast.Attribute, ast.Subscript)):
            cur = cur.value
        return cur.id if isinstance(cur, ast.Name) else None

    def _find_private_attr(expr: ast.AST) -> ast.Attribute | None:
        if _root_name(expr) == "self":
            return None
        cur: ast.AST | None = expr
        while cur is not None:
            if isinstance(cur, ast.Subscript):
                cur = cur.value
            elif isinstance(cur, ast.Attribute):
                is_dunder = cur.attr.startswith("__") and cur.attr.endswith("__")
                if (
                    cur.attr.startswith("_")
                    and not is_dunder
                    and cur.attr not in third_party_patch_attrs
                ):
                    return cur
                cur = cur.value
            else:
                return None
        return None

    def _format_target(attr_node: ast.Attribute) -> str:
        root = _root_name(attr_node) or "<expr>"
        return f"{root}.{attr_node.attr}"

    violations = []

    for py_file in _get_test_py_files():
        if py_file.name == "test_code_hygiene.py":
            continue

        tree = _parse_ast_cached(py_file)
        if tree is None:
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                targets = [node.target]
            elif isinstance(node, ast.Delete):
                targets = list(node.targets)
            elif isinstance(node, ast.Call):
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr in mutating_methods
                ):
                    priv = _find_private_attr(node.func.value)
                    if priv is not None:
                        violations.append(
                            f"{py_file.relative_to(root_dir)}:{node.lineno} mutates private attribute "
                            f"'{_format_target(priv)}' via '.{node.func.attr}()'"
                        )
                continue
            else:
                continue

            for target in targets:
                priv = _find_private_attr(target)
                if priv is not None:
                    violations.append(
                        f"{py_file.relative_to(root_dir)}:{node.lineno} directly assigns/deletes private attribute "
                        f"'{_format_target(priv)}'"
                    )

    assert not violations, (
        f"Found {len(violations)} direct private-attribute mutations in the test suite:\n"
        + "\n".join(violations)
        + "\nUse the module's configure_*/reset_* test APIs (dependency injection) instead of mutating privates."
    )


def test_no_duplicate_module_constants_in_models():
    """
    Enforces that module-level constants in engine/core/models.py are never defined
    more than once (e.g. REQUIRED_DEFAULT_WORKFLOW_IDS).
    """
    root_dir = Path(__file__).resolve().parents[2]
    models_file = root_dir / "engine" / "core" / "models.py"
    assert models_file.exists(), "engine/core/models.py does not exist!"

    tree = ast.parse(models_file.read_text(encoding="utf-8"), filename=str(models_file))
    top_level_targets: dict[str, list[int]] = {}

    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    top_level_targets.setdefault(target.id, []).append(node.lineno)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name):
                top_level_targets.setdefault(node.target.id, []).append(node.lineno)

    duplicates = {name: lines for name, lines in top_level_targets.items() if len(lines) > 1}
    assert not duplicates, (
        "Found duplicate top-level constant assignment(s) in engine/core/models.py:\n"
        + "\n".join(f"- {name} at lines {lines}" for name, lines in duplicates.items())
    )


def test_consistent_fastapi_testclient_imports():
    """
    Guarantees that test modules import TestClient from fastapi.testclient,
    preventing inconsistent starlette.testclient imports.
    """
    root_dir = Path(__file__).resolve().parents[2]

    starlette_testclient_usages: list[str] = []

    for py_file in _get_test_py_files():
        tree = _parse_ast_cached(py_file)
        if tree is None:
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "starlette.testclient":
                for alias in node.names:
                    if alias.name == "TestClient":
                        starlette_testclient_usages.append(
                            f"{py_file.relative_to(root_dir)}:{node.lineno} imports TestClient from starlette.testclient"
                        )

    assert not starlette_testclient_usages, (
        f"Found {len(starlette_testclient_usages)} starlette.testclient TestClient import(s):\n"
        + "\n".join(starlette_testclient_usages)
        + "\nImport from fastapi.testclient instead."
    )


def test_zero_patch_object_and_patch_dict_in_test_suite():
    """
    Plan 173 AST Hygiene Guardrail:
    Enforces repository-wide prohibition of `patch.object` and `patch.dict`.
    Tests must use pure dependency injection, constructor parameters, manager configure_paths(),
    or config override APIs instead.
    """
    root_dir = Path(__file__).resolve().parents[2]

    violations: list[str] = []

    for py_file in _get_test_py_files():
        if py_file.name == "test_code_hygiene.py":
            continue

        tree = _parse_ast_cached(py_file)
        if tree is None:
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                # Detect patch.object or patch.dict or mock.patch.object / mock.patch.dict
                if isinstance(func, ast.Attribute) and func.attr in ("object", "dict"):
                    val = func.value
                    is_patch_call = False
                    if isinstance(val, ast.Name) and val.id == "patch":
                        is_patch_call = True
                    elif isinstance(val, ast.Attribute) and val.attr == "patch":
                        is_patch_call = True

                    if is_patch_call:
                        violations.append(
                            f"{py_file.relative_to(root_dir)}:{node.lineno} uses forbidden 'patch.{func.attr}'"
                        )

    assert not violations, (
        f"Found {len(violations)} forbidden patch.object/patch.dict call(s) in test suite:\n"
        + "\n".join(violations)
        + "\nReplace with pure dependency injection, manager configure_paths(), or configure_* overrides."
    )


def test_no_patch_on_module_paths_or_managers():
    """
    Plan 173 AST Hygiene Guardrail:
    Guarantees that `patch(...)` is never used to target module-level path constants,
    security constants, or manager/service singletons. Tests must use manager configure_paths(),
    configure_* overrides, or pure dependency injection instead.
    """
    root_dir = Path(__file__).resolve().parents[2]

    forbidden_targets = _get_forbidden_patch_targets()

    violations: list[str] = []

    for py_file in _get_test_py_files():
        if py_file.name == "test_code_hygiene.py":
            continue

        tree = _parse_ast_cached(py_file)
        if tree is None:
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                is_patch = False
                if isinstance(func, ast.Name) and func.id == "patch":
                    is_patch = True
                elif isinstance(func, ast.Attribute) and func.attr == "patch":
                    is_patch = True

                if is_patch and node.args:
                    first_arg = node.args[0]
                    target_str = None
                    if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
                        target_str = first_arg.value

                    if target_str:
                        leaf = target_str.split(".")[-1]
                        if leaf in forbidden_targets:
                            violations.append(
                                f"{py_file.relative_to(root_dir)}:{node.lineno} uses forbidden patch('{target_str}')"
                            )

    assert not violations, (
        f"Found {len(violations)} forbidden patch() calls on path constants or singletons:\n"
        + "\n".join(violations)
        + "\nUse manager configure_paths(), parameter injection, or configure_* overrides instead."
    )


def _has_future_annotations(tree: ast.Module) -> bool:
    return any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body
    )


def _collect_annotation_nodes(tree: ast.Module) -> list[ast.AST]:
    annotations: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
            for arg in args:
                if arg.annotation is not None:
                    annotations.append(arg.annotation)
            if node.args.vararg and node.args.vararg.annotation is not None:
                annotations.append(node.args.vararg.annotation)
            if node.args.kwarg and node.args.kwarg.annotation is not None:
                annotations.append(node.args.kwarg.annotation)
            if node.returns is not None:
                annotations.append(node.returns)
        elif isinstance(node, ast.AnnAssign) and node.annotation is not None:
            annotations.append(node.annotation)
    return annotations


def test_no_eager_string_union_annotations_without_future():
    """
    Ensures Python 3.11-3.13 compatibility when developing on Python 3.14+ (PEP 649):
    forbids `X | "Y"` / `"X" | Y` union annotations unless `from __future__ import annotations`
    is present at module level.
    """
    root_dir = Path(__file__).resolve().parents[2]
    targets = ["engine", "tests", "config/skills", "main.py"]
    violations: list[str] = []

    for target_name in targets:
        target_path = root_dir / target_name
        if not target_path.exists():
            continue
        files = [target_path] if target_path.is_file() else list(target_path.rglob("*.py"))
        for py_file in files:
            tree = _parse_ast_cached(py_file)
            if tree is None:
                continue
            if _has_future_annotations(tree):
                continue
            for ann in _collect_annotation_nodes(tree):
                for sub in ast.walk(ann):
                    if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr):
                        if any(isinstance(side, ast.Constant) and isinstance(side.value, str) for side in (sub.left, sub.right)):
                            violations.append(
                                f"{py_file.relative_to(root_dir)}:{ann.lineno} -> {ast.unparse(ann)}"
                            )
                            break

    assert not violations, (
        "Found union annotations mixing `|` with string literals without "
        "`from __future__ import annotations` (raises TypeError on Python 3.11-3.13):\n"
        + "\n".join(violations)
    )


def _check_version_sync(root_dir: Path) -> list[str]:
    """
    Verifies that uv.lock, README.md, docs/getting-started/overview.md, and
    docs/architecture/Izvor_System_Architecture_Comprehensive.md stay synchronized
    with the SSOT `[project].version` in pyproject.toml. Fail-closed: any missing
    file or missing current-version marker is reported as a violation.
    """
    violations: list[str] = []
    expected_version = get_app_version(root_dir / "pyproject.toml")

    lock_path = root_dir / "uv.lock"
    if not lock_path.is_file():
        violations.append("uv.lock: lockfile missing — cannot verify izvor package version sync")
    else:
        with open(lock_path, "rb") as fh:
            lock_data = tomllib.load(fh)
        izvor_pkg = next(
            (entry for entry in lock_data.get("package", []) if entry.get("name") == "izvor"),
            None,
        )
        if izvor_pkg is None:
            violations.append("uv.lock: no [[package]] entry named 'izvor' found")
        elif izvor_pkg.get("version") != expected_version:
            violations.append(
                f"uv.lock: izvor package version '{izvor_pkg.get('version')}' does not match "
                f"pyproject.toml [project].version '{expected_version}'"
            )

    definition_pattern = re.compile(r"\*\*Izvor\*\*\s*\(`v(\d+\.\d+\.\d+)`")
    title_pattern = re.compile(r"^# Izvor\b.*\(`v(\d+\.\d+\.\d+)`\)", re.MULTILINE)

    def _check_markers(rel_path: str, checks: list[tuple[re.Pattern[str], str]]) -> None:
        path = root_dir / rel_path
        if not path.is_file():
            violations.append(f"{rel_path}: file missing — cannot verify version marker")
            return
        content = path.read_text(encoding="utf-8")
        for pattern, label in checks:
            found_versions = pattern.findall(content)
            if not found_versions:
                violations.append(
                    f"{rel_path}: missing {label} — expected current-version marker "
                    f"'v{expected_version}' (fail-closed)"
                )
            for found in found_versions:
                if found != expected_version:
                    violations.append(
                        f"{rel_path}: {label} 'v{found}' does not match pyproject.toml "
                        f"[project].version 'v{expected_version}'"
                    )

    _check_markers("README.md", [(definition_pattern, "**Izvor** (`vX.Y.Z`) definition")])
    _check_markers(
        "docs/getting-started/overview.md",
        [(definition_pattern, "**Izvor** (`vX.Y.Z`) definition")],
    )
    _check_markers(
        "docs/architecture/Izvor_System_Architecture_Comprehensive.md",
        [
            (title_pattern, "title (# Izvor ... (`vX.Y.Z`))"),
            (definition_pattern, "**Izvor** (`vX.Y.Z`) definition"),
        ],
    )

    return violations


def test_version_references_synced_with_pyproject_ssot():
    """Live repository: uv.lock and canonical doc version markers must match pyproject.toml [project].version."""
    root_dir = Path(__file__).resolve().parents[2]
    violations = _check_version_sync(root_dir)
    assert violations == [], "Version drift detected between pyproject.toml and synced files:\n" + "\n".join(violations)


def _write_synthetic_versioned_repo(root: Path, version: str = "0.12.0") -> None:
    """Builds a minimal synthetic repo with matching version markers across all synced files."""
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "izvor"\nversion = "{version}"\n',
        encoding="utf-8",
    )
    (root / "uv.lock").write_text(
        f'version = 1\n\n[[package]]\nname = "izvor"\nversion = "{version}"\n',
        encoding="utf-8",
    )
    (root / "README.md").write_text(
        f"**Izvor** (`v{version}`, Python `>=3.11`) is a platform.\n\n"
        "#### Upgrading from `v0.10.x` to `v0.11.0`\n"
        "Historical migration notes must never false-positive the current-version check.\n",
        encoding="utf-8",
    )
    overview_dir = root / "docs" / "getting-started"
    overview_dir.mkdir(parents=True, exist_ok=True)
    (overview_dir / "overview.md").write_text(
        f"# Izvor Platform Overview\n\n**Izvor** (`v{version}`, Python `>=3.11`) is a platform.\n",
        encoding="utf-8",
    )
    arch_dir = root / "docs" / "architecture"
    arch_dir.mkdir(parents=True, exist_ok=True)
    (arch_dir / "Izvor_System_Architecture_Comprehensive.md").write_text(
        f"# Izvor — Architecture Reference (`v{version}`)\n\n"
        f"**Izvor** (`v{version}`, Python `>=3.11`) is a platform.\n",
        encoding="utf-8",
    )


def test_version_sync_helper_detects_mismatches_and_missing_markers(tmp_path):
    """Positive, negative (stale lockfile / stale docs), and boundary (missing marker) checks for _check_version_sync."""
    _write_synthetic_versioned_repo(tmp_path)
    assert _check_version_sync(tmp_path) == []

    # Negative 1: stale uv.lock izvor package version.
    (tmp_path / "uv.lock").write_text(
        'version = 1\n\n[[package]]\nname = "izvor"\nversion = "0.11.0"\n',
        encoding="utf-8",
    )
    violations = _check_version_sync(tmp_path)
    assert any("uv.lock" in v and "0.11.0" in v and "0.12.0" in v for v in violations), violations

    # Negative 2: stale current-version markers in README.md and the architecture title.
    _write_synthetic_versioned_repo(tmp_path)
    readme = tmp_path / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8").replace("v0.12.0", "v0.11.0"), encoding="utf-8")
    arch = tmp_path / "docs" / "architecture" / "Izvor_System_Architecture_Comprehensive.md"
    arch.write_text(arch.read_text(encoding="utf-8").replace("(`v0.12.0`)", "(`v0.11.0`)", 1), encoding="utf-8")
    violations = _check_version_sync(tmp_path)
    assert any("README.md" in v and "v0.11.0" in v for v in violations), violations
    assert any("Izvor_System_Architecture_Comprehensive.md" in v and "v0.11.0" in v for v in violations), violations

    # Boundary: missing version marker in overview.md must fail closed.
    _write_synthetic_versioned_repo(tmp_path)
    (tmp_path / "docs" / "getting-started" / "overview.md").write_text(
        "# Izvor Platform Overview\n\nNo version marker here.\n",
        encoding="utf-8",
    )
    violations = _check_version_sync(tmp_path)
    assert any("overview.md" in v and "missing" in v and "v0.12.0" in v for v in violations), violations


# --- Plan 307 Phase 1 (Complaint #5): model config-to-backup & config-to-docs sync guard ---

_MODEL_SYNC_BACKUP_PAIRS: tuple[tuple[str, str], ...] = (
    ("config/settings/agent_settings.json", "data/backups/agent_settings_backup.json"),
    ("engine/settings/system_agent_settings.json", "data/backups/system_agent_settings_backup.json"),
    ("config/settings/system_settings.json", "data/backups/system_settings_backup.json"),
)

_PERSONAS_CATALOG_REL = "docs/agents-and-skills/personas-catalog.md"
_ARCH_DOC_REL = "docs/architecture/Izvor_System_Architecture_Comprehensive.md"
_INSTALLATION_REL = "docs/getting-started/installation.md"
_OVERVIEW_REL = "docs/getting-started/overview.md"


def _load_json_file(root_dir: Path, rel_path: str, violations: list[str]) -> dict | None:
    """Fail-closed JSON loader: records a violation and returns None on missing/invalid files."""
    path = root_dir / rel_path
    if not path.is_file():
        violations.append(f"{rel_path}: file missing — cannot verify model config sync")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        violations.append(f"{rel_path}: JSON parse error — {exc}")
        return None
    if not isinstance(data, dict):
        violations.append(f"{rel_path}: expected a JSON object at top level")
        return None
    return data


def _read_doc_file(root_dir: Path, rel_path: str, violations: list[str]) -> str | None:
    """Fail-closed doc reader: records a violation and returns None on missing files."""
    path = root_dir / rel_path
    if not path.is_file():
        violations.append(f"{rel_path}: file missing — cannot verify model doc sync")
        return None
    return path.read_text(encoding="utf-8")


def _doc_table_row_contains(doc_content: str, *backtick_tokens: str) -> bool:
    """True when some Markdown table row (line starting with '|') contains every
    backtick-wrapped token (e.g. `agent-10001` and `gemini/gemini-helium`)."""
    for line in doc_content.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        if all(f"`{token}`" in stripped for token in backtick_tokens):
            return True
    return False


def _check_model_config_and_doc_sync(root_dir: Path) -> list[str]:
    """Plan 307 Phase 1 (Complaint #5): fail-closed guard verifying that model assignments
    stay synchronized across config JSON files, their data/backups/ counterparts, and the
    canonical documentation tables. Returns a list of human-readable violation strings;
    an empty list means full sync."""
    violations: list[str] = []

    # --- 1. Backup JSON parity ---
    for settings_rel, backup_rel in _MODEL_SYNC_BACKUP_PAIRS:
        settings_data = _load_json_file(root_dir, settings_rel, violations)
        backup_data = _load_json_file(root_dir, backup_rel, violations)
        if settings_data is not None and backup_data is not None and settings_data != backup_data:
            violations.append(
                f"{settings_rel} and {backup_rel} differ — backup is stale "
                f"(re-run the manager's save to regenerate the backup)"
            )

    # Load the three settings files for the doc-sync checks below.
    agent_settings = _load_json_file(root_dir, "config/settings/agent_settings.json", violations)
    sys_agent_settings = _load_json_file(root_dir, "engine/settings/system_agent_settings.json", violations)
    sys_settings = _load_json_file(root_dir, "config/settings/system_settings.json", violations)

    personas_catalog = _read_doc_file(root_dir, _PERSONAS_CATALOG_REL, violations)
    arch_doc = _read_doc_file(root_dir, _ARCH_DOC_REL, violations)
    installation_doc = _read_doc_file(root_dir, _INSTALLATION_REL, violations)
    overview_doc = _read_doc_file(root_dir, _OVERVIEW_REL, violations)

    # --- 2. Debate agent roster doc sync ---
    if agent_settings is not None:
        agents = agent_settings.get("agents")
        if not isinstance(agents, dict) or not agents:
            violations.append("config/settings/agent_settings.json: missing or empty 'agents' object")
        else:
            for agent_id, cfg in agents.items():
                model = cfg.get("model") if isinstance(cfg, dict) else None
                if not isinstance(model, str) or not model:
                    violations.append(
                        f"config/settings/agent_settings.json: agent '{agent_id}' has no valid 'model'"
                    )
                    continue
                for doc_rel, doc_content in (
                    (_PERSONAS_CATALOG_REL, personas_catalog),
                    (_ARCH_DOC_REL, arch_doc),
                ):
                    if doc_content is None:
                        continue  # missing-file violation already recorded
                    if not _doc_table_row_contains(doc_content, agent_id, model):
                        violations.append(
                            f"{doc_rel}: no Markdown table row for `{agent_id}` listing model `{model}`"
                        )

    # --- 3. System/orchestrator defaults sync ---
    if sys_settings is not None and sys_agent_settings is not None:
        default_fast = sys_settings.get("default_fast_model")
        default_reasoning = sys_settings.get("default_reasoning_model")
        orchestrator = sys_agent_settings.get("orchestrator")
        if not isinstance(orchestrator, dict):
            violations.append("engine/settings/system_agent_settings.json: missing 'orchestrator' object")
            orchestrator = {}
        orch_fast = orchestrator.get("fast_model")
        orch_reasoning = orchestrator.get("reasoning_model")

        if default_fast != orch_fast:
            violations.append(
                f"default_fast_model mismatch: system_settings.json='{default_fast}' "
                f"vs system_agent_settings.json orchestrator.fast_model='{orch_fast}'"
            )
        if default_reasoning != orch_reasoning:
            violations.append(
                f"default_reasoning_model mismatch: system_settings.json='{default_reasoning}' "
                f"vs system_agent_settings.json orchestrator.reasoning_model='{orch_reasoning}'"
            )

        # installation.md table rows for default_fast_model / default_reasoning_model
        if installation_doc is not None:
            for key, expected in (
                ("default_fast_model", default_fast),
                ("default_reasoning_model", default_reasoning),
            ):
                if not isinstance(expected, str) or not expected:
                    violations.append(
                        f"config/settings/system_settings.json: '{key}' is missing or not a string"
                    )
                    continue
                row_found = False
                for line in installation_doc.splitlines():
                    stripped = line.strip()
                    if stripped.startswith("|") and f"`{key}`" in stripped and f'"{expected}"' in stripped:
                        row_found = True
                        break
                if not row_found:
                    violations.append(
                        f"{_INSTALLATION_REL}: no table row for `{key}` with value \"{expected}\""
                    )

        # orchestrator.fast_model must appear in personas-catalog.md and the architecture doc
        if isinstance(orch_fast, str) and orch_fast:
            for doc_rel, doc_content in (
                (_PERSONAS_CATALOG_REL, personas_catalog),
                (_ARCH_DOC_REL, arch_doc),
            ):
                if doc_content is not None and f"`{orch_fast}`" not in doc_content:
                    violations.append(
                        f"{doc_rel}: orchestrator.fast_model `{orch_fast}` not found in document"
                    )

        # InternalRevisor.model must appear in the architecture doc and overview.md
        system_agents = sys_agent_settings.get("system_agents")
        ir_model = None
        if isinstance(system_agents, dict):
            ir_entry = system_agents.get("InternalRevisor")
            if isinstance(ir_entry, dict):
                ir_model = ir_entry.get("model")
        if not isinstance(ir_model, str) or not ir_model:
            violations.append(
                "engine/settings/system_agent_settings.json: "
                "system_agents.InternalRevisor.model is missing or not a string"
            )
        else:
            for doc_rel, doc_content in (
                (_ARCH_DOC_REL, arch_doc),
                (_OVERVIEW_REL, overview_doc),
            ):
                if doc_content is not None and f"`{ir_model}`" not in doc_content:
                    violations.append(
                        f"{doc_rel}: InternalRevisor.model `{ir_model}` not found in document"
                    )

    return violations


def test_model_configs_backups_and_docs_synced():
    """Live repository: config JSON files, their data/backups/ counterparts, and the
    canonical documentation model tables must all be in sync (Plan 307 Phase 1, #5)."""
    root_dir = Path(__file__).resolve().parents[2]
    violations = _check_model_config_and_doc_sync(root_dir)
    assert violations == [], (
        "Model config drift detected between settings files, backups, and docs:\n"
        + "\n".join(violations)
    )


def _write_synthetic_model_repo(root: Path) -> None:
    """Builds a minimal synthetic repo with fully synced model configs, backups, and docs
    for exercising _check_model_config_and_doc_sync via pure dependency injection."""
    agent_settings = {
        "agents": {
            "agent-10001": {"model": "gemini/gemini-helium", "username": "Visionary"},
            "agent-10002": {"model": "anthropic/claude-opus-5-6", "username": "Innovator"},
        }
    }
    sys_agent_settings = {
        "system_agents": {
            "InternalRevisor": {"model": "anthropic/claude-haiku-5-5"},
        },
        "orchestrator": {
            "fast_model": "gemini/gemini-helium",
            "reasoning_model": "mistral/mistral-large-latest",
        },
    }
    sys_settings = {
        "default_fast_model": "gemini/gemini-helium",
        "default_reasoning_model": "mistral/mistral-large-latest",
    }

    (root / "config" / "settings").mkdir(parents=True, exist_ok=True)
    (root / "engine" / "settings").mkdir(parents=True, exist_ok=True)
    (root / "data" / "backups").mkdir(parents=True, exist_ok=True)

    for rel_path, data in (
        ("config/settings/agent_settings.json", agent_settings),
        ("data/backups/agent_settings_backup.json", agent_settings),
        ("engine/settings/system_agent_settings.json", sys_agent_settings),
        ("data/backups/system_agent_settings_backup.json", sys_agent_settings),
        ("config/settings/system_settings.json", sys_settings),
        ("data/backups/system_settings_backup.json", sys_settings),
    ):
        (root / rel_path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    personas_dir = root / "docs" / "agents-and-skills"
    personas_dir.mkdir(parents=True, exist_ok=True)
    (personas_dir / "personas-catalog.md").write_text(
        "# Personas Catalog\n\n"
        "| Agent ID | Display Name | Username Tag | Default LLM Model | Skills | Style |\n"
        "|---|---|---|---|---|---|\n"
        "| `agent-10001` | **Visionary** | `Visionary` | `gemini/gemini-helium` | None | Full |\n"
        "| `agent-10002` | **Innovator** | `Innovator` | `anthropic/claude-opus-5-6` | None | Full |\n"
        "\n"
        "### 1. The Orchestrator\n"
        "- **Models**: Configured with a fast model (`gemini/gemini-helium`) for routing "
        "and an advanced reasoning model (`mistral/mistral-large-latest`) for planning.\n",
        encoding="utf-8",
    )

    arch_dir = root / "docs" / "architecture"
    arch_dir.mkdir(parents=True, exist_ok=True)
    (arch_dir / "Izvor_System_Architecture_Comprehensive.md").write_text(
        "# Izvor Architecture\n\n"
        "| Agent ID | Username | Display Name | Default Model | Short | Skills |\n"
        "|---|---|---|---|---|---|\n"
        "| `agent-10001` | `Visionary` | Visionary | `gemini/gemini-helium` | No | *(None)* |\n"
        "| `agent-10002` | `Innovator` | Innovator | `anthropic/claude-opus-5-6` | No | *(None)* |\n"
        "\n"
        "3. **`InternalRevisor`** (*Internal Revisor*, `anthropic/claude-haiku-5-5`): "
        "Post-turn fact-checker.\n"
        "5. **Auxiliary NLP**: driven by `orchestrator.fast_model` (`gemini/gemini-helium`) "
        "and `orchestrator.reasoning_model` (`mistral/mistral-large-latest`).\n",
        encoding="utf-8",
    )

    gs_dir = root / "docs" / "getting-started"
    gs_dir.mkdir(parents=True, exist_ok=True)
    (gs_dir / "installation.md").write_text(
        "# Installation\n\n"
        "| Setting Key | Shipped Value | Description |\n"
        "|---|---|---|\n"
        "| `default_fast_model` | `\"gemini/gemini-helium\"` | Fast routing fallback. |\n"
        "| `default_reasoning_model` | `\"mistral/mistral-large-latest\"` | Reasoning fallback. |\n",
        encoding="utf-8",
    )
    (gs_dir / "overview.md").write_text(
        "# Overview\n\n"
        "- **Two-Stage `InternalRevisor`**: screens claims using a fast model "
        "(`anthropic/claude-haiku-5-5`) and confirms with a reasoning model "
        "(`mistral/mistral-large-latest`).\n",
        encoding="utf-8",
    )


def test_model_config_and_doc_sync_detects_drift(tmp_path):
    """Plan 307 Phase 1 (#5): positive (clean synthetic repo -> []) and negative (each drift
    scenario flagged fail-closed) checks for _check_model_config_and_doc_sync, using pure
    dependency injection via tmp_path (zero monkeypatch)."""
    # Positive: fully synced synthetic repo produces zero violations.
    _write_synthetic_model_repo(tmp_path)
    assert _check_model_config_and_doc_sync(tmp_path) == []

    # Negative 1: mutated backup JSON (agent_settings backup drifts from settings).
    _write_synthetic_model_repo(tmp_path)
    backup_path = tmp_path / "data" / "backups" / "agent_settings_backup.json"
    drifted = json.loads(backup_path.read_text(encoding="utf-8"))
    drifted["agents"]["agent-10001"]["model"] = "openai/gpt-6.1-terra"
    backup_path.write_text(json.dumps(drifted, indent=2), encoding="utf-8")
    violations = _check_model_config_and_doc_sync(tmp_path)
    assert any(
        "agent_settings.json" in v and "agent_settings_backup.json" in v and "differ" in v
        for v in violations
    ), violations

    # Negative 2: stale agent model in personas-catalog.md.
    _write_synthetic_model_repo(tmp_path)
    catalog = tmp_path / "docs" / "agents-and-skills" / "personas-catalog.md"
    catalog.write_text(
        catalog.read_text(encoding="utf-8").replace(
            "`agent-10001` | **Visionary** | `Visionary` | `gemini/gemini-helium`",
            "`agent-10001` | **Visionary** | `Visionary` | `openai/gpt-6.1-terra`",
        ),
        encoding="utf-8",
    )
    violations = _check_model_config_and_doc_sync(tmp_path)
    assert any(
        "personas-catalog.md" in v and "agent-10001" in v and "gemini/gemini-helium" in v
        for v in violations
    ), violations

    # Negative 3: stale agent model in Izvor_System_Architecture_Comprehensive.md.
    _write_synthetic_model_repo(tmp_path)
    arch = tmp_path / "docs" / "architecture" / "Izvor_System_Architecture_Comprehensive.md"
    arch.write_text(
        arch.read_text(encoding="utf-8").replace(
            "`agent-10002` | `Innovator` | Innovator | `anthropic/claude-opus-5-6`",
            "`agent-10002` | `Innovator` | Innovator | `openai/gpt-6.1-terra`",
        ),
        encoding="utf-8",
    )
    violations = _check_model_config_and_doc_sync(tmp_path)
    assert any(
        "Izvor_System_Architecture_Comprehensive.md" in v and "agent-10002" in v
        for v in violations
    ), violations

    # Negative 4: stale default_fast_model in installation.md.
    _write_synthetic_model_repo(tmp_path)
    installation = tmp_path / "docs" / "getting-started" / "installation.md"
    installation.write_text(
        installation.read_text(encoding="utf-8").replace(
            '`default_fast_model` | `"gemini/gemini-helium"`',
            '`default_fast_model` | `"openai/gpt-6.1-terra"`',
        ),
        encoding="utf-8",
    )
    violations = _check_model_config_and_doc_sync(tmp_path)
    assert any(
        "installation.md" in v and "default_fast_model" in v for v in violations
    ), violations

    # Negative 5: stale InternalRevisor model in overview.md.
    _write_synthetic_model_repo(tmp_path)
    overview = tmp_path / "docs" / "getting-started" / "overview.md"
    overview.write_text(
        overview.read_text(encoding="utf-8").replace(
            "(`anthropic/claude-haiku-5-5`)", "(`openai/gpt-6.1-terra`)"
        ),
        encoding="utf-8",
    )
    violations = _check_model_config_and_doc_sync(tmp_path)
    assert any(
        "overview.md" in v and "InternalRevisor" in v and "claude-haiku-5-5" in v
        for v in violations
    ), violations

    # Negative 6: system_settings.json default_fast_model drifts from orchestrator.fast_model.
    _write_synthetic_model_repo(tmp_path)
    sys_settings_path = tmp_path / "config" / "settings" / "system_settings.json"
    drifted_sys = json.loads(sys_settings_path.read_text(encoding="utf-8"))
    drifted_sys["default_fast_model"] = "openai/gpt-6.1-terra"
    sys_settings_path.write_text(json.dumps(drifted_sys, indent=2), encoding="utf-8")
    # Also sync the backup so only the orchestrator mismatch is flagged (not backup parity).
    (tmp_path / "data" / "backups" / "system_settings_backup.json").write_text(
        json.dumps(drifted_sys, indent=2), encoding="utf-8"
    )
    violations = _check_model_config_and_doc_sync(tmp_path)
    assert any(
        "default_fast_model" in v and "mismatch" in v for v in violations
    ), violations

    # Boundary: missing settings file fails closed.
    _write_synthetic_model_repo(tmp_path)
    (tmp_path / "config" / "settings" / "agent_settings.json").unlink()
    violations = _check_model_config_and_doc_sync(tmp_path)
    assert any(
        "agent_settings.json" in v and "missing" in v for v in violations
    ), violations



