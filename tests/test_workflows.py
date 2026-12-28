import ast
import json
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
import yaml
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

pytestmark = pytest.mark.tooling

_PINNED_REF = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")


def _is_local_workflow(ref: str) -> bool:
    """Same-repo reusable workflows resolve to the calling commit, so they cannot be pinned."""
    return ref.startswith("./")


def _uses_refs(node: Node) -> Iterator[tuple[int, str]]:
    if isinstance(node, MappingNode):
        for key, value in node.value:
            if isinstance(key, ScalarNode) and key.value == "uses":
                ref = value.value if isinstance(value, ScalarNode) else ""
                yield value.start_mark.line + 1, ref
            yield from _uses_refs(value)
    elif isinstance(node, SequenceNode):
        for value in node.value:
            yield from _uses_refs(value)


def _unpinned_uses(path: Path) -> list[tuple[int, str]]:
    root = yaml.compose(path.read_text())
    if root is None:
        return []
    return [
        (line_no, ref)
        for line_no, ref in _uses_refs(root)
        if not _is_local_workflow(ref) and _PINNED_REF.fullmatch(ref) is None
    ]


def test_workflow_actions_are_commit_pinned() -> None:
    bad = []
    workflow_dir = Path(".github/workflows")
    paths = [*workflow_dir.glob("*.yml"), *workflow_dir.glob("*.yaml")]
    for path in paths:
        for line_no, ref in _unpinned_uses(path):
            bad.append(f"{path}:{line_no}: uses: {ref}")
    assert not bad, "\n".join(bad)


def test_workflow_guard_catches_flow_mapping(tmp_path: Path) -> None:
    workflow = tmp_path / "flow.yaml"
    workflow.write_text("jobs:\n  test:\n    steps:\n      - {uses: actions/checkout@v4}\n")
    assert _unpinned_uses(workflow) == [(4, "actions/checkout@v4")]


def test_local_reusable_workflow_is_exempt_but_third_party_still_guarded(tmp_path: Path) -> None:
    """The local-ref exemption must not become a hole for unpinned third-party actions."""
    workflow = tmp_path / "call.yaml"
    workflow.write_text(
        "jobs:\n"
        "  gate:\n"
        "    uses: ./.github/workflows/ci.yml\n"
        "  smuggled:\n"
        "    steps:\n"
        "      - uses: evil/action@main\n"
    )
    assert [ref for _line_no, ref in _unpinned_uses(workflow)] == ["evil/action@main"]


def test_remote_reusable_workflow_still_requires_a_pin(tmp_path: Path) -> None:
    workflow = tmp_path / "remote.yaml"
    workflow.write_text("jobs:\n  gate:\n    uses: other/repo/.github/workflows/ci.yml@v1\n")
    assert [ref for _line_no, ref in _unpinned_uses(workflow)] == [
        "other/repo/.github/workflows/ci.yml@v1"
    ]


def test_selection_miss_shell_closes_python_heredoc_before_shell_commands() -> None:
    workflow = yaml.safe_load(Path(".github/workflows/ci.yml").read_text())
    job = workflow["jobs"]["selection-misses"]
    run = next(
        step["run"]
        for step in job["steps"]
        if step.get("name") == "Merge predictions and report misses"
    )

    python_heredoc = re.search(r"(?m)^python\s+-\s+<<['\"]PY['\"]\s*$", run)
    if python_heredoc is not None:
        assert "\nPY\n" in run[python_heredoc.end() :]
        assert run.index("\nPY\n") < run.index("shopt -s globstar")


def test_miss_workflow_merges_shard_metadata_before_reporting() -> None:
    workflow = yaml.safe_load(Path(".github/workflows/ci.yml").read_text())
    job = workflow["jobs"]["selection-misses"]
    run = next(
        step["run"]
        for step in job["steps"]
        if step.get("name") == "Merge predictions and report misses"
    )

    assert "scripts/selection_map.py merge" in run
    assert "--expected-shards" in run
    assert "junit-metadata.json" in run


def test_miss_report_uses_one_writer_and_preserves_metadata_in_summary() -> None:
    workflow = yaml.safe_load(Path(".github/workflows/ci.yml").read_text())
    job = workflow["jobs"]["selection-misses"]
    run = next(
        step["run"]
        for step in job["steps"]
        if step.get("name") == "Merge predictions and report misses"
    )

    assert "tee selection-misses.txt" not in run
    assert 'cat selection-misses.txt >> "$GITHUB_STEP_SUMMARY"' in run


def _refresh_selection_map_job() -> dict:
    return yaml.safe_load(Path(".github/workflows/nightly.yml").read_text())["jobs"][
        "refresh-selection-map"
    ]


def _selection_map_pr_script(job: dict) -> str:
    return next(
        step["run"]
        for step in job["steps"]
        if step.get("name") == "Open or update selection-map PR"
    )


def test_nightly_selection_map_updates_bot_branch_with_lease() -> None:
    job = _refresh_selection_map_job()
    run = _selection_map_pr_script(job)

    assert "git fetch --prune origin" in run
    assert "--force-with-lease=refs/heads/bot/selection-map:" in run
    assert "gh pr edit bot/selection-map" in run
    # A map built on another ref names a base that a squash merge drops, so it arrives stale.
    assert "github.ref == 'refs/heads/main'" in job["if"]
    assert "needs.record-durations.result == 'success'" in job["if"]


_ACTIONS_MAY_NOT_OPEN_PRS = (
    "pull request create failed: GraphQL: GitHub Actions is not permitted to create or approve"
    " pull requests (createPullRequest)"
)


def _outside_this_repository() -> dict[str, str]:
    """The caller's environment without variables that would point git at this repository."""
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


def _scratch_git(repository: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git",
            "-c",
            f"core.hooksPath={os.devnull}",
            "-c",
            "commit.gpgSign=false",
            "-c",
            "user.name=CI Test",
            "-c",
            "user.email=ci@example.invalid",
            *args,
        ],
        cwd=repository,
        env=_outside_this_repository(),
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    ).stdout.strip()


@pytest.fixture
def nightly_checkout(tmp_path: Path) -> Path:
    """A checkout of ``main`` whose remote records a selection map and has no bot branch."""
    checkout = tmp_path / "checkout"
    _scratch_git(tmp_path, "init", "-q", "--bare", "remote.git")
    _scratch_git(tmp_path, "init", "-q", "-b", "main", str(checkout))
    (checkout / "tests").mkdir()
    (checkout / "tests" / "selection_map.json").write_text(
        '{"tests/test_a.py": ["increment/a.py"]}\n'
    )
    _scratch_git(checkout, "add", ".")
    _scratch_git(checkout, "commit", "-qm", "Record selection map")
    _scratch_git(checkout, "remote", "add", "origin", str(tmp_path / "remote.git"))
    _scratch_git(checkout, "push", "-q", "origin", "HEAD:refs/heads/main")
    return checkout


def _run_selection_map_pr_step(
    checkout: Path, create_error: str
) -> tuple[subprocess.CompletedProcess[str], str]:
    """Run the step where no PR exists yet and ``gh pr create`` fails with *create_error*; return the step summary too."""
    stub = checkout.parent / "bin"
    stub.mkdir()
    gh = stub / "gh"
    gh.write_text(
        "#!/bin/sh\n"
        'case "$1 $2" in\n'
        '  "pr view") exit 1 ;;\n'
        f'  "pr create") echo {shlex.quote(create_error)} >&2; exit 1 ;;\n'
        "esac\n"
    )
    gh.chmod(0o755)
    script = checkout.parent / "step.sh"
    script.write_text(_selection_map_pr_script(_refresh_selection_map_job()))
    summary = checkout.parent / "summary.md"
    result = subprocess.run(
        ["bash", "-eo", "pipefail", str(script)],
        cwd=checkout,
        env=_outside_this_repository()
        | {
            # The step's own commit and push take the scratch settings that ``git -c`` gives above.
            "GIT_CONFIG_COUNT": "2",
            "GIT_CONFIG_KEY_0": "core.hooksPath",
            "GIT_CONFIG_VALUE_0": os.devnull,
            "GIT_CONFIG_KEY_1": "commit.gpgSign",
            "GIT_CONFIG_VALUE_1": "false",
            "PATH": f"{stub}{os.pathsep}{os.environ['PATH']}",
            "GITHUB_SERVER_URL": "https://github.example",
            "GITHUB_REPOSITORY": "owner/increment",
            "GITHUB_STEP_SUMMARY": str(summary),
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    return result, summary.read_text() if summary.exists() else ""


def _remote_bot_branch(checkout: Path) -> str:
    return _scratch_git(checkout, "ls-remote", "origin", "refs/heads/bot/selection-map").partition(
        "\t"
    )[0]


@pytest.mark.integration
def test_selection_map_pr_refused_to_actions_leaves_pushed_branch_and_compare_link(
    nightly_checkout: Path,
) -> None:
    """The map is advisory: a repository that bars Actions from opening PRs still gets the branch and a link."""
    refreshed = '{"tests/test_b.py": ["increment/b.py"]}\n'
    (nightly_checkout / "tests" / "selection_map.json").write_text(refreshed)

    result, summary = _run_selection_map_pr_step(nightly_checkout, _ACTIONS_MAY_NOT_OPEN_PRS)

    assert result.returncode == 0, result.stdout + result.stderr
    pushed = _remote_bot_branch(nightly_checkout)
    assert pushed == _scratch_git(nightly_checkout, "rev-parse", "HEAD")
    assert (
        _scratch_git(nightly_checkout, "show", f"{pushed}:tests/selection_map.json")
        == refreshed.strip()
    )
    compare = "https://github.example/owner/increment/compare/main...bot/selection-map"
    warnings = [line for line in result.stdout.splitlines() if line.startswith("::warning::")]
    assert len(warnings) == 1, result.stdout
    assert compare in warnings[0]
    assert "bot/selection-map" in warnings[0].replace(compare, "")
    assert compare in summary


@pytest.mark.integration
def test_selection_map_pr_failing_for_another_reason_fails_the_step(nightly_checkout: Path) -> None:
    (nightly_checkout / "tests" / "selection_map.json").write_text(
        '{"tests/test_b.py": ["increment/b.py"]}\n'
    )

    result, _ = _run_selection_map_pr_step(
        nightly_checkout, "HTTP 502: Bad Gateway (https://api.github.com/graphql)"
    )

    assert result.returncode != 0, result.stdout + result.stderr


@pytest.mark.integration
def test_unchanged_selection_map_pushes_nothing(nightly_checkout: Path) -> None:
    result, _ = _run_selection_map_pr_step(nightly_checkout, _ACTIONS_MAY_NOT_OPEN_PRS)

    assert result.returncode == 0, result.stdout + result.stderr
    assert _remote_bot_branch(nightly_checkout) == ""


def test_nightly_refresh_jobs_do_not_wait_for_the_full_suite() -> None:
    jobs = yaml.safe_load(Path(".github/workflows/nightly.yml").read_text())["jobs"]
    assert "needs" not in jobs["record-durations"]
    for name in ("refresh-selection-map", "record-durations"):
        job = jobs[name]
        needs = job.get("needs", [])
        if isinstance(needs, str):
            needs = [needs]
        assert "test-all" not in needs, name
        assert "needs.test-all" not in job.get("if", ""), name


def test_dispatch_without_base_reports_incomplete_evidence_advisory() -> None:
    workflow = yaml.safe_load(Path(".github/workflows/ci.yml").read_text())
    report_job = workflow["jobs"]["selection-misses"]
    prediction = next(
        step for step in report_job["steps"] if step.get("name") == "Predict selected files"
    )

    assert prediction["continue-on-error"] is True
    assert "incomplete evidence: no base" in prediction["run"]
    assert 'if [ -z "$BASE" ]' in prediction["run"]

    assert report_job["continue-on-error"] is True
    report = next(
        step
        for step in report_job["steps"]
        if step.get("name") == "Merge predictions and report misses"
    )
    assert "incomplete evidence: no base" in report["run"]


@pytest.mark.integration
def test_backend_absence_keeps_process_and_socket_guards_active() -> None:
    script = """
import multiprocessing
import socket
import subprocess
import sys
from _pytest.outcomes import Failed
import pytest
sys.modules["duckdb"] = None
sys.modules["ibis"] = None
from tests import _unit_boundary as boundary
from tests._duckdb_resources import bound_duckdb_resources
bound_duckdb_resources()
boundary.install_guards()
boundary._current_unit_nodeid = "test_network_boundary"
operations = (
    ("socket", lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect(("127.0.0.1", 9))),
    ("subprocess", lambda: subprocess.Popen([sys.executable, "-c", "pass"])),
    ("process", lambda: multiprocessing.Process(target=lambda: None).start()),
)
for name, operation in operations:
    try:
        operation()
    except Failed:
        continue
    raise AssertionError(f"{name} guard allowed the operation")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_core_install_job_runs_listed_modules_without_warehouse_packages() -> None:
    workflow = yaml.safe_load(Path(".github/workflows/ci.yml").read_text())
    job = workflow["jobs"]["core-install"]
    assert job["name"] == "core-install (${{ matrix.python-version }})"
    assert job["env"]["UV_NO_SYNC"] == "1"
    commands = "\n".join(step.get("run", "") for step in job["steps"])
    assert (
        "uv sync --python ${{ matrix.python-version }} --no-default-groups --group core-test"
        in commands
    )
    assert any(step.get("name") == "Run README dataframe quickstart" for step in job["steps"])
    assert "README.md" in commands
    assert "exec(compile" in commands
    assert any(step.get("name") == "Verify warehouse packages are absent" for step in job["steps"])
    assert "--collect-only -q $(cat tests/core_modules.txt)" in commands
    assert '-m "not slow" $(cat tests/core_modules.txt)' in commands
    core_test_run = next(step for step in job["steps"] if step.get("name") == "Run core tests")
    assert "--cpu-report cpu.json" in core_test_run["run"]
    cpu_upload = next(step for step in job["steps"] if step.get("name") == "Retain core CPU usage")
    assert cpu_upload["if"] == "always()"
    assert cpu_upload["continue-on-error"] is True
    assert (
        cpu_upload["with"]["name"]
        == "cpu-core-${{ matrix.python-version }}-${{ job.check_run_id }}"
    )
    assert cpu_upload["with"]["path"] == "cpu.json"
    ci_gate = workflow["jobs"]["ci-ok"]
    assert "core-install" in ci_gate["needs"]
    gate_env = next(
        step["env"]
        for step in ci_gate["steps"]
        if step.get("name") == "Check required jobs and gate decisions"
    )
    assert gate_env["CORE_INSTALL_RESULT"] == "${{ needs.core-install.result }}"


def test_weekly_floor_parts_cover_each_interpreter_with_distinct_reports() -> None:
    job = yaml.safe_load(Path(".github/workflows/weekly.yml").read_text())["jobs"]["test-all-floor"]
    matrix = job["strategy"]["matrix"]
    assert matrix["python-version"] == ["3.12", "3.13", "3.14"]
    assert matrix["group"] == [1, 2, 3]
    assert job["timeout-minutes"] == 90
    assert "part ${{ matrix.group }}/3)" in job["name"]
    commands = "\n".join(step.get("run", "") for step in job["steps"])
    assert "jq -s add .github/fast-test-durations.json .github/slow-test-durations.json" in commands
    assert "--splits 3 --group ${{ matrix.group }}" in commands
    assert (
        "--splitting-algorithm least_duration --durations-path floor-test-durations.json"
        in commands
    )
    assert job["env"]["INCREMENT_FLOOR_PART"] == "${{ matrix.group }}"
    upload = next(
        step for step in job["steps"] if step.get("name") == "Retain floor-suite JUnit report"
    )
    assert "-part-${{ matrix.group }}-" in upload["with"]["name"]
    assert upload["if"] == "always()"


def test_weekly_full_floor_runs_full_parity_matrix() -> None:
    markers, _ = _noxfile()
    job = yaml.safe_load(Path(".github/workflows/weekly.yml").read_text())["jobs"]["test-all-floor"]
    # The floor run selects the exhaustive grids, which generate every parity cell only in the
    # full matrix scope.
    assert any(_selects(markers[tier], "slow", "exhaustive") for tier in _job_test_tiers(job))
    assert job["env"]["INCREMENT_PARITY_MATRIX"] == "full"


def test_pull_requests_run_the_full_fast_tier_on_one_python() -> None:
    workflow = yaml.safe_load(Path(".github/workflows/ci.yml").read_text())
    jobs = workflow["jobs"]
    fast_job = jobs["test"]
    matrix_expression = fast_job["strategy"]["matrix"]["include"]
    matrix_literals = re.findall(r"'(\[\{.*?\}\])'", matrix_expression)
    pull_request_matrix, push_matrix = map(json.loads, matrix_literals)

    assert [
        (entry["python-version"], entry["group"], entry["splits"]) for entry in pull_request_matrix
    ] == [("3.12", group, 3) for group in (1, 2, 3)]
    assert {
        (entry["python-version"], entry["group"], entry["splits"]) for entry in push_matrix
    } == {(python, group, 3) for python in ("3.12", "3.13", "3.14") for group in (1, 2, 3)}
    fast_tests = next(step for step in fast_job["steps"] if step.get("id") == "fast-tests")
    assert "matrix.python-version" in fast_tests["run"]
    assert "test-reduction-approved" in fast_tests["run"]
    report_step = next(
        step
        for step in jobs["selection-misses"]["steps"]
        if step.get("name") == "Merge predictions and report misses"
    )
    assert report_step["env"]["EXPECTED_SHARDS"] == (
        "${{ github.event_name == 'pull_request' && '3.12-1,3.12-2,3.12-3' || "
        "'3.12-1,3.12-2,3.12-3,3.13-1,3.13-2,3.13-3,3.14-1,3.14-2,3.14-3' }}"
    )

    assert not any(step.get("name") == "Predict selected files" for step in fast_job["steps"])
    selection_job = jobs["selection-misses"]
    prediction = next(
        step for step in selection_job["steps"] if step.get("name") == "Predict selected files"
    )
    assert prediction["env"]["AFFECTED_SHARD_ID"] == "all"
    assert "--co" in prediction["run"]
    assert "--splits" not in prediction["run"]
    assert "--group" not in prediction["run"]
    prediction_artifact = next(
        step for step in selection_job["steps"] if step.get("name") == "Retain selection prediction"
    )
    assert prediction_artifact["with"]["name"].startswith("affected-report-all-")

    newest = jobs["unit-newest"]
    assert newest["name"] == "unit (3.14)"
    setup_uv = next(
        step for step in newest["steps"] if step.get("uses", "").startswith("astral-sh/setup-uv@")
    )
    assert setup_uv["with"]["python-version"] == "3.14"
    assert any("make test-unit" in step.get("run", "") for step in newest["steps"])

    gate = jobs["ci-ok"]
    assert "unit-newest" in gate["needs"]
    duration_job = jobs["duration-ratchet"]
    assert duration_job["needs"] == ["test", "slow", "exhaustive"]
    duration_report = next(
        step
        for step in duration_job["steps"]
        if step.get("name") == "Report aggregate per-layer duration ratchet"
    )
    assert 'tee -a "$GITHUB_STEP_SUMMARY"' in duration_report["run"]
    assert "continue-on-error" not in duration_report
    assert "duration-ratchet" in gate["needs"]
    assert duration_report.get("shell") == "bash"
    assert "3.12-1,3.12-2,3.12-3,slow-1" in duration_report["env"]["EXPECTED_DURATION_SHARDS"]
    assert "3.13-1,3.13-2,3.13-3,3.14-1" in duration_report["env"]["EXPECTED_DURATION_SHARDS"]
    from scripts.duration_report import DURATION_ARTIFACT_PREFIXES

    downloads = [
        step["with"]
        for step in duration_job["steps"]
        if step.get("uses", "").startswith("actions/download-artifact@")
    ]
    assert {download["pattern"] for download in downloads} == {
        f"{prefix}*" for prefix in DURATION_ARTIFACT_PREFIXES
    }
    assert {download["path"] for download in downloads} == {"duration-artifacts"}
    slow_job = jobs["slow"]
    slow_tests = next(step for step in slow_job["steps"] if step.get("id") == "slow-tests")
    assert slow_tests["env"]["INCREMENT_COLLECT_SHARD_ID"] == "slow-${{ matrix.group }}"
    slow_artifact = next(
        step for step in slow_job["steps"] if step.get("name") == "Retain slow JUnit report"
    )
    assert {"junit.xml", "junit-collection.json", "junit-metadata.json"} == set(
        slow_artifact["with"]["path"].splitlines()
    )
    gate_step = next(
        step
        for step in gate["steps"]
        if step.get("name") == "Check required jobs and gate decisions"
    )
    assert "${{ needs.duration-ratchet.result }}" in gate_step["run"]
    assert gate_step["env"]["UNIT_NEWEST_REQUIRED"] == "${{ github.event_name == 'pull_request' }}"
    assert gate_step["env"]["UNIT_NEWEST_RESULT"] == "${{ needs.unit-newest.result }}"
    run = gate_step["run"]
    assert 'check_conditional_job "$UNIT_NEWEST_REQUIRED" "$UNIT_NEWEST_RESULT" unit-newest' in run


def _selects(expression: str, *marks: str) -> bool:
    """Whether a pytest ``-m`` expression selects an item carrying exactly *marks*."""
    from _pytest.mark import MarkMatcher
    from _pytest.mark.expression import Expression

    matcher = MarkMatcher.from_markers(getattr(pytest.mark, mark).mark for mark in marks)
    return Expression.compile(expression).evaluate(matcher)


def _noxfile() -> tuple[dict[str, str], dict[str, str]]:
    """Tier markers and session sources, read without importing ``nox``.

    The core-install job runs this module without development tools.
    """
    source = Path("noxfile.py").read_text()
    tree = ast.parse(source)
    markers = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "TIER_MARKERS" for t in node.targets)
    )
    functions = {
        node.name: ast.get_source_segment(source, node) or ""
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }
    return markers, functions


def test_nightly_and_main_select_exhaustive() -> None:
    markers, functions = _noxfile()
    full_tier = markers["all-except-scientific"]
    assert _selects(full_tier, "slow", "exhaustive")
    assert _selects(full_tier, "integration", "slow", "exhaustive")
    assert '"all-except-scientific"' in functions["tests_full"]
    nightly = yaml.safe_load(Path(".github/workflows/nightly.yml").read_text())
    full_suite = nightly["jobs"]["test-all"]
    assert full_suite["if"] == "github.event_name != 'pull_request'"
    assert any('nox -s "tests_full-' in step.get("run", "") for step in full_suite["steps"])

    ci = yaml.safe_load(Path(".github/workflows/ci.yml").read_text())
    # PyYAML reads the `on:` key as a boolean.
    assert ci[True]["push"] == {"branches": ["main"]}
    changes = ci["jobs"]["changes"]
    assert changes["outputs"]["exhaustive_required"] == "${{ steps.exhaustive.outputs.required }}"
    selector = next(step for step in changes["steps"] if step.get("id") == "exhaustive")
    assert "scripts/certification_ci_changes.py --gate exhaustive" in selector["run"]
    assert selector["env"]["EVENT"] == "${{ github.event_name }}"
    job = ci["jobs"]["exhaustive"]
    assert job["if"] == "${{ needs.changes.outputs.exhaustive_required == 'true' }}"
    groups = job["strategy"]["matrix"]["group"]
    assert groups == list(range(1, len(groups) + 1))
    run = "\n".join(step.get("run", "") for step in job["steps"])
    assert run.count("make test-exhaustive ") == 1
    assert f"--splits {len(groups)} --group ${{{{ matrix.group }}}}" in run
    exhaustive = markers["exhaustive"]
    assert _selects(exhaustive, "slow", "exhaustive")
    assert _selects(exhaustive, "integration", "slow", "exhaustive")
    assert not _selects(exhaustive, "slow")
    assert not _selects(exhaustive, "slow", "exhaustive", "numerical_certification")
    # Every route that runs the exhaustive tier generates the full matrix scope.
    assert nightly["env"]["INCREMENT_PARITY_MATRIX"] == "full"
    weekly = yaml.safe_load(Path(".github/workflows/weekly.yml").read_text())["jobs"]
    assert weekly["parity-matrix-10x"]["env"]["INCREMENT_PARITY_MATRIX"] == "full"
    makefile = Path("Makefile").read_text()
    for target in ("test-exhaustive", "test-all"):
        recipe = re.search(rf"(?m)^{target}:\n\t(.*)$", makefile)
        assert recipe is not None, target
        assert recipe.group(1).startswith("INCREMENT_PARITY_MATRIX=full "), target
    for target in ("check", "ci-local"):
        prerequisites = re.search(rf"(?m)^{target}:(.*)$", makefile)
        assert prerequisites is not None, target
        assert "test-exhaustive" in prerequisites.group(1).split(), target


def test_pr_slow_job_excludes_exhaustive_unless_required() -> None:
    markers, _ = _noxfile()

    jobs = yaml.safe_load(Path(".github/workflows/ci.yml").read_text())["jobs"]
    slow_job = jobs["slow"]
    step = next(step for step in slow_job["steps"] if step.get("name") == "Run slow tests")
    assert step["run"].startswith("make test-slow ")
    slow = markers["slow"]
    assert json.loads(step["env"]["INCREMENT_COLLECT_TIERS"]) == {"slow": slow}
    assert _selects(slow, "slow")
    assert _selects(slow, "integration", "slow")
    assert not _selects(slow, "slow", "exhaustive")
    assert not _selects(slow, "integration", "slow", "exhaustive")

    job = jobs["exhaustive"]
    assert job["needs"] == ["changes"]
    assert job["if"] == "${{ needs.changes.outputs.exhaustive_required == 'true' }}"
    gate = jobs["ci-ok"]
    assert "exhaustive" in gate["needs"]
    gate_step = next(
        step
        for step in gate["steps"]
        if step.get("name") == "Check required jobs and gate decisions"
    )
    assert gate_step["env"]["EXHAUSTIVE_REQUIRED"] == (
        "${{ needs.changes.outputs.exhaustive_required }}"
    )
    assert gate_step["env"]["EXHAUSTIVE_RESULT"] == "${{ needs.exhaustive.result }}"
    assert (
        'check_conditional_job "$EXHAUSTIVE_REQUIRED" "$EXHAUSTIVE_RESULT" exhaustive'
        in gate_step["run"]
    )


def _expected_duration_shards(event: str, exhaustive_result: str) -> set[str]:
    """Shards the duration ratchet expects for one event and exhaustive gate result."""
    job = yaml.safe_load(Path(".github/workflows/ci.yml").read_text())["jobs"]["duration-ratchet"]
    step = next(
        step
        for step in job["steps"]
        if step.get("name") == "Report aggregate per-layer duration ratchet"
    )
    scope = {
        "github": SimpleNamespace(event_name=event),
        "needs": SimpleNamespace(exhaustive=SimpleNamespace(result=exhaustive_result)),
    }
    environment = {}
    for name, value in step["env"].items():
        expression = value.strip().removeprefix("${{").removesuffix("}}")
        expression = expression.replace("&&", " and ").replace("||", " or ")
        environment[name] = eval(expression, {"__builtins__": {}}, scope)
    arguments = shlex.split(step["run"].split("|", 1)[0])
    shards = arguments[arguments.index("--expected-shards") + 1]
    return set(re.sub(r"\$(\w+)", lambda match: environment[match.group(1)], shards).split(","))


def test_exhaustive_shards_are_slow_duration_evidence_when_the_gate_runs() -> None:
    from scripts.duration_report import DURATION_ARTIFACT_PREFIXES

    markers, _ = _noxfile()
    job = yaml.safe_load(Path(".github/workflows/ci.yml").read_text())["jobs"]["exhaustive"]
    assert "-p scripts.collect_items_plugin" in job["env"]["PYTEST_ADDOPTS"]
    assert job["env"]["INCREMENT_COLLECT_OUTPUT"] == "junit-collection.json"
    # The exhaustive tier has no budget of its own; its items count against the slow budget.
    assert json.loads(job["env"]["INCREMENT_COLLECT_TIERS"]) == {"slow": markers["exhaustive"]}
    assert job["env"]["INCREMENT_COLLECT_SHARD_ID"] == "exhaustive-${{ matrix.group }}"
    upload = next(
        step for step in job["steps"] if step.get("name") == "Retain exhaustive JUnit report"
    )
    assert upload["with"]["name"].startswith(DURATION_ARTIFACT_PREFIXES)
    assert {"junit.xml", "junit-collection.json"} == set(upload["with"]["path"].splitlines())

    shards = {f"exhaustive-{group}" for group in job["strategy"]["matrix"]["group"]}
    for event in ("pull_request", "push"):
        without_gate = _expected_duration_shards(event, "skipped")
        assert not shards & without_gate
        for result in ("success", "failure", "cancelled"):
            assert _expected_duration_shards(event, result) == without_gate | shards


def _slow_tier_runs(condition: str, event: str, required: str, labels: tuple[str, ...]) -> bool:
    """Evaluate the slow job's ``if`` for one event, selector decision and label set."""
    expression = condition.strip().removeprefix("${{").removesuffix("}}")
    expression = re.sub(
        r"contains\(github\.event\.pull_request\.labels\.\*\.name, '([\w-]+)'\)",
        lambda match: str(match.group(1) in labels),
        expression,
    )
    expression = expression.replace("&&", " and ").replace("||", " or ")
    outputs = SimpleNamespace(slow_required=required)
    scope = {
        "github": SimpleNamespace(event_name=event),
        "needs": SimpleNamespace(changes=SimpleNamespace(outputs=outputs)),
    }
    return eval(expression, {"__builtins__": {}}, scope)


def test_pull_request_slow_tier_runs_once_labeled_ready_when_the_change_needs_it() -> None:
    jobs = yaml.safe_load(Path(".github/workflows/ci.yml").read_text())["jobs"]
    selector = next(step for step in jobs["changes"]["steps"] if step.get("id") == "slow")
    assert "scripts.slow_required" in selector["run"]
    assert jobs["changes"]["outputs"]["slow_required"] == "${{ steps.slow.outputs.required }}"
    condition = jobs["slow"]["if"]
    ready = ("ready-to-merge",)

    assert _slow_tier_runs(condition, "pull_request", "true", ready)
    assert not _slow_tier_runs(condition, "pull_request", "true", ())
    assert not _slow_tier_runs(condition, "pull_request", "false", ready)
    for event in ("push", "workflow_dispatch"):
        assert _slow_tier_runs(condition, event, "true", ()), event


def _ci_ok(*, skipped: tuple[str, ...] = (), **given: str) -> subprocess.CompletedProcess[str]:
    """Run the gate's script where every job not named passed or was not selected."""
    gate = next(
        step
        for step in yaml.safe_load(Path(".github/workflows/ci.yml").read_text())["jobs"]["ci-ok"][
            "steps"
        ]
        if step.get("name") == "Check required jobs and gate decisions"
    )
    script = re.sub(
        r"\$\{\{ needs\.([\w-]+)\.result \}\}",
        lambda need: "skipped" if need[1] in skipped else "success",
        gate["run"],
    )
    passing = {name: "skipped" if name.endswith("_RESULT") else "false" for name in gate["env"]}
    passing["CORE_INSTALL_RESULT"] = "success"
    return subprocess.run(
        ["bash", "-c", script],
        env=os.environ | passing | given,
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.integration
def test_ci_ok_fails_a_required_slow_tier_that_did_not_run() -> None:
    def ci_ok(required: str, result: str, ready: str) -> subprocess.CompletedProcess[str]:
        return _ci_ok(SLOW_REQUIRED=required, SLOW_RESULT=result, READY_TO_MERGE=ready)

    unlabeled = ci_ok("true", "skipped", "false")
    assert unlabeled.returncode != 0
    assert "ready-to-merge" in unlabeled.stdout
    assert ci_ok("true", "failure", "true").returncode != 0
    assert ci_ok("true", "success", "true").returncode == 0
    assert ci_ok("false", "skipped", "false").returncode == 0


@pytest.mark.integration
@pytest.mark.parametrize("only", [True, False])
@pytest.mark.parametrize("job", ["PILOT_RESULT", "PILOT_POSTGRES_RESULT"])
def test_ci_ok_needs_both_jobs_of_the_rebuilt_package_when_it_changed(job: str, only: bool) -> None:
    """Also where nothing else changed, and every job of today's package was skipped."""
    given = {
        "PILOT_REQUIRED": "true",
        "PILOT_RESULT": "success",
        "PILOT_POSTGRES_RESULT": "success",
    }
    skipped = ()
    if only:
        given |= {"PILOT_ONLY": "true", "CORE_INSTALL_RESULT": "skipped"}
        skipped = ("test", "duration-ratchet", "build")
    assert _ci_ok(skipped=skipped, **given).returncode == 0
    for result in ("failure", "cancelled", "skipped"):
        assert _ci_ok(skipped=skipped, **given | {job: result}).returncode != 0, result


@pytest.mark.integration
@pytest.mark.parametrize(
    ("comparisons", "changed", "required", "only"),
    [
        (True, "increment/a.py", "true", "false"),
        (False, "increment/a.py", "false", "false"),
        (True, "docs/a.md", "false", "false"),
        (True, "pilot/incr/a.py", "true", "true"),
        (False, "pilot/incr/a.py", "true", "true"),
    ],
)
def test_a_change_to_todays_package_runs_the_comparisons_where_they_are(
    comparisons: bool, changed: str, required: str, only: str, tmp_path: Path
) -> None:
    """The comparisons with `increment/` are on one branch; elsewhere it cannot fail the pilot."""
    step = next(
        step
        for step in yaml.safe_load(Path(".github/workflows/ci.yml").read_text())["jobs"]["changes"][
            "steps"
        ]
        if step.get("id") == "pilot"
    )

    def commit(path: str, text: str) -> str:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
        _scratch_git(tmp_path, "add", ".")
        _scratch_git(tmp_path, "commit", "-qm", "Change")
        return _scratch_git(tmp_path, "rev-parse", "HEAD")

    _scratch_git(tmp_path, "init", "-q")
    base = commit("README.md", "")
    if comparisons:
        base = commit("pilot/tests/test_plain_reference.py", "")
    head = commit(changed, "x = 1\n")
    output = tmp_path / "output"
    subprocess.run(
        ["bash", "-eo", "pipefail", "-c", step["run"]],
        cwd=tmp_path,
        env=_outside_this_repository()
        | {"EVENT": "pull_request", "BASE": base, "HEAD": head, "GITHUB_OUTPUT": str(output)},
        check=True,
        timeout=30,
    )
    assert output.read_text().split() == [f"required={required}", f"only={only}"]


def test_the_rebuilt_package_reads_the_postgresql_that_its_job_starts() -> None:
    job = yaml.safe_load(Path(".github/workflows/ci.yml").read_text())["jobs"]["pilot-postgres"]
    (step,) = (s for s in job["steps"] if "make test-pilot-postgres" in s.get("run", ""))
    server = job["services"]["postgres"]
    url = urlsplit(step["env"]["INCR_TEST_POSTGRES"])

    assert (url.username, url.password) == ("postgres", server["env"]["POSTGRES_PASSWORD"])
    assert (url.hostname, url.path) == ("localhost", f"/{server['env']['POSTGRES_DB']}")
    assert f"{url.port}:5432" in server["ports"]


@pytest.mark.integration
def test_the_postgresql_run_is_refused_without_a_server() -> None:
    """Without one the same files would pass on DuckDB, and nothing would say so."""
    ran = subprocess.run(
        ["make", "test-pilot-postgres"],
        env={k: v for k, v in os.environ.items() if k != "INCR_TEST_POSTGRES"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert ran.returncode != 0
    assert "usage: make test-pilot-postgres INCR_TEST_POSTGRES=" in ran.stdout


def _makefile_recipes() -> dict[str, str]:
    """Recipe text of each Makefile target."""
    recipes: dict[str, str] = {}
    target = None
    for line in Path("Makefile").read_text().splitlines():
        rule = re.match(r"([\w.-]+):(?!=)", line)
        if rule is not None:
            target = rule.group(1)
            recipes[target] = ""
        elif line.startswith("\t") and target is not None:
            recipes[target] += line + "\n"
    return recipes


def _make_tiers(arguments: list[str], recipes: dict[str, str]) -> set[str]:
    """Test tiers a ``make`` invocation runs, following nested ``$(MAKE)`` calls."""
    variables = dict(argument.split("=", 1) for argument in arguments if "=" in argument)
    tiers: set[str] = set()
    for target in arguments:
        if "=" in target or target.startswith("-"):
            continue
        if target == "test-tier":
            tiers.add(variables["TIER"])
        for nested in re.findall(r"\$\(MAKE\) (.*)", recipes.get(target, "")):
            tiers |= _make_tiers(shlex.split(nested), recipes)
    return tiers


def _nox_tiers(sessions: list[str], markers: dict[str, str], functions: dict[str, str]) -> set[str]:
    """Test tiers the named nox sessions run without narrowing them to named paths."""
    tiers: set[str] = set()
    for session in sessions:
        function = ast.parse(functions[session.split("-", 1)[0]])
        assigned: dict[str, set[str]] = {}
        for node in ast.walk(function):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assigned.setdefault(target.id, set()).add(str(node.value.value))
        for call in ast.walk(function):
            if not (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id.startswith("_run_pytest")
            ):
                continue
            tier, *arguments = call.args[1:]
            if any(
                isinstance(argument, ast.Constant)
                and isinstance(argument.value, str)
                and Path(argument.value.split("::", 1)[0]).exists()
                for argument in arguments
            ):
                continue
            if isinstance(tier, ast.Constant):
                tiers |= {str(tier.value)} & markers.keys()
            elif isinstance(tier, ast.Name):
                tiers |= assigned.get(tier.id, set()) & markers.keys()
    return tiers


def _expand(line: str, environment: dict[str, str], job: dict) -> set[str]:
    """The command lines a run-step line becomes across the job's matrix."""
    for variable in re.finditer(r"\$\{?(\w+)\}?", line):
        value = environment.get(variable.group(1))
        if value is None:
            continue
        matrix_key = re.fullmatch(r"\$\{\{ *matrix\.([\w-]+) *\}\}", str(value))
        values = [str(value)]
        if matrix_key is not None:
            matrix = job["strategy"]["matrix"]
            values = [
                str(entry[matrix_key.group(1)])
                for entry in matrix.get("include", [])
                if matrix_key.group(1) in entry
            ] + [str(entry) for entry in matrix.get(matrix_key.group(1), [])]
        return {
            expanded
            for value in values
            for expanded in _expand(
                line[: variable.start()] + value + line[variable.end() :], environment, job
            )
        }
    return {line}


def _job_test_tiers(job: dict) -> set[str]:
    """Test tiers a workflow job runs through ``make`` targets or nox sessions."""
    markers, functions = _noxfile()
    recipes = _makefile_recipes()
    tiers: set[str] = set()
    for step in job.get("steps", []):
        environment = {**job.get("env", {}), **step.get("env", {})}
        for line in step.get("run", "").splitlines():
            for command in _expand(line, environment, job):
                if make := re.match(r"\s*make (.*)", command):
                    tiers |= _make_tiers(shlex.split(make.group(1)), recipes)
                if nox := re.search(r"\bnox -s (.*)", command):
                    sessions = shlex.split(nox.group(1))
                    sessions = sessions[: sessions.index("--")] if "--" in sessions else sessions
                    tiers |= _nox_tiers(sessions, markers, functions)
    return tiers


def test_jobs_running_integration_tests_fetch_full_history() -> None:
    # Frozen-input loaders prove each recorded capture base is a commit of this
    # history (tests/evidence_fixtures/transcript.py), which a shallow clone lacks.
    markers, _ = _noxfile()
    integration_marks = (
        ("integration",),
        ("integration", "slow"),
        ("integration", "slow", "exhaustive"),
    )
    shallow: list[tuple[str, str]] = []
    for workflow in ("ci", "nightly", "weekly"):
        jobs = yaml.safe_load(Path(f".github/workflows/{workflow}.yml").read_text())["jobs"]
        running = [
            name
            for name, job in jobs.items()
            if any(
                _selects(markers[tier], *marks)
                for tier in _job_test_tiers(job)
                for marks in integration_marks
            )
        ]
        assert running, workflow
        shallow.extend(
            (workflow, name)
            for name in running
            if not any(
                step.get("uses", "").startswith("actions/checkout@")
                and step.get("with", {}).get("fetch-depth") == 0
                for step in jobs[name]["steps"]
            )
        )
    assert shallow == []


def _assert_full_partition(job: dict, command: str) -> None:
    """*command* runs one duration-balanced shard, and the job's matrix runs every shard once."""
    split = re.search(r"--splits (\d+) --group \$\{\{ matrix\.group \}\}", command)
    assert split is not None, command
    splits = int(split.group(1))
    assert splits > 1, command
    assert "--splitting-algorithm least_duration" in command
    # A failing shard must not cancel the rest of the partition.
    assert job["strategy"]["fail-fast"] is False
    assert job["strategy"]["matrix"]["group"] == list(range(1, splits + 1))


def test_weekly_exhaustive_tier_runs_in_full_partitions_at_newest_dependencies() -> None:
    workflow = yaml.safe_load(Path(".github/workflows/weekly.yml").read_text())
    jobs = workflow["jobs"]
    newest = jobs["newest-dependencies"]
    running = {name: job for name, job in jobs.items() if "exhaustive" in _job_test_tiers(job)}
    assert running
    for name, job in running.items():
        assert job["if"] == newest["if"], name
        steps = job["steps"]
        runs = [step.get("run", "") for step in steps]
        # `make test-exhaustive` is the route that generates the full matrix scope.
        (command,) = [run for run in runs if run.startswith("make test-exhaustive ")]
        _assert_full_partition(job, command)
        assert "--durations-path .github/exhaustive-test-durations.json" in command, name
        # Shards that resolved separately could collect different tests, so every
        # shard installs the one upgraded lock a needed job publishes.
        needs = job.get("needs", [])
        (resolver,) = [
            jobs[need]
            for need in ([needs] if isinstance(needs, str) else needs)
            if "uv lock --upgrade" in [step.get("run") for step in jobs[need]["steps"]]
        ]
        (upload,) = [
            step["with"]
            for step in resolver["steps"]
            if step.get("uses", "").startswith("actions/upload-artifact@")
        ]
        assert upload["path"] == "uv.lock", name
        assert "uv lock --upgrade" not in runs, name
        assert {**workflow["env"], **job.get("env", {})}["UV_LOCKED"] == "1", name
        download = next(
            index
            for index, step in enumerate(steps)
            if step.get("uses", "").startswith("actions/download-artifact@")
            and step["with"] == {"name": upload["name"]}
        )
        assert download < next(
            index for index, run in enumerate(runs) if run.startswith("uv sync")
        ), name


def _report_fires(
    condition: str,
    results: list[str],
    *,
    event_name: str = "schedule",
    needs_results: dict[str, str] | None = None,
    report_output: str = "false",
) -> bool:
    """Evaluate the parsed reporter condition for its event, needs, and step state."""
    expression = condition.strip().removeprefix("${{").removesuffix("}}")
    expression = re.sub(
        r"contains\(needs\.\*\.result, '(\w+)'\)",
        lambda match: str(match.group(1) in results),
        expression,
    )
    expression = expression.replace("always()", "True")
    expression = expression.replace("failure()", str("failure" in results))
    expression = expression.replace("cancelled()", str("cancelled" in results))
    expression = expression.replace(
        "success()", str(all(result == "success" for result in results))
    )
    expression = re.sub(
        r"needs\.([-\w]+)\.result",
        lambda match: repr((needs_results or {}).get(match.group(1), "success")),
        expression,
    )
    expression = expression.replace(
        "steps.classify.outputs.report == 'true'", str(report_output == "true")
    )
    expression = expression.replace("&&", " and ").replace("||", " or ")
    scope = {
        "github": SimpleNamespace(event_name=event_name),
        "inputs": SimpleNamespace(target=""),
    }
    return eval(expression, {"__builtins__": {}}, scope)


def test_weekly_failure_report_fires_when_any_weekly_job_fails_or_times_out() -> None:
    jobs = yaml.safe_load(Path(".github/workflows/weekly.yml").read_text())["jobs"]
    report = jobs.pop("report-failure")
    assert set(report["needs"]) == set(jobs)
    # A job that runs past its time limit concludes `cancelled`, not `failure`.
    for result in ("failure", "cancelled"):
        assert _report_fires(report["if"], ["success", result, "skipped"]), result
    assert not _report_fires(report["if"], ["success", "skipped"])


def _workflow_context_value(expression: str, context: dict[str, dict[str, str]]) -> str:
    expression = expression.strip()
    contains = re.fullmatch(r"contains\(needs\.\*\.result,\s*'([^']+)'\)", expression)
    if contains:
        return str(contains.group(1) in context["needs"].values()).lower()
    need = re.fullmatch(r"needs\.([-\w]+)\.result", expression)
    if need:
        return str(context["needs"][need.group(1)])
    github = re.fullmatch(r"github\.([-\w]+)", expression)
    if github:
        return str(context["github"][github.group(1)])
    raise AssertionError(f"unhandled workflow expression: {expression}")


def _render_workflow_env(
    expressions: dict[str, str],
    context: dict[str, dict[str, str]],
) -> dict[str, str]:
    return {
        key: re.sub(
            r"\$\{\{\s*([^}]+)\s*\}\}",
            lambda match: _workflow_context_value(match.group(1), context),
            value,
        )
        for key, value in expressions.items()
    }


def _install_fake_gh(
    directory: Path,
    fixture_path: Path,
    state_path: Path,
    fixture: dict[str, object],
) -> None:
    executable = directory / "gh"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, os, re, sys\n"
        "from pathlib import Path\n"
        "fixture = json.loads(Path(os.environ['GH_FIXTURE']).read_text())\n"
        "context = fixture['api_context']\n"
        "state_path = Path(os.environ['GH_STATE'])\n"
        "state = json.loads(state_path.read_text())\n"
        "args = sys.argv[1:]\n"
        "def fail(message):\n"
        "    print('OFFLINE_FIXTURE_PROTOCOL_ERROR: ' + message, file=sys.stderr); sys.exit(2)\n"
        "def save(): state_path.write_text(json.dumps(state))\n"
        "if args and args[0] == 'api':\n"
        "    if len(args) == 2: paginate, path = False, args[1]\n"
        "    elif len(args) == 3 and args[1] == '--paginate': paginate, path = True, args[2]\n"
        "    else: fail('unsupported local gh api flags')\n"
        "    jobs_path = f\"repos/{context['repository']}/actions/runs/{context['run_id']}/attempts/{context['attempt']}/jobs?per_page=100\"\n"
        "    check_prefix = f\"repos/{context['repository']}/check-runs/\"\n"
        "    if path == jobs_path:\n"
        "        pages = fixture['jobs']\n"
        "        fail_after_first = fixture.get('fail_jobs_after_first_page', False)\n"
        "    elif path.startswith(check_prefix) and path.endswith('/annotations?per_page=100'):\n"
        "        check_id = path[len(check_prefix):-len('/annotations?per_page=100')]\n"
        "        if not re.fullmatch(r'[0-9]+', check_id) or check_id not in context['check_run_ids']:\n"
        "            fail('unexpected local check-run endpoint')\n"
        "        pages = fixture['annotations'].get(check_id, [])\n"
        "        fail_after_first = False\n"
        "    else: fail('unexpected local API endpoint')\n"
        "    if fixture.get('api_error'):\n"
        "        print('offline API fixture failure', file=sys.stderr); sys.exit(1)\n"
        "    selected_pages = pages if paginate else pages[:1]\n"
        "    for page_index, page in enumerate(selected_pages):\n"
        "        print(json.dumps(page))\n"
        "        if fail_after_first and page_index == 0:\n"
        "            print('offline partial API fixture failure', file=sys.stderr); sys.exit(1)\n"
        "elif args[:2] == ['label', 'create']:\n"
        "    expected = ['label', 'create', 'nightly-failure', '--repo', context['repository'], '--color', 'B60205', '--description', 'Opened automatically when a nightly validation gate fails', '--force']\n"
        "    if args != expected: fail('unexpected local label command')\n"
        "    if fixture.get('label_error'):\n"
        "        print('offline label fixture failure', file=sys.stderr); sys.exit(1)\n"
        "    state['labels'].append('nightly-failure'); save()\n"
        "elif args[:2] == ['issue', 'list']:\n"
        "    expected = ['issue', 'list', '--repo', context['repository'], '--label', 'nightly-failure', '--state', 'open', '--json', 'number', '--jq', '.[0].number // empty']\n"
        "    if args != expected: fail('unexpected local issue-list command')\n"
        "    print(state['issues'][0]['number'] if state['issues'] else '')\n"
        "elif args[:2] == ['issue', 'create']:\n"
        "    run_url = context['run_url']\n"
        "    expected = ['issue', 'create', '--repo', context['repository'], '--title', f'Nightly validation failed: {run_url}', '--label', 'nightly-failure', '--body', f'A nightly test suite failed. See {run_url} for logs and retained evidence artifacts.']\n"
        "    if args != expected: fail('unexpected local issue-create command')\n"
        "    state['issues'].append({'number': max((i['number'] for i in state['issues']), default=0) + 1}); save()\n"
        "elif args[:2] == ['issue', 'comment']:\n"
        "    if len(args) != 7 or args[2] != str(state['issues'][0]['number']) or args[3:5] != ['--repo', context['repository']] or args[5:] != ['--body', f\"Nightly validation failed again: {context['run_url']}\"]:\n"
        "        fail('unexpected local issue-comment command')\n"
        "    state['comments'] += 1; save()\n"
        "else:\n"
        "    fail('unsupported local gh fixture command')\n"
    )
    executable.chmod(0o755)
    fixture_path.write_text(json.dumps(fixture))
    existing = fixture.get("existing_issue")
    state_path.write_text(
        json.dumps(
            {
                "labels": [],
                "issues": [] if existing is None else [{"number": existing}],
                "comments": 0,
            }
        )
    )


def _nightly_job_record(
    check_url: str,
    attempt: int,
    *,
    name: str = "full suite (locked dependencies, slow + examples, 3.12, shard 1/2)",
    conclusion: str = "cancelled",
    run_attempt: int | None = None,
    url: str | None = None,
) -> dict[str, object]:
    return {
        "name": name,
        "status": "completed",
        "conclusion": conclusion,
        "run_attempt": attempt if run_attempt is None else run_attempt,
        "check_run_url": check_url if url is None else url,
    }


def _nightly_job_pages(
    scenario: str, check_url: str, attempt: int
) -> tuple[list[dict[str, object]], str | None]:
    def record(
        *,
        name: str = "full suite (locked dependencies, slow + examples, 3.12, shard 1/2)",
        conclusion: str = "cancelled",
        run_attempt: int | None = None,
        url: str | None = None,
    ) -> dict[str, object]:
        return _nightly_job_record(
            check_url,
            attempt,
            name=name,
            conclusion=conclusion,
            run_attempt=run_attempt,
            url=url,
        )

    if scenario == "direct_current_timeout":
        return [{"jobs": [record(conclusion="timed_out")]}], "reported"
    if scenario == "paginated_timeout_annotation":
        return [
            {
                "jobs": [
                    record(
                        name="other suite (locked dependencies, slow + examples, 3.12, shard 1/2)"
                    )
                ]
            },
            {"jobs": [record()]},
        ], "reported"
    if scenario == "unrelated_near_name_old_attempt":
        return [
            {
                "jobs": [
                    record(run_attempt=1, conclusion="timed_out"),
                    record(
                        name="other suite (locked dependencies, slow + examples, 3.12, shard 1/2)",
                        conclusion="timed_out",
                    ),
                    record(
                        name="full suite (locked dependencies, slow + examples, 3.12, shard 3/2)",
                        conclusion="timed_out",
                    ),
                ]
            }
        ], "classification_error"
    if scenario in {"malformed_jobs", "wrong_type_job_status"}:
        malformed = record(conclusion="timed_out")
        if scenario == "malformed_jobs":
            del malformed["run_attempt"]
        else:
            malformed["status"] = 404
        return [{"jobs": [record(), malformed]}], "classification_error"
    if scenario == "empty_jobs_body":
        return [], "classification_error"
    if scenario == "partial_jobs_api_failure":
        return [
            {"jobs": [record(conclusion="timed_out")]},
            {"jobs": [record(conclusion="failure")]},
        ], "classification_error"
    if scenario == "foreign_check_url":
        return [
            {"jobs": [record(url="https://attacker.example/repos/owner/project/check-runs/77")]}
        ], "classification_error"
    if scenario == "label_failure":
        return [{"jobs": [record(conclusion="timed_out")]}], "label_failure"
    if scenario in {
        "empty_annotation_body",
        "empty_annotation_page",
        "existing_issue_update",
        "malformed_annotation",
        "manual_cancel_after_95_minutes",
        "warning_timeout_message",
    }:
        return [{"jobs": [record()]}], None
    return [], None


def _nightly_annotation_pages(
    scenario: str,
) -> tuple[dict[str, list[list[dict[str, object]]]], str | None]:
    timeout = {
        "annotation_level": "failure",
        "message": "The job has exceeded the maximum execution time of 1h30m0s",
    }
    cancelled = {"annotation_level": "failure", "message": "The operation was canceled."}
    if scenario == "paginated_timeout_annotation":
        return {
            "77": [
                [{"annotation_level": "failure", "message": "A different annotation"}],
                [timeout],
            ]
        }, None
    if scenario == "manual_cancel_after_95_minutes":
        return {"77": [[{**cancelled, "duration_minutes": 95}]]}, None
    if scenario == "malformed_jobs":
        return {"77": [[cancelled]]}, None
    if scenario == "wrong_type_job_status":
        return {"77": [[cancelled]]}, None
    if scenario == "empty_annotation_body":
        return {"77": []}, "classification_error"
    if scenario == "empty_annotation_page":
        return {"77": [[]]}, None
    if scenario == "existing_issue_update":
        return {"77": [[timeout]]}, "updated"
    if scenario == "malformed_annotation":
        return {"77": [[{"message": timeout["message"]}]]}, "classification_error"
    if scenario == "warning_timeout_message":
        return {"77": [[{**timeout, "annotation_level": "warning"}]]}, None
    return {}, None


def _nightly_fixture(
    scenario: str,
    required_needs: list[str],
    check_url: str,
    attempt: int,
) -> tuple[dict[str, object], dict[str, str], str, str]:
    fixture: dict[str, object] = {"jobs": [], "annotations": {}}
    needs = dict.fromkeys(required_needs, "success")
    event_name = "schedule"
    expected = "no_report"
    if scenario == "ordinary_failure_api_unavailable":
        needs["test-all"] = "failure"
        fixture["api_error"] = True
        expected = "reported"
    elif scenario == "pull_request":
        event_name = "pull_request"
        needs["test-all"] = "cancelled"
        expected = "not_scheduled"
    elif scenario in {"skipped", "success"}:
        if scenario == "skipped":
            needs["test-all"] = "skipped"
    else:
        needs["test-all"] = "cancelled"
        job_pages, job_expected = _nightly_job_pages(scenario, check_url, attempt)
        fixture["jobs"] = job_pages
        annotation_pages, annotation_expected = _nightly_annotation_pages(scenario)
        fixture["annotations"] = annotation_pages
        expected = annotation_expected or job_expected or expected
        if scenario == "partial_jobs_api_failure":
            fixture["fail_jobs_after_first_page"] = True
        elif scenario == "existing_issue_update":
            fixture["existing_issue"] = 7
        elif scenario == "label_failure":
            fixture["label_error"] = True
    return fixture, needs, event_name, expected


@pytest.mark.grid(
    "Cases cover independent API pagination, malformed-data, timeout-cause, and writer-state transitions."
)
@pytest.mark.integration
@pytest.mark.parametrize(
    "scenario",
    [
        "ordinary_failure_api_unavailable",
        "direct_current_timeout",
        "paginated_timeout_annotation",
        "manual_cancel_after_95_minutes",
        "unrelated_near_name_old_attempt",
        "malformed_jobs",
        "wrong_type_job_status",
        "empty_jobs_body",
        "empty_annotation_body",
        "empty_annotation_page",
        "partial_jobs_api_failure",
        "existing_issue_update",
        "label_failure",
        "malformed_annotation",
        "foreign_check_url",
        "warning_timeout_message",
        "success",
        "skipped",
        "pull_request",
    ],
)
def test_nightly_offline_reporter_chain_smoke(scenario: str, tmp_path: Path) -> None:
    """Run the parsed job, classifier and gated writer shells against local external state."""
    root = Path(__file__).resolve().parents[1]
    workflow = yaml.safe_load((root / ".github/workflows/nightly.yml").read_text())
    job = workflow["jobs"]["report-failure"]
    repository = "owner/project"
    api_url = "https://api.github.com"
    attempt = 2
    check_url = f"{api_url}/repos/{repository}/check-runs/77"
    fixture, needs, event_name, expected = _nightly_fixture(
        scenario, job["needs"], check_url, attempt
    )
    fixture["api_context"] = {
        "repository": repository,
        "run_id": "123",
        "attempt": attempt,
        "check_run_ids": ["77"],
        "run_url": "https://github.com/owner/project/actions/runs/123",
    }

    context: dict[str, dict[str, str]] = {
        "github": {
            "event_name": event_name,
            "repository": repository,
            "run_id": "123",
            "run_attempt": str(attempt),
            "api_url": api_url,
            "server_url": "https://github.com",
            "token": "offline-test-token",
        },
        "needs": needs,
    }
    need_results = list(needs.values())
    if not _report_fires(job["if"], need_results, event_name=event_name, needs_results=needs):
        assert expected == "not_scheduled"
        return

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fixture_path = tmp_path / "fixture.json"
    state_path = tmp_path / "issue-state.json"
    _install_fake_gh(fake_bin, fixture_path, state_path, fixture)
    output_path = tmp_path / "output"
    env = os.environ | _render_workflow_env(
        job["env"] | job["steps"][0]["env"],
        context,
    )
    env.update(
        {
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
            "GH_FIXTURE": str(fixture_path),
            "GH_STATE": str(state_path),
            "GITHUB_OUTPUT": str(output_path),
        }
    )
    classifier = job["steps"][0]
    classified = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", classifier["run"]],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if classified.returncode:
        assert expected == "classification_error", classified.stderr
        assert "OFFLINE_FIXTURE_PROTOCOL_ERROR" not in classified.stderr
        assert classified.stderr
        report_value = "false"
        classifier_succeeded = False
    else:
        assert expected != "classification_error", "malformed classification data succeeded"
        report_value = dict(line.split("=", 1) for line in output_path.read_text().splitlines())[
            "report"
        ]
        classifier_succeeded = True
        assert (report_value == "true") == (expected in {"reported", "updated", "label_failure"})

    previous_steps_succeeded = classifier_succeeded
    for step in job["steps"][1:]:
        prior_result = [] if previous_steps_succeeded else ["failure"]
        if not _report_fires(
            step["if"],
            prior_result,
            event_name=event_name,
            report_output=report_value,
        ):
            continue
        step_env = env | _render_workflow_env(step.get("env", {}), context)
        result = subprocess.run(
            ["bash", "-e", "-o", "pipefail", "-c", step["run"]],
            cwd=root,
            env=step_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            assert expected == "label_failure", result.stderr
            assert step["name"] == "Ensure the tracking label exists"
            previous_steps_succeeded = False
        else:
            assert expected != "label_failure", "issue writer ran after label setup failed"

    external = json.loads(state_path.read_text())
    expected_issue_count = 1 if expected in {"reported", "updated"} else 0
    assert len(external["issues"]) == expected_issue_count
    assert bool(external["labels"]) == (expected in {"reported", "updated"})
    assert external["comments"] == (1 if expected == "updated" else 0)


def test_live_bigquery_probes_run_in_full_partitions_that_take_turns() -> None:
    job = yaml.safe_load(Path(".github/workflows/warehouse-backends.yml").read_text())["jobs"][
        "bigquery"
    ]
    (command,) = [
        step["run"]
        for step in job["steps"]
        if "nox -s tests_warehouse_bigquery" in step.get("run", "")
    ]
    _assert_full_partition(job, command)
    assert job["timeout-minutes"] == 45
    # Each shard keeps the session's own test file and marker selection.
    posargs = shlex.split(command.partition(" -- ")[2])
    assert [arg for arg in posargs if arg.startswith("-")] == [
        "--splits",
        "--group",
        "--splitting-algorithm",
        "--durations-path",
    ]
    module = "integration/warehouse_execution/test_bigquery_execution.py"
    probes = {
        f"{module}::{node.name}"
        for node in ast.parse(Path(module).read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    }
    weights = json.loads(Path(posargs[posargs.index("--durations-path") + 1]).read_text())
    assert weights
    assert {node_id.partition("[")[0] for node_id in weights} <= probes
    # Shards share the live scratch dataset: the matrix runs one at a time, and
    # runs of the backend serialize through one concurrency group whose queue
    # keeps every pending shard instead of cancelling the older one.
    assert job["strategy"].get("max-parallel") == 1
    concurrency = job["concurrency"]
    assert "matrix" not in concurrency["group"]
    assert concurrency.get("cancel-in-progress") is not True
    assert concurrency.get("queue") == "max"


def test_every_mode_of_the_warehouse_backends_is_let_in_and_runs_a_job() -> None:
    """A mode that the guard lets in and no job knows would pass without a query."""
    held = yaml.safe_load(Path(".github/workflows/warehouse-backends.yml").read_text())
    modes = held[True]["workflow_dispatch"]["inputs"]["backend_mode"]["options"]
    guard = held["jobs"].pop("reject-unknown-backend-mode")["if"]
    asked = [re.findall(r"backend_mode == '([^']+)'", job["if"]) for job in held["jobs"].values()]
    assert set(modes) == set(re.findall(r"backend_mode != '([^']+)'", guard))
    assert set(modes) == {mode for named in asked for mode in named}
