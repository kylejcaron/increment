"""The workflows of GitHub: what may run in them, and what a green `ci-ok` or a red nightly means."""

import json
import os
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import yaml
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

pytestmark = pytest.mark.tooling

WORKFLOWS = Path(__file__).parents[1] / ".github" / "workflows"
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
    paths = [*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")]
    assert paths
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


def _jobs(workflow: str) -> dict:
    return yaml.safe_load((WORKFLOWS / workflow).read_text())["jobs"]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("result", "green"),
    [("success", True), ("failure", False), ("cancelled", False), ("skipped", False)],
)
def test_ci_ok_is_green_only_when_every_other_job_succeeded(result: str, green: bool) -> None:
    jobs = _jobs("ci.yml")
    gate = jobs.pop("ci-ok")
    assert sorted(gate["needs"]) == sorted(jobs)
    assert gate["if"] == "always()"  # else a failed job would skip it, which GitHub takes for green
    assert not [name for name, job in jobs.items() if "if" in job or "continue-on-error" in job]

    (step,) = gate["steps"]
    assert step["env"] == {"RESULTS": "${{ toJSON(needs) }}"}
    needs = {name: {"result": "success", "outputs": {}} for name in jobs}
    needs["slow"]["result"] = result
    ran = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        env={**os.environ, "RESULTS": json.dumps(needs)},
        capture_output=True,
    )
    assert (ran.returncode == 0) == green


def test_the_postgresql_job_asks_for_the_server_it_starts() -> None:
    job = _jobs("ci.yml")["postgres"]
    (url,) = [urlsplit(step["env"]["INCR_TEST_POSTGRES"]) for step in job["steps"] if "env" in step]
    server = job["services"]["postgres"]
    assert (url.username, url.password) == ("postgres", server["env"]["POSTGRES_PASSWORD"])
    assert (url.hostname, url.path) == ("localhost", f"/{server['env']['POSTGRES_DB']}")
    assert f"{url.port}:5432" in server["ports"]


@pytest.mark.integration
def test_the_postgresql_run_is_refused_without_a_server() -> None:
    """Without one the same files would pass on DuckDB, and nothing would say so."""
    ran = subprocess.run(
        ["make", "test-postgres", "INCR_TEST_POSTGRES="],
        cwd=WORKFLOWS.parents[1],
        capture_output=True,
        text=True,
    )
    assert ran.returncode != 0
    assert "usage: make test-postgres" in ran.stdout


def test_each_warehouse_job_asks_for_its_warehouse() -> None:
    """Without that the same tests would pass on DuckDB, and nothing would say so."""
    jobs = _jobs("warehouse-backends.yml")
    assert set(jobs) == {"snowflake", "bigquery"}
    for name, job in jobs.items():
        (step,) = (step for step in job["steps"] if "pytest" in step.get("run", ""))
        assert "-m cloud" in step["run"] and step["env"]["INCR_TEST_CLOUD"] == name


@pytest.mark.parametrize(
    ("event", "branch", "results", "reported"),
    [
        ("schedule", "main", ["success", "success"], False),
        ("schedule", "main", ["failure", "success"], True),
        ("schedule", "main", ["success", "cancelled"], True),  # what a job over its time limit is
        ("workflow_dispatch", "main", ["success", "failure"], True),
        ("workflow_dispatch", "main", ["success", "cancelled"], False),
        ("workflow_dispatch", "feat/x", ["failure", "failure"], False),
    ],
)
def test_a_failed_nightly_run_opens_an_issue(
    event: str, branch: str, results: list[str], reported: bool
) -> None:
    jobs = _jobs("nightly.yml")
    report = jobs.pop("report-failure")
    assert sorted(report["needs"]) == sorted(jobs)
    condition = re.sub(
        r"contains\(needs\.\*\.result, '(\w+)'\)", lambda one: str(one[1] in results), report["if"]
    )
    for theirs, ours in (
        ("always()", "True"),
        ("github.ref", repr(f"refs/heads/{branch}")),
        ("github.event_name", repr(event)),
        ("&&", "and"),
        ("||", "or"),
    ):
        condition = condition.replace(theirs, ours)
    assert eval(condition, {"__builtins__": {}}) == reported
