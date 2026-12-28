from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).parents[1] / ".github" / "workflows"
SCRIPT = Path(__file__).parents[1] / "scripts" / "release_gate.sh"
SHA = "a" * 40
RUN_URL = "https://github.com/example/repo/actions/runs/123/"
STABLE = "1.0.0"
PRERELEASE = "1.0.0rc1"


def _jobs(workflow: str) -> dict:
    return yaml.safe_load((WORKFLOWS / workflow).read_text())["jobs"]


def _check(name="ci-ok", *, status="completed", conclusion="success", **fields):
    return {
        "name": name,
        "status": status,
        "conclusion": conclusion,
        "head_sha": SHA,
        "app": {"slug": "github-actions"},
        "details_url": "https://github.com/example/repo/actions/runs/456/job/1",
        **fields,
    }


def _nightly(*, head_sha=SHA, conclusion="success", event="workflow_dispatch"):
    return {
        "id": 789,
        "event": event,
        "head_sha": head_sha,
        "status": "completed",
        "conclusion": conclusion,
    }


def _warehouse(name, run=789, **fields):
    address = f"https://github.com/example/repo/actions/runs/{run}/job/2"
    return _check(f"warehouses / {name}", details_url=address, **fields)


WAREHOUSES = [_warehouse("Snowflake"), _warehouse("BigQuery")]


def _gate(
    tmp_path: Path,
    checks: list[list[dict]],
    statuses=None,
    nightlies=None,
    *,
    version=PRERELEASE,
    force=False,
    run_url: str | None = RUN_URL,
    warehouses=WAREHOUSES,
):
    checks_file = tmp_path / "checks.json"
    checks_file.write_text(json.dumps([{"check_runs": page} for page in [*checks, warehouses]]))
    statuses_file = tmp_path / "statuses.json"
    statuses_file.write_text(json.dumps(statuses or [{"state": "pending", "statuses": []}]))
    nightlies_file = tmp_path / "nightlies.json"
    nightlies_file.write_text(json.dumps(nightlies or [{"workflow_runs": [_nightly()]}]))
    gh = tmp_path / "gh"
    gh.write_text(
        f"#!{sys.executable}\n"
        "import json, os, subprocess, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "path = next(a for a in args if a.startswith('repos/'))\n"
        "key = ('CHECKS_FILE' if '/check-runs' in path else\n"
        "       'NIGHTLIES_FILE' if '/workflows/nightly.yml/runs' in path else 'STATUSES_FILE')\n"
        "pages = json.loads(Path(os.environ[key]).read_text())\n"
        "data = pages if '--slurp' in args else pages[0]\n"
        "if '--jq' in args:\n"
        "    result = subprocess.run(['jq', args[args.index('--jq') + 1]],\n"
        "                            input=json.dumps(data), text=True, check=True, capture_output=True)\n"
        "    print(result.stdout, end='')\n"
        "else:\n"
        "    print(json.dumps(data))\n"
    )
    gh.chmod(0o755)
    env = os.environ | {
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "GITHUB_REPOSITORY": "example/repo",
        "SHA": SHA,
        "VERSION": version,
        "FORCE": str(force).lower(),
        "CHECKS_FILE": str(checks_file),
        "STATUSES_FILE": str(statuses_file),
        "NIGHTLIES_FILE": str(nightlies_file),
    }
    env.pop("RUN_URL", None)
    if run_url is not None:
        env["RUN_URL"] = run_url
    return subprocess.run(
        [str(SCRIPT)], env=env, capture_output=True, text=True, check=False, timeout=10
    )


@pytest.mark.parametrize("status", ["queued", "in_progress"])
def test_pending_ci_refuses_release_even_when_another_check_passed(tmp_path, status):
    result = _gate(
        tmp_path,
        [[_check("lint"), _check("ci-ok", status=status, conclusion=None)]],
    )
    assert result.returncode != 0


def test_a_green_unrelated_check_cannot_replace_required_ci(tmp_path):
    assert _gate(tmp_path, [[_check("lint")]]).returncode != 0


@pytest.mark.parametrize(
    "fields",
    [
        {"head_sha": "b" * 40},
        {"app": {"slug": "other-app"}},
        {"conclusion": "skipped"},
        {"conclusion": "neutral"},
    ],
    ids=["different-commit", "different-app", "skipped-ci", "neutral-ci"],
)
def test_required_ci_must_succeed_on_this_commit(tmp_path, fields):
    assert _gate(tmp_path, [[_check(**fields)]]).returncode != 0


def test_successful_ci_and_optional_skips_allow_release(tmp_path):
    result = _gate(tmp_path, [[_check(), _check("optional", conclusion="skipped")]])
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("version", [PRERELEASE, STABLE])
@pytest.mark.parametrize(
    "runs",
    [
        [],
        [_nightly(head_sha="b" * 40)],
        [_nightly(conclusion="failure")],
        [_nightly(event="schedule")],
    ],
    ids=["none", "different-commit", "failed", "scheduled"],
)
def test_release_requires_a_successful_nightly_on_this_commit(tmp_path, runs, version):
    result = _gate(tmp_path, [[_check()]], nightlies=[{"workflow_runs": runs}], version=version)
    assert result.returncode != 0
    assert "gh workflow run nightly.yml --ref main" in result.stdout


@pytest.mark.parametrize(
    "warehouses",
    [
        [_warehouse("Snowflake")],
        [_warehouse("Snowflake"), _warehouse("BigQuery", conclusion="skipped")],
        [_warehouse("Snowflake"), _warehouse("BigQuery", run=790)],
    ],
    ids=["absent", "skipped", "of-another-run"],
)
def test_the_nightly_run_has_to_include_both_warehouses(tmp_path, warehouses):
    result = _gate(tmp_path, [[_check()]], warehouses=warehouses)
    assert result.returncode != 0
    assert "gh workflow run nightly.yml --ref main" in result.stdout


def test_the_warehouse_jobs_have_the_names_that_the_gate_asks_for():
    jobs = _jobs("warehouse-backends.yml").values()
    assert "name" not in _jobs("nightly.yml")["warehouses"]
    assert {f"warehouses / {job['name']}" for job in jobs} == {one["name"] for one in WAREHOUSES}


def test_a_failed_run_of_dependabot_blocks_nothing(tmp_path):
    """Its runs look for new versions; that one failed says nothing about the commit."""
    result = _gate(tmp_path, [[_check(), _check("Dependabot", conclusion="failure")]])
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_job_that_failed_the_nightly_run_is_named(tmp_path):
    """Else an outage of a warehouse would block a release without saying so."""
    failed = _check("warehouses / Snowflake", conclusion="failure")
    nightlies = [{"workflow_runs": [_nightly(conclusion="failure")]}]
    result = _gate(tmp_path, [[_check(), failed]], nightlies=nightlies)
    assert result.returncode != 0
    assert "warehouses / Snowflake" in result.stdout and "gh run rerun" in result.stdout


def test_bump_does_not_deadlock_on_its_own_running_check(tmp_path):
    own = _check("tag", status="in_progress", conclusion=None, details_url=RUN_URL + "job/1")
    result = _gate(tmp_path, [[own, _check()]])
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "fields",
    [
        {"details_url": RUN_URL.replace("123/", "1234/") + "job/1"},
        {"app": {"slug": "other-app"}, "details_url": RUN_URL + "job/1"},
    ],
)
def test_self_run_exemption_does_not_hide_other_pending_checks(tmp_path, fields):
    pending = _check("tag", status="in_progress", conclusion=None, **fields)
    assert _gate(tmp_path, [[_check(), pending]]).returncode != 0


@pytest.mark.parametrize("status,conclusion", [("queued", None), ("completed", "failure")])
def test_later_check_pages_cannot_hide_pending_or_failed_checks(tmp_path, status, conclusion):
    later = _check("slow", status=status, conclusion=conclusion)
    assert _gate(tmp_path, [[_check()], [later]]).returncode != 0


def test_required_ci_can_be_on_a_later_page(tmp_path):
    result = _gate(tmp_path, [[_check("lint")], [_check()]])
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("state", ["pending", "failure", "error"])
def test_legacy_statuses_on_later_pages_also_gate_release(tmp_path, state):
    reports = [
        {"state": "success", "statuses": [{"context": "first", "state": "success"}]},
        {"state": state, "statuses": [{"context": "external", "state": state}]},
    ]
    assert _gate(tmp_path, [[_check()]], reports).returncode != 0


def test_successful_legacy_statuses_and_ci_allow_release(tmp_path):
    statuses = [{"state": "success", "statuses": [{"context": "external", "state": "success"}]}]
    result = _gate(tmp_path, [[_check()]], statuses)
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_status_without_required_ci_cannot_release(tmp_path):
    statuses = [{"state": "success", "statuses": [{"context": "external", "state": "success"}]}]
    assert _gate(tmp_path, [[]], statuses).returncode != 0


def _gate_step(workflow: str, job: str) -> dict:
    return next(
        step
        for step in _jobs(workflow)[job]["steps"]
        if step.get("run", "").strip() == "scripts/release_gate.sh"
    )


def test_force_is_refused_for_a_stable_version(tmp_path):
    bump = _gate_step("bump.yml", "tag")
    assert bump["name"] == "Refuse force for a stable version"
    assert bump["if"] == "${{ inputs.force }}"
    assert bump["env"]["FORCE"] == "${{ inputs.force }}"
    assert bump["env"]["VERSION"] == "${{ steps.version.outputs.version }}"
    assert _gate(tmp_path, [[_check()]], version=STABLE, force=True).returncode != 0


def test_force_is_allowed_for_a_prerelease(tmp_path):
    result = _gate(
        tmp_path, [[]], nightlies=[{"workflow_runs": []}], version=PRERELEASE, force=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_stable_tag_is_gated_again_on_its_commit():
    gate = _gate_step("release.yml", "build")
    assert gate["if"] == "${{ steps.check.outputs.prerelease == 'false' }}"
    assert gate["env"]["SHA"] == "${{ github.sha }}"
    assert "build" in _jobs("release.yml")["publish"]["needs"]


def test_a_stable_version_with_green_checks_is_released(tmp_path):
    result = _gate(tmp_path, [[_check()]], version=STABLE)
    assert result.returncode == 0, result.stdout + result.stderr


def test_gate_runs_outside_a_workflow_run(tmp_path):
    result = _gate(tmp_path, [[_check()]], run_url=None)
    assert result.returncode == 0, result.stdout + result.stderr


pytestmark = [pytest.mark.integration, pytest.mark.tooling]
