"""Build the rebuild progress page (index.html) and its Markdown twin (PROGRESS.md).

Usage: build.py OUT [--root WORKTREE] [--scratch DIR] [--state FILE]

Everything shown is read from disk: which files exist, which are committed, and which changed in
the last ten minutes. What files cannot tell comes from state.json beside this script. On success
the two files are replaced atomically and the page's first sentence is printed.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import subprocess
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

WINDOW = 600  # seconds of quiet after which work no longer counts as "right now"

GROUPS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "Your main features",
        (
            ("cuped", "CUPED and CUPAC"),
            ("heterogeneity", "Meta-analysis across segments"),
            ("switchback", "Switchbacks, analysis"),
            ("sbplan", "Switchbacks, sizing"),
            ("sbplan_sim", "Switchbacks, sizing by simulation"),
            ("sb_warehouse", "Switchbacks in the warehouse"),
            ("cate_targeting", "Effect differences by user (HTE)"),
        ),
    ),
    (
        "The A/B test",
        (
            ("plain", "Plain A/B test"),
            ("decisions", "Guardrails and several metrics"),
            ("planning", "Sample size and power"),
            ("conversion_exact", "Exact conversion intervals"),
            ("segments", "By segment"),
            ("days", "Day by day, and retention"),
            ("srm_health", "Data health and sample-ratio checks"),
        ),
    ),
    (
        "Metric options",
        (
            ("quantile", "Quantile metrics"),
            ("winsor", "Winsorization"),
            ("bayes", "Bayesian readout"),
        ),
    ),
    (
        "Looking early",
        (
            ("sequential", "Sequential monitoring"),
            ("sequential_sizing", "Sequential, sizing"),
        ),
    ),
    (
        "Other designs",
        (
            ("encouragement", "Encouragement designs"),
            ("observational", "Observational comparisons"),
            ("logged_policy", "Logged-policy comparison"),
            ("custom_comparisons", "Custom comparisons"),
            ("overlap", "Overlapping experiments"),
            ("sitewide", "Sitewide impact"),
            ("assignment", "Assignment"),
        ),
    ),
    (
        "Warehouse and saving",
        (
            ("warehouse_defs", "Warehouse, definitions and SQL"),
            ("warehouse_reader", "Warehouse, reading results"),
            ("artifacts", "Published data copies"),
            ("specification", "Experiment specification"),
            ("store", "Saved runs"),
            ("dashboard", "Dashboard"),
        ),
    ),
)

# (name, column label, what is being done while it is written, and while it is being checked)
STAGES: tuple[tuple[str, str, str, str], ...] = (
    ("Results saved", "Saved", "saving today's results", "checking the saved results"),
    ("Method written", "Method", "writing the method down", "checking the method"),
    ("Tests", "Tests", "writing the tests", "checking the tests"),
    ("Code", "Code", "writing the code", "checking the code"),
    ("Checked", "Checked", "reviewing the rebuilt code", "writing up the review"),
)
HOME_LINE = "This page lives in the Orca workspace 'Rebuild progress'."
# The three hand-kept lists of decisions: key in state.json, anchor, title, line under the title.
DECISIONS = (
    ("decided_for_you", "decided", "Decided for you", "Say if you disagree."),
    ("being_decided", "deciding", "Being decided now", ""),
    ("still_yours", "yours", "Still yours", ""),
)
PENDING = "Waiting on you now"
# The plain A/B test is the core itself: the files directly in this folder, not a folder of its own.
CORE_CODE = "pilot/incr/*.py"
NAME_GAP = " · "  # feature names contain commas
FOLD_OVER = 6  # a list of names longer than this is folded
STATE_WORDS = {
    "done": "Done",
    "checking": "Being checked",
    "working": "In progress",
    "none": "Not started",
}
STATE_SIGNS = {"done": "✓", "checking": "◐", "working": "…", "none": "○"}
STEP_WORDS = {"done": "Done", "in_progress": "In progress", "waiting": "Waiting"}
STEP_MARKS = {"done": "done", "in_progress": "working", "waiting": "none"}
STEP_RANK = {"waiting": 0, "in_progress": 1, "done": 2}

STEP_TEXT = (
    "Set up: the rules, the recipe and the map of features.",
    "Save what today's package does for every feature, and write each method down.",
    "Design the new API from the user's side.",
    "Rebuild the plain A/B test as the shared core, and finish switchbacks.",
    "Rebuild the other features, several at once.",
    "For each feature: add it beside today's package, make its tests stand alone, "
    "bring it to the standard.",
    "One switch-over: the rebuilt package replaces today's.",
)
STEP_NOW = (
    "the rules, the recipe and the map of features are being set up",
    "today's results are saved for {saved} of {total} features",
    "the new API is being designed from the user's side",
    "the plain A/B test and switchbacks are being rebuilt ({core} of {core_total} checked)",
    "the other features are being rebuilt ({rest} of {rest_total} checked)",
    "each rebuilt feature is being added beside today's package",
    "the switch-over to the rebuilt package is being prepared",
)
CORE_STEP = ("plain", "switchback", "sbplan", "sbplan_sim", "sb_warehouse")

# Scratch folders are named for the kind of work done in them; each feeds one stage.
WORK_STAGE = {"reference": 0, "method": 1, "comparison": 2, "code": 3, "fix": 3, "review": 4}
# Features that are one part of a larger entry in the feature map.
MAP_ENTRY = {
    "sbplan": "switchback-planning",
    "sbplan_sim": "switchback-planning",
    "sb_warehouse": "switchback",
    "sequential_sizing": "sequential",
    "warehouse_defs": "warehouse",
    "warehouse_reader": "warehouse",
}
# This page's own output and brief sit inside the dashboard feature's scratch folder.
SCRATCH_SKIP = {"dashboard": frozenset({"out", "briefs/dashboard.md"})}
IGNORED_NAMES = frozenset({"__pycache__", ".DS_Store"})


@dataclass(frozen=True)
class Disk:
    """The facts read from disk at one moment."""

    root: Path
    scratch: Path
    tracked: frozenset[str]
    now: float

    def committed(self, rel: str) -> bool:
        if rel == CORE_CODE:
            return any(core_file(path) for path in self.tracked)
        if rel.endswith("/"):
            return any(path.startswith(rel) for path in self.tracked)
        return rel in self.tracked

    def exists(self, rel: str) -> bool:
        if rel == CORE_CODE:
            return any(self.root.glob(rel))
        path = self.root / rel
        return newest(path) > 0.0 if rel.endswith("/") else path.is_file()

    def changed(self, rel: str) -> float:
        if rel == CORE_CODE:
            return max((newest(path) for path in self.root.glob(rel)), default=0.0)
        return newest(self.root / rel)

    def recent(self, when: float) -> bool:
        return self.now - when <= WINDOW


@dataclass(frozen=True)
class Feature:
    short: str
    name: str
    states: tuple[str, ...]  # one of STATE_WORDS per stage
    active: int | None  # the stage that changed most recently within the window


@dataclass(frozen=True)
class Count:
    label: str
    done: int
    total: int
    extra: str = ""


@dataclass(frozen=True)
class Step:
    number: int
    text: str
    status: str
    counts: tuple[Count, ...]
    note: str


@dataclass(frozen=True)
class SizeRow:
    name: str
    today: int | None
    rebuilt: int
    note: str = ""


@dataclass(frozen=True)
class Page:
    built: float
    sentences: tuple[str, str]
    note: str
    problem: str
    steps: tuple[Step, ...]
    working: tuple[tuple[str, tuple[str, ...]], ...]
    groups: tuple[tuple[str, tuple[Feature, ...]], ...]
    decisions: dict[str, tuple[tuple[str, bool], ...]]  # text, and whether it waits on the owner
    sizes: tuple[SizeRow, ...]


# ---------------------------------------------------------------------------------------------
# Reading the disk


def newest(path: Path) -> float:
    """Newest change time of a file, or of any file inside a folder; 0.0 when there is none.

    Folder times are left out because running code leaves cache folders behind.
    """
    try:
        if not path.is_dir():
            return path.lstat().st_mtime
    except OSError:
        return 0.0
    best = 0.0
    for folder, dirs, files in os.walk(path):
        dirs[:] = [name for name in dirs if name not in IGNORED_NAMES]
        for name in files:
            if name in IGNORED_NAMES:
                continue
            try:
                best = max(best, os.lstat(os.path.join(folder, name)).st_mtime)
            except OSError:
                continue
    return best


def core_file(path: str) -> bool:
    return path.startswith("pilot/incr/") and path.endswith(".py") and path.count("/") == 2


def tracked_files(root: Path) -> frozenset[str]:
    out = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--", "pilot"],
        check=True,
        capture_output=True,
        timeout=30,
    ).stdout.decode("utf-8", "replace")
    return frozenset(name for name in out.split("\0") if name)


def stage_paths(short: str) -> tuple[str, ...]:
    if short == "switchback":  # written before the per-feature folders existed
        return (
            "pilot/cases/switchback_old.json.xz",
            "pilot/switchback-method.md",
            "pilot/tests/test_switchback_reference.py",
            "pilot/incr/switchback/",
            "pilot/RESULT-switchback.md",
        )
    return (
        f"pilot/cases/{short}_old.json.xz",
        f"pilot/features/{short}/method.md",
        f"pilot/tests/test_{short}_reference.py",
        CORE_CODE if short == "plain" else f"pilot/incr/{short}/",
        f"pilot/features/{short}/RESULT.md",
    )


def code_exists(short: str, disk: Disk) -> bool:
    """Whether a feature's rebuilt code is on disk.

    The core as it stands is a first pilot that is being redone, so for the plain A/B test it
    counts only once that feature's result page exists.
    """
    paths = stage_paths(short)
    return disk.exists(paths[3]) and (short != "plain" or disk.exists(paths[4]))


def helper_paths(short: str) -> tuple[tuple[int, str], ...]:
    """Other files of a feature, with the stage their changes count toward."""
    spec = (
        "pilot/SPEC-switchback.md" if short == "switchback" else f"pilot/features/{short}/SPEC.md"
    )
    return (
        (0, f"pilot/cases/generate/{short}_old.py"),
        (2, spec),
        (2, f"pilot/tests/{short}_support.py"),
        (2, f"pilot/tests/test_{short}_random.py"),
        (2, f"pilot/tests/test_{short}_directed.py"),
    )


def work_stage(name: str) -> int | None:
    return next((stage for work, stage in WORK_STAGE.items() if name.startswith(work)), None)


def scratch_changes(folder: Path, skip: frozenset[str]) -> dict[int | None, float]:
    """Newest change under a feature's scratch folder, by stage; None where no stage is named."""
    changes: dict[int | None, float] = {}
    try:
        entries = sorted(os.listdir(folder))
    except OSError:
        return changes
    for name in entries:
        if name in skip or name in IGNORED_NAMES:
            continue
        path = folder / name
        if name in ("briefs", "reports") and path.is_dir():
            items = [(item, f"{name}/{item}") for item in sorted(os.listdir(path))]
        else:
            items = [(name, name)]
        for item, rel in items:
            if rel in skip:
                continue
            stage = work_stage(item)
            changes[stage] = max(changes.get(stage, 0.0), newest(folder / rel))
    return changes


def read_feature(short: str, name: str, disk: Disk) -> Feature:
    paths = stage_paths(short)
    changed = [disk.changed(path) for path in paths]
    for stage, path in helper_paths(short):
        changed[stage] = max(changed[stage], newest(disk.root / path))
    coded = code_exists(short, disk)
    committed = [disk.committed(path) for path in paths]
    committed[3] = committed[3] and coded
    first_open = committed.index(False) if False in committed else None
    skip = SCRATCH_SKIP.get(short, frozenset())
    for stage, when in scratch_changes(disk.scratch / short, skip).items():
        target = first_open if stage is None else stage
        if target is not None:
            changed[target] = max(changed[target], when)
    states = []
    for stage, path in enumerate(paths):
        if committed[stage]:
            states.append("done")
        elif coded if stage == 3 else disk.exists(path):
            states.append("checking")
        else:
            states.append("working" if disk.recent(changed[stage]) else "none")
    # A committed stage is finished: its file is new, not being worked on.
    live = [
        stage for stage in range(len(paths)) if not committed[stage] and disk.recent(changed[stage])
    ]
    active = max(live, key=lambda stage: changed[stage]) if live else None
    return Feature(short, name, tuple(states), active)


def load_state(path: Path) -> tuple[dict, str]:
    """The hand-kept notes, and a sentence for the page when they cannot be read."""
    try:
        data = json.loads(path.read_text("utf-8"))
    except FileNotFoundError:
        data = None
    except (OSError, ValueError):
        return {}, NO_NOTES.format("could not be read")
    if not isinstance(data, dict):
        return {}, NO_NOTES.format("are missing")
    return data, ""


NO_NOTES = (
    "The hand-kept notes {}, so the steps below show only what the files can tell and the "
    "decisions are not listed."
)


def today_lines(features_md: Path) -> dict[str, int]:
    """Today's lines for each entry of the feature map's first section."""
    try:
        text = features_md.read_text("utf-8")
    except OSError:
        return {}
    section = text.split("\n## 1.", 1)[-1].split("\n## 2.", 1)[0]
    found = re.findall(r"^\| `([a-z0-9-]+)` \|.*?\*\*([\d,]+)\*\* in ", section, flags=re.M)
    return {entry: int(count.replace(",", "")) for entry, count in found}


def code_lines(root: Path, rel: str) -> int:
    """Lines of a feature's code: every file in its folder, or the core's own files."""
    if rel == CORE_CODE:
        files = list(root.glob(rel))
    else:
        files = [
            Path(parent, name)
            for parent, _, names in os.walk(root / rel)
            for name in names
            if name not in IGNORED_NAMES and not name.endswith(".pyc")
        ]
    total = 0
    for path in files:
        try:
            total += path.read_bytes().count(b"\n")
        except OSError:
            continue
    return total


# ---------------------------------------------------------------------------------------------
# Working out what to say


def as_dict(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def as_text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def tally(features: list[Feature], stage: int) -> Count:
    done = sum(1 for feature in features if feature.states[stage] == "done")
    checking = sum(1 for feature in features if feature.states[stage] == "checking")
    extra = f"{checking} more being checked" if checking else ""
    return Count(STAGES[stage][0], done, len(features), extra)


def started(features: list[Feature]) -> bool:
    return any(state != "none" for feature in features for state in feature.states[2:])


def build_steps(features: list[Feature], disk: Disk, state: dict) -> tuple[Step, ...]:
    core = [feature for feature in features if feature.short in CORE_STEP]
    rest = [feature for feature in features if feature.short not in CORE_STEP]
    core_open = [feature for feature in core if feature.short != "switchback"]
    saved, method = tally(features, 0), tally(features, 1)
    core_count, rest_count = tally(core, 4), tally(rest, 4)
    core_count = Count("Rebuilt and checked", core_count.done, core_count.total, core_count.extra)
    rest_count = Count("Rebuilt and checked", rest_count.done, rest_count.total, rest_count.extra)
    setup = all(disk.committed(f"pilot/{name}.md") for name in ("REBUILD", "RECIPE", "FEATURES"))
    any_start = any(state != "none" for feature in features for state in feature.states[:2])
    api_started = disk.exists("pilot/API.md") or disk.recent(newest(disk.scratch / "api"))

    def progress(counts: tuple[Count, ...], *, begun: bool) -> str:
        if all(count.total and count.done == count.total for count in counts):
            return "done"
        return "in_progress" if begun else "waiting"

    derived: tuple[tuple[str, tuple[Count, ...]], ...] = (
        ("done" if setup else "in_progress", ()),
        (progress((saved, method), begun=any_start), (saved, method)),
        ("in_progress" if api_started else "waiting", ()),
        (progress((core_count,), begun=started(core_open)), (core_count,)),
        (progress((rest_count,), begun=started(rest)), (rest_count,)),
        ("waiting", ()),
        ("waiting", ()),
    )
    kept = as_dict(state.get("steps"))
    steps = []
    for index, (status, counts) in enumerate(derived):
        entry = as_dict(kept.get(str(index + 1)))
        said = entry.get("status")
        # The notes can move a step forward where files cannot show it; they never hold one back.
        if said in STEP_RANK and STEP_RANK[said] > STEP_RANK[status]:
            status = said
        steps.append(Step(index + 1, STEP_TEXT[index], status, counts, as_text(entry.get("note"))))
    return tuple(steps)


def doing(feature: Feature) -> str:
    """What is being done to a feature right now, in plain words; empty when nothing is."""
    if feature.active is None:
        return ""
    stage = STAGES[feature.active]
    return stage[3] if feature.states[feature.active] == "checking" else stage[2]


def build_working(features: list[Feature], disk: Disk) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """What is being done right now, with the features it is being done to."""
    phrases = [phrase for stage in STAGES for phrase in stage[2:]]
    rows = [
        (phrase, tuple(feature.name for feature in features if doing(feature) == phrase))
        for phrase in phrases
    ]
    rows = [row for row in rows if row[1]]
    api_change = max(newest(disk.root / "pilot/API.md"), newest(disk.scratch / "api"))
    if disk.recent(api_change):
        rows.append(("designing the new API", ()))  # the work of step 3, not of one feature
    return tuple(rows)


def build_sizes(features: list[Feature], disk: Disk, state: dict) -> tuple[SizeRow, ...]:
    """Today's lines against rebuilt lines, for features whose code exists."""
    map_lines = today_lines(disk.root / "pilot/FEATURES.md")
    kept = {
        short: lines
        for short, lines in as_dict(state.get("today_lines")).items()
        if isinstance(lines, int) and not isinstance(lines, bool)
    }
    entries: dict[str, list[Feature]] = {}
    for feature in features:
        entries.setdefault(map_entry(feature.short), []).append(feature)
    rows = []
    for entry, parts in entries.items():
        rebuilt = {
            part.short: code_lines(disk.root, stage_paths(part.short)[3])
            for part in parts
            if code_exists(part.short, disk)
        }
        measured = [part for part in parts if part.short in kept]
        rows += [
            SizeRow(part.name, kept[part.short], rebuilt[part.short])
            for part in measured
            if part.short in rebuilt
        ]
        shared = [part for part in parts if part.short not in kept]
        shared_built = [part for part in shared if part.short in rebuilt]
        if not shared_built:
            continue
        # The map counts an entry whole. Where a part has its own measurement, the others' share
        # is not worked out by subtraction: the two were not measured the same way.
        today = None if measured else map_lines.get(entry)
        note = ""
        if len(shared_built) < len(shared):
            note = f"{len(shared_built)} of {len(shared)} parts built so far"
        name = " and ".join(part.name for part in shared)
        lines = sum(rebuilt[part.short] for part in shared_built)
        rows.append(SizeRow(name, today, lines, note))
    return tuple(rows)


def map_entry(short: str) -> str:
    return MAP_ENTRY.get(short, short.replace("_", "-"))


def build_decisions(state: dict) -> dict[str, tuple[tuple[str, bool], ...]]:
    """The three lists of decisions. Only an item under "still yours" can wait on the owner."""
    lists = {}
    for key, *_ in DECISIONS:
        items = state.get(key)
        rows = []
        for item in items if isinstance(items, list) else ():
            entry = item if isinstance(item, dict) else {"text": item}
            if as_text(entry.get("text")):
                pending = key == "still_yours" and entry.get("pending") is True
                rows.append((as_text(entry.get("text")), pending))
        lists[key] = tuple(rows)
    return lists


def number_of(count: int, one: str, many: str) -> str:
    return f"{count} {one if count == 1 else many}"


def build_sentences(steps: tuple[Step, ...], working: int, waiting: int) -> tuple[str, str]:
    current = next((step for step in steps if step.status != "done"), None)
    saved, method = steps[1].counts
    if current is None:
        first = "All seven steps are done: the rebuilt package has replaced today's."
    else:
        what = STEP_NOW[current.number - 1].format(
            saved=saved.done,
            total=saved.total,
            core=steps[3].counts[0].done,
            core_total=steps[3].counts[0].total,
            rest=steps[4].counts[0].done,
            rest_total=steps[4].counts[0].total,
        )
        if working:
            verb = "is" if working == 1 else "are"
            noun = "" if current.number == 2 else (" feature" if working == 1 else " features")
            tail = f", and {working}{noun} {verb} being worked on now."
        else:
            tail = "; nothing has changed in the last ten minutes."
        first = f"Step {current.number} of 7: {what}{tail}"
    parts = []
    if current is not None and current.number == 2:
        parts.append(f"The method is written down for {method.done} of {method.total}.")
    if waiting:
        verb = "is" if waiting == 1 else "are"
        parts.append(f"{number_of(waiting, 'decision', 'decisions')} {verb} waiting on you.")
    return first, " ".join(parts)


def read_page(root: Path, scratch: Path, state_path: Path) -> Page:
    disk = Disk(root, scratch, tracked_files(root), time.time())
    state, problem = load_state(state_path)
    groups = tuple(
        (title, tuple(read_feature(short, name, disk) for short, name in members))
        for title, members in GROUPS
    )
    features = [feature for _, members in groups for feature in members]
    steps = build_steps(features, disk, state)
    working = build_working(features, disk)
    decisions = build_decisions(state)
    waiting = sum(1 for _, pending in decisions["still_yours"] if pending)
    busy = sum(1 for feature in features if feature.active is not None)
    return Page(
        built=disk.now,
        sentences=build_sentences(steps, busy, waiting),
        note=as_text(state.get("note")),
        problem=problem,
        steps=steps,
        working=working,
        groups=groups,
        decisions=decisions,
        sizes=build_sizes(features, disk, state),
    )


# ---------------------------------------------------------------------------------------------
# Writing the page

CSS = """
:root{color-scheme:light dark;--bg:#fff;--fg:#1c2024;--mut:#57606a;--line:#d8dde3;--card:#f4f6f8;
--done:#1a7f37;--chk:#0b62c4;--work:#9a5b00;--none:#98a1ab;--warn-bg:#fff1cc;--warn-fg:#5c3d00}
@media (prefers-color-scheme:dark){:root{--bg:#0f1317;--fg:#e8ecf0;--mut:#a3adb8;--line:#2b333c;
--card:#181e25;--done:#46c263;--chk:#6cb0ff;--work:#e3aa3d;--none:#6c7783;--warn-bg:#3b2d08;
--warn-fg:#ffdb8f}}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%;text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);
font:17px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
main{max-width:640px;margin:0 auto;padding:16px 16px 56px;overflow-wrap:anywhere}
h1{font-size:22px;line-height:1.3;margin:4px 0 10px;font-weight:700}
h2{font-size:20px;margin:36px 0 10px;padding-top:14px;border-top:1px solid var(--line)}
h3{font-size:16px;margin:22px 0 2px;color:var(--mut);font-weight:600}
p{margin:0 0 10px}
a{color:var(--chk)}
code{font:inherit;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.92em}
.eyebrow,.updated,.sub,.hint{color:var(--mut);font-size:16px}
.eyebrow{margin:0}
.warn{background:var(--warn-bg);color:var(--warn-fg);padding:10px 12px;border-radius:8px}
.note{background:var(--card);padding:10px 12px;border-radius:8px}
.m{flex:none;display:inline-block;width:18px;height:18px;border-radius:50%;position:relative;
vertical-align:-3px}
.m-done{background:var(--done)}
.m-done::after{content:"";position:absolute;left:6px;top:3px;width:5px;height:9px;
border:solid var(--bg);border-width:0 2px 2px 0;transform:rotate(45deg)}
.m-checking{border:2px solid var(--chk);
background:linear-gradient(90deg,var(--chk) 50%,transparent 50%)}
.m-working{border:2px solid var(--work)}
.m-working::after{content:"";position:absolute;left:4px;top:4px;width:6px;height:6px;
border-radius:50%;background:var(--work)}
.m-none{border:1.5px solid var(--none);opacity:.75}
.w-done{color:var(--done)}.w-checking{color:var(--chk)}.w-working{color:var(--work)}
.w-none{color:var(--mut)}
ol.steps,ul.plain,ol.asks{list-style:none;margin:0;padding:0}
ol.steps li{display:flex;gap:12px;padding:12px 0;border-bottom:1px solid var(--line)}
ol.steps li:last-child{border-bottom:0}
ol.steps .m{margin-top:3px}
ol.steps p{margin:0 0 4px}
.status{font-weight:600;font-size:16px}
.count{margin:8px 0 2px}
.count b{font-weight:600}
.bar{height:6px;border-radius:3px;background:var(--line);margin:4px 0 2px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--done);border-radius:3px}
ul.plain li{padding:8px 0;border-bottom:1px solid var(--line)}
ul.plain li:last-child{border-bottom:0}
details.names summary{cursor:pointer}
details.names p{margin:8px 0 0;color:var(--mut)}
ul.legend{list-style:none;margin:0 0 6px;padding:0;display:grid;grid-template-columns:1fr 1fr;
gap:6px 12px;font-size:16px}
.cols,.feat summary{display:grid;grid-template-columns:minmax(0,1fr) 150px;align-items:center;
column-gap:8px}
.cols{position:sticky;top:0;z-index:1;background:var(--bg);border-bottom:1px solid var(--line);
padding:8px 0 6px;align-items:end;color:var(--mut);font-size:16px}
.marks{display:grid;grid-template-columns:repeat(5,30px);justify-items:center;align-items:center}
.cols .marks span{writing-mode:vertical-rl;transform:rotate(180deg);font-size:13px;
line-height:1;white-space:nowrap}
.feat{border-bottom:1px solid var(--line)}
.feat summary{list-style:none;cursor:pointer;padding:11px 0;min-height:46px}
.feat summary::-webkit-details-marker{display:none}
.fname::after{content:"\\00A0\\203A";color:var(--none)}
.feat[open] .fname::after{content:"\\00A0\\2039"}
.feat dl{margin:0 0 12px;padding:10px 12px;background:var(--card);border-radius:8px}
.feat dl div{display:flex;justify-content:space-between;gap:12px;padding:3px 0}
.feat dt{color:var(--mut)}
.feat dd{margin:0;text-align:right;font-weight:600}
.pending{display:block;font-weight:600}
table{border-collapse:collapse;width:100%}
th,td{text-align:left;padding:8px 0;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:16px;color:var(--mut);font-weight:600}
th.n,td.n{text-align:right;padding-left:12px;white-space:nowrap;font-variant-numeric:tabular-nums}
td small{display:block;color:var(--mut);font-size:14px}
details.howto{margin-top:36px;border-top:1px solid var(--line);padding-top:14px}
details.howto summary{font-weight:600;cursor:pointer;padding:6px 0}
details.howto ul{padding-left:20px;margin:8px 0 0}
details.howto li{margin-bottom:8px}
"""

SCRIPT = """
(function(){
var main=document.querySelector('main');
function show(){
  var secs=Date.now()/1000-Number(main.dataset.built),mins=Math.floor(secs/60);
  var age=document.getElementById('age'),stale=document.getElementById('stale');
  if(age){age.textContent=mins<1?'(just now)':'('+mins+' min ago)';}
  if(stale){stale.hidden=secs<180;}
}
function refresh(){
  fetch(location.pathname+'?t='+Date.now(),{cache:'no-store'}).then(function(r){
    if(!r.ok){throw new Error('unavailable');}
    return r.text();
  }).then(function(text){
    var next=new DOMParser().parseFromString(text,'text/html').querySelector('main');
    if(!next||next.dataset.built===main.dataset.built){return;}
    if(next.dataset.look!==main.dataset.look){location.reload();return;}
    var open=[].map.call(main.querySelectorAll('details[open]'),function(d){return d.id;});
    main.innerHTML=next.innerHTML;
    main.dataset.built=next.dataset.built;
    open.forEach(function(id){var d=id&&document.getElementById(id);if(d){d.open=true;}});
    show();
  }).catch(function(){show();});
}
show();
setInterval(show,15000);
setInterval(refresh,60000);
document.addEventListener('visibilitychange',function(){if(!document.hidden){refresh();}});
})();
"""


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def rich(text: str) -> str:
    """Escaped text, with `backticked` words as code."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", esc(text))


def mark(state: str) -> str:
    return f'<span class="m m-{state}" role="img" aria-label="{STATE_WORDS[state]}"></span>'


def html_count(count: Count) -> str:
    share = 100 * count.done / count.total if count.total else 0
    extra = f' <span class="sub">({esc(count.extra)})</span>' if count.extra else ""
    return (
        f'<div class="count">{esc(count.label)}: <b>{count.done} of {count.total}</b>{extra}'
        f'<div class="bar"><i style="width:{share:.1f}%"></i></div></div>'
    )


def html_steps(steps: tuple[Step, ...]) -> str:
    rows = []
    for step in steps:
        state = STEP_MARKS[step.status]
        note = f'<p class="sub">{rich(step.note)}</p>' if step.note else ""
        rows.append(
            f"<li>{mark(state)}<div><p><b>{step.number}.</b> {esc(step.text)}</p>"
            f'<p class="status w-{state}">{STEP_WORDS[step.status]}</p>{note}'
            f"{''.join(html_count(count) for count in step.counts)}</div></li>"
        )
    return f'<ol class="steps">{"".join(rows)}</ol>'


def sentence_case(text: str) -> str:
    return text[:1].upper() + text[1:]


def html_working(working: tuple[tuple[str, tuple[str, ...]], ...]) -> str:
    if not working:
        return "<p>Nothing has changed in the last ten minutes.</p>"
    rows = []
    for phrase, names in working:
        title = f"<b>{esc(sentence_case(phrase))}</b>"
        if not names:
            rows.append(f"<li>{title}</li>")
            continue
        title += f" ({len(names)})"
        listed = esc(NAME_GAP.join(names))
        if len(names) > FOLD_OVER:  # a long list is in the marks below; keep it one tap away
            rows.append(
                f'<li><details class="names" id="w-{re.sub(r"[^a-z]+", "-", phrase.lower())}">'
                f"<summary>{title}</summary>"
                f"<p>{listed}</p></details></li>"
            )
        else:
            rows.append(f"<li>{title}<br>{listed}</li>")
    return f'<ul class="plain">{"".join(rows)}</ul>'


def html_feature(feature: Feature) -> str:
    marks = "".join(mark(state) for state in feature.states)
    lines = [
        f'<div><dt>{esc(STAGES[stage][0])}</dt><dd class="w-{state}">{STATE_WORDS[state]}</dd></div>'
        for stage, state in enumerate(feature.states)
    ]
    if doing(feature):
        lines.append(f"<div><dt>Right now</dt><dd>{esc(sentence_case(doing(feature)))}</dd></div>")
    return (
        f'<details class="feat" id="f-{feature.short}"><summary>'
        f'<span class="fname">{esc(feature.name)}</span><span class="marks">{marks}</span>'
        f"</summary><dl>{''.join(lines)}</dl></details>"
    )


def html_features(page: Page) -> str:
    legend = "".join(
        f"<li>{mark(state)} {STATE_WORDS[state]}</li>"
        for state in ("done", "checking", "working", "none")
    )
    columns = "".join(f"<span>{esc(stage[1])}</span>" for stage in STAGES)
    parts = [
        f'<ul class="legend">{legend}</ul>',
        '<p class="hint">Tap a feature to read its five stages in words.</p>',
        f'<div class="cols" aria-hidden="true"><span>Feature</span>'
        f'<span class="marks">{columns}</span></div>',
    ]
    for title, members in page.groups:
        parts.append(f"<h3>{esc(title)}</h3>")
        parts.extend(html_feature(feature) for feature in members)
    return "".join(parts)


def html_decisions(page: Page) -> str:
    """One section per list of decisions; a list with nothing in it is left out."""
    sections = []
    flag = f'<span class="pending w-working">{PENDING}</span>'
    for key, anchor, title, hint in DECISIONS:
        if not page.decisions[key]:
            continue
        rows = "".join(
            f"<li>{rich(text)}{flag if pending else ''}</li>"
            for text, pending in page.decisions[key]
        )
        under = f'<p class="hint">{esc(hint)}</p>' if hint else ""
        sections.append(
            f'<section id="{anchor}"><h2>{esc(title)}</h2>{under}'
            f'<ul class="plain">{rows}</ul></section>'
        )
    return "".join(sections)


def percent(row: SizeRow) -> str:
    if row.note or not row.today:
        return ""
    return f"{100 * row.rebuilt / row.today:.0f}% of today's"


def size_rows(sizes: tuple[SizeRow, ...]) -> list[SizeRow]:
    rows = list(sizes)
    if len(rows) > 1 and all(row.today is not None for row in rows):
        note = "" if not any(row.note for row in rows) else "some parts not built yet"
        total = sum(row.today or 0 for row in rows)
        rows.append(SizeRow("All of the above", total, sum(row.rebuilt for row in rows), note))
    return rows


def html_sizes(sizes: tuple[SizeRow, ...]) -> str:
    if not sizes:
        return "<p>No feature has rebuilt code yet.</p>"
    rows = []
    for row in size_rows(sizes):
        note = f"<small>{esc(row.note)}</small>" if row.note else ""
        share = f"<small>{percent(row)}</small>" if percent(row) else ""
        today = "not known" if row.today is None else f"{row.today:,}"
        rows.append(
            f'<tr><td>{esc(row.name)}{note}</td><td class="n">{today}</td>'
            f'<td class="n">{row.rebuilt:,}{share}</td></tr>'
        )
    return (
        '<table><thead><tr><th>Feature</th><th class="n">Today\'s lines</th>'
        f'<th class="n">Rebuilt lines</th></tr></thead><tbody>{"".join(rows)}</tbody></table>'
    )


HOW_TO_READ = (
    "The five stages of a feature: results saved (what today's package returns for a script of "
    "its public calls), method written (the method, proven by recomputing those results from "
    "the note alone), tests (comparisons with today's results), code (the feature rebuilt on "
    "the small core), checked (an independent review and a result page).",
    "Done means the piece has been re-run and committed. Being checked means it is written and "
    "waiting for that re-run. In progress means something for that stage changed in the last "
    "ten minutes.",
    "Not started also covers a stage begun earlier with nothing written for ten minutes, so a "
    "mark can go from in progress back to empty when work pauses.",
    "The marks, the counts and the sizes are read from the files every minute. Steps 1, 3, 6 "
    "and 7, the notes under the steps and the lists of decisions are kept by hand at milestones.",
)


def render_html(page: Page) -> str:
    clock = time.strftime("%H:%M", time.localtime(page.built))
    look = zlib.crc32((CSS + SCRIPT).encode("utf-8"))
    first, second = page.sentences
    second_html = esc(second)
    if "waiting on you" in second:
        ask = second.rsplit(". ", 1)[-1]
        second_html = second_html.replace(esc(ask), f'<a href="#yours">{esc(ask)}</a>')
    second_html = f"<p>{second_html}</p>" if second else ""
    notes = ""
    if page.problem:
        notes += f'<p class="warn">{esc(page.problem)}</p>'
    if page.note:
        notes += f'<p class="note">{rich(page.note)}</p>'
    how = "".join(f"<li>{esc(line)}</li>" for line in HOW_TO_READ)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Rebuild progress</title>
<noscript><meta http-equiv="refresh" content="60"></noscript>
<style>{CSS}</style>
</head>
<body>
<main data-built="{page.built:.0f}" data-look="{look}">
<p class="eyebrow">Rebuilding increment</p>
<h1>{esc(first)}</h1>
{second_html}
<p class="sub">{esc(HOME_LINE)}</p>
<p class="updated">Updated {clock} <span id="age"></span></p>
<p class="warn" id="stale" hidden>This page has stopped updating. The numbers below are from
{clock} and may be out of date.</p>
{notes}
<section id="steps"><h2>The approach in seven steps</h2>{html_steps(page.steps)}</section>
<section id="now"><h2>Being worked on right now</h2>{html_working(page.working)}</section>
<section id="features"><h2>Every feature</h2>{html_features(page)}</section>
{html_decisions(page)}
<section id="size"><h2>Size so far</h2>{html_sizes(page.sizes)}</section>
<details class="howto" id="howto"><summary>How to read this page</summary><ul>{how}</ul></details>
</main>
<script>{SCRIPT}</script>
</body>
</html>
"""


def md_steps(steps: tuple[Step, ...]) -> list[str]:
    lines = []
    for step in steps:
        lines.append(f"{step.number}. **{STEP_WORDS[step.status]}.** {step.text}")
        if step.note:
            lines.append(f"   {step.note}")
        for count in step.counts:
            extra = f" ({count.extra})" if count.extra else ""
            lines.append(f"   - {count.label}: {count.done} of {count.total}{extra}")
    return lines


def md_sizes(sizes: tuple[SizeRow, ...]) -> list[str]:
    if not sizes:
        return ["No feature has rebuilt code yet."]
    lines = ["| Feature | Today's lines | Rebuilt lines |", "|---|---:|---:|"]
    for row in size_rows(sizes):
        name = f"{row.name} ({row.note})" if row.note else row.name
        today = "not known" if row.today is None else f"{row.today:,}"
        share = f" ({percent(row)})" if percent(row) else ""
        lines.append(f"| {name} | {today} | {row.rebuilt:,}{share} |")
    return lines


def render_markdown(page: Page) -> str:
    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(page.built))
    legend = ", ".join(
        f"`{STATE_SIGNS[state]}` {STATE_WORDS[state].lower()}"
        for state in ("done", "checking", "working", "none")
    )
    order = ", ".join(stage[0].lower() for stage in STAGES)
    lines = ["# Rebuild progress", "", f"**{page.sentences[0]}** {page.sentences[1]}".rstrip(), ""]
    lines += [HOME_LINE, "", f"Updated {stamp}. This file is rewritten every minute.", ""]
    for extra in (page.problem, page.note):
        if extra:
            lines += [f"> {extra}", ""]
    lines += ["## The approach in seven steps", "", *md_steps(page.steps), ""]
    lines += ["## Being worked on right now", ""]
    if page.working:
        for phrase, names in page.working:
            title = sentence_case(phrase)
            listed = f" ({len(names)}):** {NAME_GAP.join(names)}" if names else "**"
            lines.append(f"- **{title}{listed}")
    else:
        lines.append("Nothing has changed in the last ten minutes.")
    lines += ["", "## Every feature", "", f"Five marks for each feature, in this order: {order}."]
    lines += ["", f"{legend}.", ""]
    for title, members in page.groups:
        lines += [f"### {title}", "", "| Feature | Stages |", "|---|---|"]
        for feature in members:
            signs = " ".join(STATE_SIGNS[state] for state in feature.states)
            lines.append(f"| {feature.name} | {signs} |")
        lines.append("")
    for key, _, title, hint in DECISIONS:
        if not page.decisions[key]:
            continue
        lines += [f"## {title}", "", *([hint, ""] if hint else [])]
        lines += [
            f"- {text}{f' **{PENDING}.**' if pending else ''}"
            for text, pending in page.decisions[key]
        ]
        lines.append("")
    lines += ["## Size so far", "", *md_sizes(page.sizes), ""]
    lines += ["## How to read this page", "", *(f"- {line}" for line in HOW_TO_READ), ""]
    return "\n".join(lines)


def replace_file(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.new")
    temporary.write_text(text, "utf-8")
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("out", type=Path, help="directory to write index.html and PROGRESS.md")
    parser.add_argument("--root", type=Path, default=here.parents[1], help="the worktree")
    parser.add_argument(
        "--scratch",
        type=Path,
        default=Path.home() / ".local/share/increment-rebuild",
        help="directory holding one scratch folder per feature",
    )
    parser.add_argument("--state", type=Path, default=here / "state.json")
    args = parser.parse_args(argv)
    page = read_page(args.root.resolve(), args.scratch.resolve(), args.state)
    pages = {"index.html": render_html(page), "PROGRESS.md": render_markdown(page)}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in pages.items():
        replace_file(args.out / name, text)
    print(page.sentences[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
