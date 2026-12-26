"""Build the rebuild progress page (index.html) and its Markdown twin (PROGRESS.md).

Usage: build.py OUT [--root WORKTREE] [--code FOLDER] [--state FILE]

Whether a feature's results, method and code exist, and all line counts, are read from the files.
Whether it is compared, reviewed and on the main branch comes from state.json beside this script,
as do the lists of decisions. Notes that cannot be read fail the build, so the last good page
stays. On success the two files are replaced atomically and the first sentence is printed.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

# Group title, then (short name, name on the page) of each feature.
GROUPS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "Your main features",
        (
            ("cuped", "CUPED and CUPAC"),
            ("heterogeneity", "Meta-analysis across segments"),
            ("switchback", "Switchbacks, analysis"),
            ("sbplan", "Switchbacks, sizing"),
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
            ("specification", "Experiment specification"),
            ("store", "Saved runs"),
            ("dashboard", "Dashboard"),
        ),
    ),
)

# Where each feature's code is, below the new package's folder. A leading "-" leaves a path out.
CODE: dict[str, str] = {
    "cuped": "cuped/",
    "heterogeneity": "heterogeneity/",
    "switchback": "switchback/ -switchback/planning/ -switchback/warehouse.py",
    "sbplan": "switchback/planning/",
    "sb_warehouse": "switchback/warehouse.py",
    "cate_targeting": "observational/targeting/",
    "plain": "compare.py reading.py unit_table.py table_checks.py columns.py summary.py moments.py "
    "numerics.py metrics.py design.py cells.py analysis.py result.py tables.py errors.py words.py",
    "decisions": "plan.py",
    "planning": "planning.py pilot.py closed_form.py",
    "conversion_exact": "exact.py exact_power.py",
    "segments": "segments.py",
    "days": "days.py",
    "srm_health": "health.py sample_ratio.py",
    "quantile": "quantiles.py",
    "winsor": "reading.py",
    "bayes": "bayes.py",
    "sequential": "sequential/ -sequential/sizing.py",
    "sequential_sizing": "sequential/sizing.py",
    "encouragement": "encouragement.py",
    "observational": "observational/ -observational/targeting/",
    "logged_policy": "logged_policy.py",
    "custom_comparisons": "statistics.py",
    "overlap": "overlap.py",
    "sitewide": "sitewide.py warehouse/site.py",
    "assignment": "assignment.py",
    "warehouse_defs": "warehouse/definitions.py warehouse/files.py",
    "warehouse_reader": "warehouse/ stored.py -warehouse/definitions.py -warehouse/files.py "
    "-warehouse/site.py",
    "specification": "spec.py",
    "store": "store.py",
    "dashboard": "dashboard/",
}
INSIDE_PLAIN = "winsor"  # its few lines are in the plain A/B test's reader, and counted there

STAGES = (
    "Today's results saved",
    "Method written down",
    "Code written",
    "Compared with today's package",
    "Reviewed by someone who did not write it",
    "On the main branch",
)
SAVED, METHOD, CODED, COMPARED, REVIEWED, LANDED = range(6)
# How far a feature is, by the last stage it has finished.
REACHED = (
    "Today's results saved",
    "Method written down",
    "Written",
    "Compared with today's",
    "Reviewed",
    "On the main branch",
)
# What "reviewed" may say in state.json: the state of the stage, its words, and the row's words.
REVIEWS: dict[object, tuple[str, str, str]] = {
    True: ("done", "Done", ""),
    "fixing": ("part", "Done, last fixes running", "Reviewed, last fixes running"),
    "again": ("part", "To be reviewed once more", "To be reviewed once more"),
    False: ("open", "Not yet", ""),
}
STATE_WORDS = {"done": "Done", "part": "Nearly done", "open": "Not yet"}
STATE_SIGNS = {"done": "✓", "part": "◐", "open": "○"}

STEP_TEXT = (
    "Set up: the rules, the recipe and the map of features.",
    "Save what today's package does for every feature, and write each method down.",
    "Design the new API from the user's side.",
    "Rebuild the plain A/B test as the shared core, and finish switchbacks.",
    "Rebuild the other features.",
    "Put the new package on the main branch, beside today's.",
    "The switch-over: the new package replaces today's.",
)
STEP_WORDS = {
    "done": "Done",
    "nearly": "Done but for the last fixes",
    "in_progress": "In progress",
    "next": "Next",
    "waiting": "Waiting",
    "yours": "Yours to decide",
}
STEP_MARKS = {"done": "done", "nearly": "part", "in_progress": "part"}  # any other: open
CORE_STEP = ("plain", "switchback", "sbplan", "sb_warehouse")

UNCHANGED = (
    "Where answers differ, today's are wrong or a change was made on purpose; each is written "
    "down. Nothing you use changes until the switch-over."
)
ANSWER_HINT = "Answer in the chat, by number."
HOW_TO_READ = (
    "The page is rebuilt every minute. The first three stages of a feature and all line counts "
    "are read from the files; the last three stages, the steps and the lists of decisions are "
    "kept by hand.",
    "Compared means: run against the saved results of today's package, with the differences "
    "listed.",
    "The page lives in the Orca workspace 'Rebuild progress'.",
)
NAME_GAP = " · "  # feature names contain commas
IGNORED_NAMES = frozenset({"__pycache__", ".DS_Store"})


@dataclass(frozen=True)
class Feature:
    short: str
    name: str
    states: tuple[str, ...]  # one of STATE_WORDS per stage
    review: str  # the words for the review stage
    status: str  # how far it is, in a few words
    note: str


@dataclass(frozen=True)
class Step:
    number: int
    text: str
    status: str
    note: str


@dataclass(frozen=True)
class SizeRow:
    name: str
    today: int
    rebuilt: int | None
    note: str = ""


@dataclass(frozen=True)
class Page:
    built: float
    sentence: str
    note: str
    waiting: tuple[str, ...]
    better: tuple[tuple[str, str], ...]
    steps: tuple[Step, ...]
    groups: tuple[tuple[str, tuple[Feature, ...]], ...]
    dropped: tuple[tuple[str, str], ...]
    sizes: tuple[SizeRow, ...]
    total: tuple[int, int]
    being_decided: tuple[str, ...]
    later: tuple[str, ...]
    decided: tuple[str, ...]

    @property
    def features(self) -> tuple[Feature, ...]:
        return tuple(feature for _, members in self.groups for feature in members)


# ---------------------------------------------------------------------------------------------
# Reading the files


def files_below(path: Path) -> list[Path]:
    """The file itself, or every file inside a folder except what running the code leaves."""
    if path.is_file():
        return [path]
    return [
        Path(parent, name)
        for parent, _, names in os.walk(path)
        for name in names
        if name not in IGNORED_NAMES and not name.endswith(".pyc")
    ]


def count_lines(files: set[Path]) -> int:
    return sum(path.read_bytes().count(b"\n") for path in files)


def code_files(short: str, code: Path) -> set[Path]:
    """The files of a feature's code that are there now; a file being split may be missing."""
    found: set[Path] = set()
    left_out: set[Path] = set()
    for part in CODE[short].split():
        files = files_below(code / part.removeprefix("-"))
        (left_out if part.startswith("-") else found).update(files)
    return found - left_out


def read_feature(short: str, name: str, root: Path, kept: dict, *, coded: bool) -> Feature:
    review_state, review, review_status = REVIEWS[kept["reviewed"]]
    done = (
        (root / f"pilot/cases/{short}_old.json.xz").is_file(),
        method_file(short, root).is_file(),
        coded,
        kept["compared"],
        review_state == "done",
        kept["landed"],
    )
    states = ["done" if stage else "open" for stage in done]
    states[REVIEWED] = review_state
    reached = [words for words, stage in zip(REACHED, done, strict=True) if stage]
    status = review_status or (reached[-1] if reached else "Not started")
    return Feature(short, name, tuple(states), review, status, kept.get("note", ""))


def method_file(short: str, root: Path) -> Path:
    if short == "switchback":  # written before the features had folders
        return root / "pilot/switchback-method.md"
    return root / f"pilot/features/{short}/method.md"


def today_lines(features_md: Path) -> tuple[dict[str, int], int]:
    """Today's lines of each feature, and of the whole package, from the feature map."""
    text = features_md.read_text("utf-8")
    section = text.split("\n## 3.", 1)[1].split("\n## 4.", 1)[0]
    rows = re.findall(r"^\| `([a-z0-9_-]+)` \| ([\d,]+) \|", section, flags=re.M)
    whole = re.search(r"\*\*([\d,]+) lines\*\*", text)
    if whole is None:
        raise ValueError("the feature map no longer gives the size of today's package")
    lines: dict[str, int] = {}
    for name, count in rows:  # the order of work comes first and has each part on its own row
        lines.setdefault(name.replace("-", "_"), int(count.replace(",", "")))
    return lines, int(whole[1].replace(",", ""))


# ---------------------------------------------------------------------------------------------
# Working out what to say


def number_of(count: int, one: str, many: str) -> str:
    return f"{count} {one if count == 1 else many}"


def listed(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def build_sentence(features: list[Feature], waiting: int, *, switched: bool) -> str:
    if switched:
        return "The new package has replaced today's."
    total = len(features)
    written = sum(f.states[CODED] == f.states[COMPARED] == "done" for f in features)
    reviewed = sum(f.review != REVIEWS[False][1] for f in features)
    fixing = sum(f.review == REVIEWS["fixing"][1] for f in features)
    again = sum(f.review == REVIEWS["again"][1] for f in features)
    reviewed -= again
    first = total - reviewed - again
    everything = f"All {total}" if written == total else f"{written} of {total}"
    parts = [
        f"{everything} features are written and give today's answers",
        f"{'all' if reviewed == total else reviewed} are reviewed by someone else",
    ]
    left = [f"{total - written} to write"] if written < total else []
    left += [f"a first review of {first}"] if first else []
    left += [f"fixes in {fixing}"] if fixing else []
    left += [f"a second review of {again}"] if again else []
    if any(feature.states[LANDED] != "done" for feature in features):
        left.append("the move to the main branch")
    if left:
        verb = "is" if len(left) == 1 else "are"
        parts.append(f"{listed(left)} {verb} left before they can replace today's package")
    else:
        parts.append("only the switch-over is left")
    if waiting:
        verb = "waits" if waiting == 1 else "wait"
        parts.append(f"{number_of(waiting, 'decision', 'decisions')} {verb} for you")
    return "; ".join(parts) + "."


def rebuild_step(features: list[Feature]) -> tuple[str, str]:
    """The status of a rebuilding step, and what is left of it."""
    unwritten = [f.name for f in features if f.states[COMPARED] != "done"]
    left = [("Still to write or compare", unwritten)]
    for value, title in (
        ("fixing", "Last fixes"),
        ("again", "Second review"),
        (False, "First review"),
    ):
        names = [f.name for f in features if f.review == REVIEWS[value][1]]
        left.append((title, names))
    note = "\n".join(f"{title}: {NAME_GAP.join(names)}" for title, names in left if names)
    return ("in_progress" if unwritten else "nearly" if note else "done"), note


def build_steps(features: list[Feature], kept: dict) -> tuple[Step, ...]:
    recorded = all(f.states[SAVED] == f.states[METHOD] == "done" for f in features)
    derived = {
        2: ("done" if recorded else "in_progress", ""),
        4: rebuild_step([f for f in features if f.short in CORE_STEP]),
        5: rebuild_step([f for f in features if f.short not in CORE_STEP]),
    }
    steps = []
    for number, text in enumerate(STEP_TEXT, start=1):
        entry = kept.get(str(number), {})
        status, note = derived.get(number) or (entry["status"], entry.get("note", ""))
        if status not in STEP_WORDS:
            raise ValueError(f"step {number} has an unknown status: {status}")
        steps.append(Step(number, text, status, note))
    return tuple(steps)


def build_sizes(
    names: dict[str, str], files: dict[str, set[Path]], today: dict[str, int], total: tuple
) -> tuple[SizeRow, ...]:
    rows = []
    for short, name in names.items():
        if short == INSIDE_PLAIN:
            rows.append(SizeRow(name, today[short], None, "inside the plain A/B test"))
            continue
        note = "with the core all others share" if short == "plain" else ""
        rows.append(SizeRow(name, today[short], count_lines(files[short]), note))
    rest = total[0] - sum(row.today for row in rows), total[1] - sum(r.rebuilt or 0 for r in rows)
    rows.append(SizeRow("The rest", *rest, "today: shared code, and what is not carried over"))
    return tuple(rows)


def read_page(root: Path, code: Path, state_path: Path) -> Page:
    state = json.loads(state_path.read_text("utf-8"))
    table = state["features"]
    names = {short: name for _, members in GROUPS for short, name in members}
    if set(table) != set(names):
        raise ValueError(f"state.json and the page differ on {sorted(set(table) ^ set(names))}")
    files = {short: code_files(short, code) for short in names}
    groups = tuple(
        (
            title,
            tuple(
                read_feature(short, name, root, table[short], coded=bool(files[short]))
                for short, name in members
            ),
        )
        for title, members in GROUPS
    )
    features = [feature for _, members in groups for feature in members]
    steps = build_steps(features, state["steps"])
    today, whole = today_lines(root / "pilot/FEATURES.md")
    total = whole, count_lines(set(files_below(code)))
    yours = state["still_yours"]
    waiting = tuple(item["text"] for item in yours if item["pending"])
    return Page(
        built=time.time(),
        sentence=build_sentence(features, len(waiting), switched=steps[-1].status == "done"),
        note=state["note"],
        waiting=waiting,
        better=tuple((item["what"], item["text"]) for item in state["better"]),
        steps=steps,
        groups=groups,
        dropped=tuple((item["name"], item["why"]) for item in state["not_carried_over"]),
        sizes=build_sizes(names, files, {**today, **state["today_lines"]}, total),
        total=total,
        being_decided=tuple(state["being_decided"]),
        later=tuple(item["text"] for item in yours if not item["pending"]),
        decided=tuple(state["decided_for_you"]),
    )


def stage_counts(features: tuple[Feature, ...]) -> list[tuple[str, str, str]]:
    """Each stage with the number of features through it, and what is behind a partial one."""
    rows = []
    for stage, name in enumerate(STAGES):
        states = [feature.states[stage] for feature in features]
        done, extra = states.count("done"), ""
        if stage == REVIEWED:
            fixing = sum(f.review == REVIEWS["fixing"][1] for f in features)
            again = sum(f.review == REVIEWS["again"][1] for f in features)
            done += fixing
            words = [f"last fixes running in {fixing}"] if fixing else []
            words += [f"second review for {again}"] if again else []
            extra = "; ".join(words)
        rows.append((name, f"{done} of {len(features)}", extra))
    return rows


def size_sentence(page: Page) -> str:
    today, rebuilt = page.total
    return (
        f"Today's package is {today:,} lines. The new one is {rebuilt:,}, "
        f"{100 * rebuilt / today:.0f}% of that."
    )


# ---------------------------------------------------------------------------------------------
# Writing the page

CSS = """
:root{color-scheme:light dark;--bg:#fff;--fg:#1c2024;--mut:#57606a;--line:#d8dde3;--card:#f4f6f8;
--done:#1a7f37;--part:#0b62c4;--none:#98a1ab;--warn-bg:#fff1cc;--warn-fg:#5c3d00}
@media (prefers-color-scheme:dark){:root{--bg:#0f1317;--fg:#e8ecf0;--mut:#a3adb8;--line:#2b333c;
--card:#181e25;--done:#46c263;--part:#6cb0ff;--none:#6c7783;--warn-bg:#3b2d08;--warn-fg:#ffdb8f}}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%;text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);
font:17px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
main{max-width:640px;margin:0 auto;padding:16px 16px 56px;overflow-wrap:break-word}
h1{font-size:21px;line-height:1.35;margin:4px 0 10px;font-weight:700}
h2{font-size:20px;margin:32px 0 8px;padding-top:14px;border-top:1px solid var(--line)}
h3{font-size:16px;margin:22px 0 2px;color:var(--mut);font-weight:600}
p{margin:0 0 10px}
a{color:var(--part)}
code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.88em;
overflow-wrap:anywhere}
.sub{color:var(--mut);font-size:16px}
p.sub{margin:0 0 6px}
.warn{background:var(--warn-bg);color:var(--warn-fg);padding:10px 12px;border-radius:8px}
.asks{background:var(--card);border-radius:8px;padding:14px;margin:18px 0 0}
.asks h2{border:0;margin:0 0 4px;padding:0}
.asks ol{margin:0;padding-left:24px}
.asks li{padding:8px 0 4px}
.m{flex:none;display:inline-block;width:18px;height:18px;border-radius:50%;position:relative;
margin-top:3px}
.m-done{background:var(--done)}
.m-done::after{content:"";position:absolute;left:6px;top:3px;width:5px;height:9px;
border:solid var(--bg);border-width:0 2px 2px 0;transform:rotate(45deg)}
.m-part{border:2px solid var(--part);
background:linear-gradient(90deg,var(--part) 50%,transparent 50%)}
.m-open{border:1.5px solid var(--none)}
.w-done{color:var(--done)}.w-part{color:var(--part)}.w-open{color:var(--mut)}
ol.steps,ul.plain{list-style:none;margin:0;padding:0}
ol.steps li,.feat summary{display:flex;gap:12px;padding:10px 0}
ol.steps li,ul.plain li,.feat{border-bottom:1px solid var(--line)}
ol.steps li:last-child,ul.plain li:last-child{border-bottom:0}
ol.steps p{margin:0 0 2px}
.status{font-weight:600;font-size:16px}
ul.plain li{padding:10px 0}
summary{cursor:pointer}
.feat summary{list-style:none}
.feat summary::-webkit-details-marker{display:none}
.feat summary div{flex:1;min-width:0}
.feat summary small{display:block;font-size:15px}
.feat summary::after{content:"";flex:none;width:8px;height:8px;margin:7px 4px 0 0;
border:solid var(--none);border-width:0 2px 2px 0;transform:rotate(45deg)}
.feat[open] summary::after{transform:rotate(-135deg);margin-top:11px}
dl{margin:0 0 12px;padding:8px 12px;background:var(--card);border-radius:8px}
dl div{display:flex;justify-content:space-between;gap:16px;padding:5px 0}
dd{margin:0;text-align:right;font-weight:600;flex:0 0 38%}
dl p{margin:4px 0;color:var(--mut)}
dd small{display:block;color:var(--mut);font-size:14px;font-weight:400}
details.fold>summary{padding:10px 0;font-weight:600}
table{border-collapse:collapse;width:100%}
th,td{text-align:left;padding:8px 0;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:16px;color:var(--mut);font-weight:600}
th.n,td.n{text-align:right;padding-left:12px;white-space:nowrap;font-variant-numeric:tabular-nums}
td small{display:block;color:var(--mut);font-size:14px}
"""

# The page says it is out of date only after asking for a newer copy: a phone or a Mac that slept
# holds an old copy for a moment, and that is no fault.
SCRIPT = """
(function(){
var main=document.querySelector('main');
function minutes(){return Math.floor((Date.now()/1000-Number(main.dataset.built))/60);}
function age(){
  var mins=minutes(),el=document.getElementById('age');
  if(el){el.textContent=mins<1?'(just now)':'('+mins+' min ago)';}
}
function judge(reached){
  var el=document.getElementById('stale');
  age();
  if(!el){return;}
  el.hidden=minutes()<3;
  el.textContent=el.hidden?'':reached
    ?'The page has not been rebuilt for '+minutes()+' minutes, so it may be out of date.'
    :'This is an old copy: the Mac that makes the page cannot be reached right now.';
}
function refresh(){
  fetch(location.pathname+'?t='+Date.now(),{cache:'no-store'}).then(function(r){
    if(!r.ok){throw new Error('unavailable');}
    return r.text();
  }).then(function(text){
    var next=new DOMParser().parseFromString(text,'text/html').querySelector('main');
    if(next&&next.dataset.look!==main.dataset.look){location.reload();return;}
    if(next&&next.dataset.built!==main.dataset.built){
      var open=[].map.call(main.querySelectorAll('details[open]'),function(d){return d.id;});
      main.innerHTML=next.innerHTML;
      main.dataset.built=next.dataset.built;
      open.forEach(function(id){var d=document.getElementById(id);if(d){d.open=true;}});
    }
    judge(true);
  }).catch(function(){judge(false);});
}
age();
refresh();
setInterval(age,15000);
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


def html_list(items: tuple[str, ...]) -> str:
    return f'<ul class="plain">{"".join(f"<li>{rich(text)}</li>" for text in items)}</ul>'


def html_pairs(pairs: tuple[tuple[str, str], ...]) -> str:
    rows = "".join(f"<li><b>{rich(head)}.</b> {rich(text)}</li>" for head, text in pairs)
    return f'<ul class="plain">{rows}</ul>'


def html_waiting(waiting: tuple[str, ...]) -> str:
    if not waiting:
        return ""
    rows = "".join(f"<li>{rich(text)}</li>" for text in waiting)
    said = esc('"decided for you"')
    rows = rows.replace(said, f'<a href="#decided">{said}</a>')
    title = number_of(len(waiting), "decision waits for you", "decisions wait for you")
    return (
        f'<section class="asks" id="yours"><h2>{title}</h2>'
        f'<p class="sub">{ANSWER_HINT}</p><ol>{rows}</ol></section>'
    )


def html_steps(steps: tuple[Step, ...]) -> str:
    rows = []
    for step in steps:
        state = STEP_MARKS.get(step.status, "open")
        notes = "".join(f'<p class="sub">{rich(line)}</p>' for line in step.note.splitlines())
        rows.append(
            f"<li>{mark(state)}<div><p><b>{step.number}.</b> {esc(step.text)}</p>"
            f'<p class="status w-{state}">{STEP_WORDS[step.status]}</p>{notes}</div></li>'
        )
    return f'<ol class="steps">{"".join(rows)}</ol>'


def stage_words(feature: Feature) -> list[tuple[str, str, str]]:
    """Each stage of a feature with its state, and the state in words."""
    words = [STATE_WORDS[state] for state in feature.states]
    words[REVIEWED] = feature.review
    return list(zip(STAGES, feature.states, words, strict=True))


def html_feature(feature: Feature) -> str:
    state = feature.states[REVIEWED]
    lines = "".join(
        f'<div><dt>{esc(name)}</dt><dd class="w-{stage}">{esc(words)}</dd></div>'
        for name, stage, words in stage_words(feature)
    )
    note = f"<p>{rich(feature.note)}</p>" if feature.note else ""
    return (
        f'<details class="feat" id="f-{feature.short}"><summary>{mark(state)}'
        f'<div>{esc(feature.name)}<small class="w-{state}">{esc(feature.status)}</small></div>'
        f"</summary><dl>{lines}{note}</dl></details>"
    )


def html_features(page: Page) -> str:
    counts = "".join(
        f"<div><dt>{esc(name)}</dt><dd>{count}"
        f"{f'<small>{esc(extra)}</small>' if extra else ''}</dd></div>"
        for name, count, extra in stage_counts(page.features)
    )
    parts = [
        f'<p class="sub">Each goes through six stages. Tap one to read its own.</p><dl>{counts}</dl>'
    ]
    for title, members in page.groups:
        parts.append(f"<h3>{esc(title)}</h3>")
        parts.extend(html_feature(feature) for feature in members)
    return "".join(parts)


def size_cells(row: SizeRow) -> tuple[str, str, str]:
    """Today's lines, the new lines, and their share of today's."""
    if row.rebuilt is None:
        return f"{row.today:,}", "–", ""
    share = f"{100 * row.rebuilt / row.today:.0f}%"
    return f"{row.today:,}", f"{row.rebuilt:,}", "" if share == "0%" else share


def html_sizes(page: Page) -> str:
    rows = []
    for row in page.sizes:
        today, rebuilt, share = size_cells(row)
        note = f"<small>{esc(row.note)}</small>" if row.note else ""
        rows.append(
            f'<tr><td>{esc(row.name)}{note}</td><td class="n">{today}</td>'
            f'<td class="n">{rebuilt}<small>{share}</small></td></tr>'
        )
    return (
        f'<p>{size_sentence(page)}</p><details class="fold" id="sizes">'
        "<summary>Lines of each feature</summary>"
        '<table><thead><tr><th>Feature</th><th class="n">Today</th><th class="n">New</th></tr>'
        f"</thead><tbody>{''.join(rows)}</tbody></table></details>"
    )


def html_section(anchor: str, title: str, body: str) -> str:
    return f'<section id="{anchor}"><h2>{esc(title)}</h2>{body}</section>'


def render_html(page: Page) -> str:
    clock = time.strftime("%H:%M", time.localtime(page.built))
    look = zlib.crc32((CSS + SCRIPT).encode("utf-8"))
    sections = [
        html_section("better", "What is better than today", html_pairs(page.better)),
        html_section("steps", "The approach in seven steps", html_steps(page.steps)),
        html_section("features", f"The {len(page.features)} features", html_features(page)),
        html_section("dropped", "Not carried over", html_pairs(page.dropped)),
        html_section("size", "Size", html_sizes(page)),
    ]
    if page.being_decided:
        sections.append(
            html_section("deciding", "Being decided now", html_list(page.being_decided))
        )
    if page.later:
        sections.append(html_section("later", "Yours, later", html_list(page.later)))
    decided = (
        '<p class="sub">Say if you disagree.</p><details class="fold" id="decided-list">'
        f"<summary>Read all {len(page.decided)}</summary>{html_list(page.decided)}</details>"
    )
    sections.append(html_section("decided", "Decided for you", decided))
    sections.append(html_section("howto", "How to read this page", html_list(HOW_TO_READ)))
    body = "\n".join(sections)
    note = f"<p>{rich(page.note)}</p>" if page.note else ""
    sentence = re.sub(r"(\d) ", "\\1\N{NO-BREAK SPACE}", page.sentence)  # keep "3 decisions" whole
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
<p class="sub">Rebuilding increment. Updated {clock} <span id="age"></span></p>
<p class="warn" id="stale" hidden></p>
<h1>{esc(sentence)}</h1>
{note}<p>{esc(UNCHANGED)}</p>
{html_waiting(page.waiting)}
{body}
</main>
<script>{SCRIPT}</script>
</body>
</html>
"""


def md_features(page: Page) -> list[str]:
    lines = []
    for number, (name, count, extra) in enumerate(stage_counts(page.features), start=1):
        lines.append(f"{number}. {name}: {count}{f' ({extra})' if extra else ''}")
    lines += ["", "The six marks of a feature are these stages, in this order: "]
    lines[-1] += ", ".join(f"`{STATE_SIGNS[s]}` {STATE_WORDS[s].lower()}" for s in STATE_WORDS)
    lines[-1] += "."
    for title, members in page.groups:
        lines += ["", f"### {title}", "", "| Feature | Stages | Now |", "|---|---|---|"]
        for feature in members:
            signs = " ".join(STATE_SIGNS[state] for state in feature.states)
            note = f". {feature.note}" if feature.note else ""
            lines.append(f"| {feature.name} | {signs} | {feature.status}{note} |")
    return lines


def md_sizes(page: Page) -> list[str]:
    lines = [size_sentence(page), "", "| Feature | Today | New | Share |", "|---|---:|---:|---:|"]
    for row in page.sizes:
        name = f"{row.name} ({row.note})" if row.note else row.name
        lines.append(f"| {name} | {' | '.join(size_cells(row))} |")
    return lines


def render_markdown(page: Page) -> str:
    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(page.built))
    steps = []
    for step in page.steps:
        steps.append(f"{step.number}. **{STEP_WORDS[step.status]}.** {step.text}")
        steps += [f"   - {line}" for line in step.note.splitlines()]
    asks = [f"{number}. {text}" for number, text in enumerate(page.waiting, start=1)]
    sections: tuple[tuple[str, list[str]], ...] = (
        ("Decisions that wait for you", [ANSWER_HINT, "", *asks] if asks else []),
        ("What is better than today", [f"- **{head}.** {text}" for head, text in page.better]),
        ("The approach in seven steps", steps),
        (f"The {len(page.features)} features", md_features(page)),
        ("Not carried over", [f"- **{name}.** {why}" for name, why in page.dropped]),
        ("Size", md_sizes(page)),
        ("Being decided now", [f"- {text}" for text in page.being_decided]),
        ("Yours, later", [f"- {text}" for text in page.later]),
        ("Decided for you", ["Say if you disagree.", "", *(f"- {t}" for t in page.decided)]),
        ("How to read this page", [f"- {line}" for line in HOW_TO_READ]),
    )
    lines = ["# Rebuild progress", "", f"**{page.sentence}**", ""]
    lines += [page.note, ""] if page.note else []
    lines += [UNCHANGED, ""]
    lines += [f"Updated {stamp}. This file is rewritten every minute.", ""]
    for title, body in sections:
        if body:
            lines += [f"## {title}", "", *body, ""]
    return "\n".join(lines)


def replace_file(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.new")
    temporary.write_text(text, "utf-8")
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    worktree = here.parents[1]
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("out", type=Path, help="directory to write index.html and PROGRESS.md")
    parser.add_argument("--root", type=Path, default=worktree, help="saved results and methods")
    parser.add_argument(
        "--code",
        type=Path,
        default=worktree.parent / "core/pilot/incr",
        help="the new package's folder",
    )
    parser.add_argument("--state", type=Path, default=here / "state.json")
    parser.add_argument("--scratch", help=argparse.SUPPRESS)  # serve.py passes it; nothing reads it
    args = parser.parse_args(argv)
    if not args.code.is_dir():
        parser.error(f"there is no folder {args.code}")
    page = read_page(args.root.resolve(), args.code.resolve(), args.state)
    pages = {"index.html": render_html(page), "PROGRESS.md": render_markdown(page)}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in pages.items():
        replace_file(args.out / name, text)
    print(page.sentence)
    return 0


if __name__ == "__main__":
    sys.exit(main())
