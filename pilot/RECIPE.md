# Rewriting a feature on the small core

One feature of today's package (`increment/`), called a unit, is written again on the core (`pilot/incr/`) and must give today's results. Today's package stays untouched as the answer key until then. This page is the whole procedure; the brief for each lane is a template under [recipe/](recipe/). The programme is described in [REBUILD.md](REBUILD.md).

**Done means more than matching.** The owner wants "rapid lean test suite, decoupled, great architecture, easy human API". Reproducing today's results protects none of these by itself. A unit is done when it reproduces today's results (steps 1 to 7), has replaced its old code in the package, has had its comparison scaffolding deleted, has been brought to the engineering standard (steps 8 to 10), and meets the scorecard below.

## Who

- **Coordinator.** One per unit. Fills the briefs, writes the spec and the result page, reruns each lane's proof, and commits after each step that passes.
- **Lane.** One session per brief. It owns the files its brief names and edits nothing else. It reports what it ran and saw.
- **Owner.** Decides every change of behaviour, the public names, and every merge. Lanes and the coordinator list such changes; they do not make them.

## Where a unit's files go

| File | Holds | Step |
|---|---|---|
| `pilot/cases/generate/{feature}_old.py`, `pilot/cases/{feature}_old.json.xz` | the reference script (public calls on today's package) and its saved output at the pinned commit | 1 |
| `pilot/features/{feature}/method.md`, `SPEC.md`, `RESULT.md` | the method note, the spec, the result page | 2, 3, 7 |
| `pilot/tests/{feature}_support.py` | the adapter from today's calls to the new surface, and the comparison rules | 4 |
| `pilot/tests/test_{feature}_reference.py`, `test_{feature}_random.py`, `test_{feature}_directed.py` | the comparison tests | 4 |
| `pilot/incr/{feature}/`, with `types.py` as the contract file | the code | 5 |
| `pilot/cases/{feature}.json.xz`, `pilot/tests/test_{feature}_cases.py` | the saved cases in the new API and their one test, which replace everything from steps 1 and 4 | 9 |

Files directly under `pilot/incr/` are the core. `pilot/cases/generate/_record.py` is the recorder every reference script imports; like the core it has one owner and is not copied. Throwaway scripts, filled briefs and reports live outside the worktree, in the unit's scratch directory. The switchback files written before this layout stay where they are: `pilot/SPEC-switchback.md`, `pilot/switchback-method.md`, `pilot/RESULT-switchback.md`. Its script, saved output, tests and code already follow the layout.

## The public surface

A unit's public surface follows `pilot/API.md`: the one design of the user-facing calls, written from the user's side before the units' code, with one vocabulary across features. It does not copy today's call shapes. Results stay checkable because the comparison tests reach the new code through an adapter that translates today's calls, so the surface is free to be simple. The switchback example copied today's keywords and class names in order to be compared directly. That is not the pattern to follow.

## Filling a brief

- `{feature}`: the unit's short name in `pilot/FEATURES.md`. Lowercase letters, digits and underscores only, because it becomes a module and file name (`sequential`, not "sequential monitoring").
- `{files}`: the unit's entry in `pilot/FEATURES.md`, pasted whole: what a user does with it, today's entry points, its guide and reference pages, today's files that belong to it, the files it shares, the units it depends on.
- `{worktree}`: the absolute path of the checkout. `{scratch}`: the absolute path of a directory outside it, one per unit.

Save the filled copies as `{scratch}/briefs/<lane>.md`. A lane gets `common.md` and its own brief. When two sessions share a step (two code lanes, the two owners in the fix round), add a first line `Part: <name>`, naming the part in the spec's "Files and owners" table.

## The steps, in order

| # | Step | Who | Produces | Checked by |
|---|---|---|---|---|
| 1 | **Reference** | reference lane ([reference.md](recipe/reference.md)) | A script of public calls on today's package: the guide's examples, every documented option, unavailable results, refusals, each dataframe library, and the warehouse path where the unit has one. Its saved output at the pinned commit, tag `answer-key-2026-12-25`. | It reproduces with no difference in fresh processes. Changes planted in scratch copies of today's code are detected, or the miss is explained. The share of the unit's code it executes is measured and the rest accounted for. |
| 2 | **Method note** | method lane ([method.md](recipe/method.md)) | What the unit computes, written so it can be implemented without reading today's code, every rule cited to `file:line`. It lists unavailable results, refusals, numerical care that changes outputs, behaviour that looks like a defect, and places where documents and code disagree. | A throwaway script that follows only the note recomputes saved results from raw inputs. Every rule that no saved call reaches is run against today's package, not only read. |
| 3 | **Spec** | coordinator ([SPEC-template.md](recipe/SPEC-template.md)) | Scope and what is out; rules; the public surface, from `pilot/API.md`; what must match; directed cases; the lines for reading the result (size relative to today's lines; every compared call matches; no variant or metric kind dropped). | It is committed before any test or code. Later it only gains dated additions; nothing in it is relaxed. |
| 4 | **Comparison tests** | comparison lane ([comparison.md](recipe/comparison.md)), which reads neither the note nor the code | The adapter; the reference calls run through it; random inputs against today's package; directed cases; checks on reasons, reliability warnings and refusals. | Proven on a stand-in built on today's package: everything passes, and each planted defect fails and names the field. |
| 5 | **Code** | code lane or lanes ([code.md](recipe/code.md)) | The unit on the core, written from the note, importing only the core and itself. The contract file between lanes is written first. Today's function bodies are not copied. | The comparison tests pass with no mismatch. The note's recomputation gives the same numbers through the modules. |
| 6 | **Review, fix, re-check** | one reviewer who wrote none of it ([review.md](recipe/review.md)); then the owners of the files ([fix.md](recipe/fix.md)); then the same reviewer, scoped | Findings from thousands of random inputs beyond the tests, defects planted against the kept tests, a copy check, spec compliance and speed, and the three functions hardest to keep correct. Then the fixes. Then a verdict per finding. | Each finding has a reproduction through public calls on both packages. Each fix has a check that failed before and passes after. One round each: what is still open goes on the result page. |
| 7 | **Result page** | coordinator ([RESULT-template.md](recipe/RESULT-template.md)) | The scorecard; what was checked; the lines fixed beforehand and whether they were met; what is not carried and what a user loses; what was carried although it looks like a defect; what stays open. | Every figure comes from a command below or in a lane's report. It is measured again after steps 8, 9 and 10. |
| 8 | **Swap** | coordinator, by one pull request; the owner merges | The new code in place of the old code in the package. First the reference script is rerun on the newest commit of today's package; its differences are brought over. | The repository's full checks pass on the pull request. How today's public calls meet the new surface is designed on switchbacks first and is not settled here. |
| 9 | **Delete the scaffolding** | the owner of the tests | The comparison frozen into saved cases written in the new API, with one test that replays them. Expected values come from the saved output and from today's package at the tag, never from the new code. Then the old-API script with its saved output, the adapter and the live comparisons are deleted. | No kept test needs today's package. The defects planted in step 4 still fail. The test rows of the scorecard are met. |
| 10 | **Bring it to the standard** | the code's owner, one owner decision at a time | Plain float64 inside the standard's operating range in place of each piece of exact arithmetic the result page lists, and speed within the limit. A list for the owner of every result that changes, with the size of the change. | The saved cases still pass on every value not on that list. Each entry on the list is the owner's decision, recorded beside the value it changes. |

Step 2 needs the saved output of step 1. Steps 4 and 5 run side by side once the spec is committed. A step passes when the coordinator has rerun its proof and seen the same last lines; the coordinator then commits that step's files and nothing else. Steps 8 to 10 have no brief template yet.

The engineering standard (`docs/development/engineering-standard.md`) splits in two. Its surface (names, a default result of at most 12 columns, refusal classes and few codes) is followed from step 3. Its numbers (float64 at 1e-9, the operating range) wait for step 10, because steps 1 to 7 must first reproduce today's results, which can need exact arithmetic or inputs outside that range.

## The scorecard

Every result page reports these, measured the same way, with the limit beside the number. A limit that is missed is listed with the step that will meet it. It is not hidden and not waived.

| Goal | Measure | Limit | Command |
|---|---|---|---|
| Rapid tests | seconds for the unit's kept tests on one core | 5 | A |
| Lean tests | kept test lines, without the saved cases | at most the unit's source lines | B |
| Tests stand alone | kept tests that need today's package | none after step 9 | C |
| Easy API | public names; keywords of the main call; lines of its first example in `pilot/API.md` | follows `pilot/API.md`; reported | D; count the example's lines |
| Few primitives | classes; columns of a default result; refusal codes | reported; 12; 30, and 50 for the whole package | D, G |
| Decoupled | imports from other units | none | E |
| Fast | seconds for one documented call at 1,000 and at 1,000,000 rows | 2 at a million | G |
| Small | source lines and statements against today's | the line fixed in the unit's spec | F |

Run from `{worktree}/pilot` with `PY={worktree}/.venv/bin/python` and `F={feature}`:

```
A  $PY -m pytest tests -q -k $F                      # the seconds on the last line; no -n
B  cat tests/${F}_support.py tests/test_${F}_*.py | wc -l
C  $PY -c "import sys, pytest; sys.modules['increment'] = None; sys.exit(pytest.main(['tests', '-q', '-k', '$F']))"   # the number failed
D  $PY -c "import inspect, incr.$F as m; print(len(m.__all__), 'names', sum(inspect.isclass(getattr(m, n)) for n in m.__all__), 'classes', len(inspect.signature(m.MAIN).parameters), 'parameters')"   # MAIN: the main call named in the spec
E  $PY -c "import pathlib, re, sys; u = sys.argv[1]; d = {p.name for p in pathlib.Path('incr').iterdir() if p.is_dir()} - {u, '__pycache__'}; print(sorted({m for p in pathlib.Path('incr', u).rglob('*.py') for m in re.findall(r'^\s*(?:from|import)\s+incr\.(\w+)', p.read_text(), re.M)} & d))" $F   # [] is none
F  $PY -c "import ast, pathlib, sys; f = [q for a in sys.argv[1:] for p in [pathlib.Path(a)] for q in (sorted(p.rglob('*.py')) if p.is_dir() else [p])]; t = [q.read_text() for q in f]; print(len(f), 'files', sum(len(s.splitlines()) for s in t), 'lines', sum(isinstance(n, ast.stmt) for s in t for n in ast.walk(ast.parse(s))), 'statements')" incr/$F   # again with today's files of the unit as arguments
G  $PY tests/${F}_support.py --scorecard             # refusal codes, default columns, seconds at both sizes; after step 9: tests/test_${F}_cases.py --scorecard
```

## Rules

1. **Same behaviour first, better behaviour later.** A rewrite reproduces today's results, oddities included, because a fix made during a rewrite cannot be told apart from a mistake. Fixes come afterwards, one at a time, as the owner's decisions.
2. **Today's package is the answer key and is not edited, and an expected value is never changed to match new code**, because the comparison means nothing once either side can be moved.
3. **Nothing in scope is dropped to save lines.** Everything not carried is listed for the owner with what a user loses, because a smaller size bought by a silent omission is not a result.
4. **The spec and its lines are committed before the code**, because only an earlier commit shows the lines were not fitted to the outcome.
5. **The comparison covers reasons, reliability warnings and the way forward of a refusal, not only numbers, and includes random inputs**, because the first review found its gaps in exactly those places.
6. **Where a published procedure fixes every step, the note states the procedure and its constants and the code follows the note.** The result names the functions that end up the same as today's, because such code cannot honestly differ and must be declared, not disguised.
7. **Shared pieces live in the core and have one owner.** A unit imports only the core and itself. If it needs something the core lacks it asks for it through the coordinator; a private piece kept meanwhile is named on the result page as shared-to-be, because unnamed copies drift apart.
8. **Lanes own separate files, do not commit and do not touch the tracker; the coordinator commits after each green step**, because lanes working side by side would otherwise overwrite each other and the history would not show the order.
9. **Sizes are measured, not targeted.** No lane shortens code to meet a number, because a targeted size no longer measures anything. A scorecard limit that is missed is reported with the step that will meet it.
10. **The reference script is also the change detector.** Rerun on a newer commit of today's package, its differences are the list of behaviour to bring over before the swap, because today's package keeps moving while the rewrite is checked against a pinned commit.
11. **A statement about today's behaviour counts only when today's package was run on that exact case**, because the one wrong rule in the first note rested on a check that did not reach the case it named.
