# Result: `{feature}`, written fresh on the core

<!-- Written by the coordinator after the re-check and measured again after steps 8, 9 and 10. Every figure comes from a command in `pilot/RECIPE.md` or in a lane's or the reviewer's report. Replace each <...>; delete this comment. -->
**Question.** Written fresh from the method on the small core, does `{feature}` give today's results, how large is it, and what has to be left out?

**Answer: <one sentence>.** <Which lines fixed beforehand are met.> The requirements are in [SPEC.md](SPEC.md) and the method in [method.md](method.md). The unit stands at: <reproduces today's results | landed beside today's package | comparison frozen | at the standard>. It is done only at the last.

## The scorecard

Measured with the commands in `pilot/RECIPE.md`, on <date>, at commit <sha>.

| Goal | Measure | Limit | Measured | Met |
|---|---|---|---|---|
| Rapid tests | seconds for the unit's kept tests on one core | 5 | <s> | <yes or no> |
| Lean tests | kept test lines, without the saved cases | at most the source lines | <n> against <n> | <> |
| Tests stand alone | lasting tests that need today's package | none | <n> of <n> | <> |
| Easy API | public names; keywords of the main call; lines of its first example | follows `pilot/API.md` | <n>; <n>; <n> | <> |
| Few primitives | classes; columns of a default result; refusal codes | reported; 12; 30 | <n>; <n>; <n> | <> |
| Decoupled | imports from other units, and of today's package | none | <list or none> | <> |
| Fast | seconds for one documented call at 1,000 and at 1,000,000 rows | 2 at a million | <s>; <s> (today <s>; <s>) | <> |
| Small | source lines and statements against today's | <the spec's line> | <n> and <n> against <n> and <n> | <> |

**Limits missed.** One line each: <limit>: <measured>; met by step <8, 9 or 10, or the named piece of work>, because <what that step changes>.

## How it was checked

| Check | Size | Differences from today's package |
|---|---|---|
| The saved calls, through the adapter (directed cases among them) | <calls> (<n>), <fields> | <n> |
| Random inputs, kept in the suite / run once | <n> / <n> | <n> |
| The reviewer's own random inputs | <n> | <n>; largest relative difference <x> |
| Defects planted by the reviewer | <n> | the kept tests catch <n> |
| Reference script: share of today's code executed | <percent> | |

<The review in three sentences: findings by class, what was fixed, what the re-check said. The planted defects that still pass, and what a user would see from each. The three functions the reviewer found hardest to keep correct, and what was done about each.>

## Against the lines fixed beforehand

| Line | Outcome |
|---|---|
| Every compared call matches | <yes or no, n of n> |
| Every variant and metric kind in scope carried | <yes or no> |
| New source at most <fraction> of today's lines | <measured> |
| Not reached only by copying today's function bodies | <yes or no> |

**Functions the same as today's because the procedure fixes them:** <each by name, with the section of the note that states the procedure>.

## Not carried

- **In scope and not carried:** <behaviour>: <what a user loses>. One line each, for the owner.
- **Today's call shapes the new surface does not have:** <sub-cases the adapter cannot express, by option>.
- **Out of scope from the start:** <as the spec lists>.
- **Private pieces that belong in the core (shared-to-be):** <piece, lines, which core piece it would become>.

## Carried from today although it looks like a defect

Reproduced, not fixed. Each is a candidate for a later fix, one at a time, as a recorded decision the owner can overrule.

- <behaviour>: <evidence, with the section of the note>.
- **Differences left because today is the one in error:** <each with the evidence, or "none">.

## Numbers the standard would change (the work list of step 10)

- <place: exact arithmetic, a wide operating range, a particular routine>: <saved calls that need it>; plain float64 in the operating range would change <which results, by how much>.

## Open, what it shows, what it does not, and how it was made

- **Open:** <what the re-check left open; findings not fixed; behaviour with no kept test>.
- <what the measurement supports>. **Not shown:** <other inputs, other library versions, whether today's results are themselves right>.
- **Made by:** <which lanes, in which order; the commit of the spec and the first commit of tests and code; one review, one fix round, one re-check; anything done differently from `pilot/RECIPE.md`, and why>.
