<!-- Keep it concise; omit fields that do not apply, but retain evidence and checks. -->

## Change map
- **Behavior:** What does the user observe before and after this change? (For docs-only changes, what guidance changed?)
- **Owner:** Which unit, or the core, owns the behavior?
- **Affected paths:** Which production, public/wire, test, or documentation paths changed?
- **Evidence:** What evidence was needed, and what evidence did you collect?
- **Assumptions / limits:** What assumptions or unsupported combinations matter? Omit if none.
- **Results:** Does a number, an interval or a verdict change? Name the line in the release history, the method note and the test, or “none.”
- **Migration:** Does a public call, a saved file or a refusal code change? State what a user has to do, or “none.”

## Checks
- **Run:** Which focused checks did you run, and what did they show?
- **Not run / deferred:** What relevant or costly evidence remains, and why?

## Review
- **Human review:** Link the existing [contributor review questions](https://github.com/kylejcaron/increment/blob/main/CONTRIBUTING.md#review-and-handoffs). Request human statistical review separately when the change needs it; automated review does not replace it.
