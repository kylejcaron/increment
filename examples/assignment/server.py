"""Choose arms when a request arrives, and build the demo's responses."""

import json
from pathlib import Path

import increment as incr


def main() -> None:
    """Print the holdout groups, the decisions, the responses and what a ramp changes."""
    here = Path(__file__).resolve().parent
    initial, ramped = (
        incr.assignment.compile(json.loads((here / name).read_text(encoding="utf-8")))
        for name in ("config.json", "config-ramped.json")
    )
    requests = (
        ("acct:1", "checkout"),
        ("acct:2", "checkout"),
        ("acct:3", "checkout"),
        ("acct:1", "search"),
        ("acct:1", "e"),
    )

    # Each unit's group once, before it sees any feature.
    memberships = [
        {"unit_id": unit_id, "membership": initial.holdout("shopping", unit_id).to_dict()}
        for unit_id in dict.fromkeys(unit_id for unit_id, _ in requests)
    ]
    assignments = []
    responses = []
    for unit_id, target in requests:
        decision = initial.assign(target, unit_id)
        assignments.append({"unit_id": unit_id, "decision": decision.to_dict()})
        # A response is no proof that anybody saw it.
        content = "New experience" if decision.arm == "treatment" else "Baseline experience"
        responses.append({"unit_id": unit_id, "target": target, "content": content})

    print(
        json.dumps(
            {
                "memberships": memberships,
                "assignments": assignments,
                "responses": responses,
                "ramp": {
                    "before": initial.assign("checkout", "acct:1").to_dict(),
                    "after": ramped.assign("checkout", "acct:1").to_dict(),
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
