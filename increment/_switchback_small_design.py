"""The plain sentence a several-arm switchback comparison with few independent repeats carries."""

from __future__ import annotations

# 14 is the fewest shared blocks any simulated several-arm design had; the sentence makes no claim
# about simulation.
SMALL_DESIGN_REPEATS = 14
SMALL_DESIGN_NOTE = (
    f"This comparison rests on fewer than {SMALL_DESIGN_REPEATS} independent repeats, so a few "
    "unusual periods can sway it. Read results near the decision line with care."
)
