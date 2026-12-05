from __future__ import annotations

from typing import Protocol

import pyarrow as pa

from increment.store.types import HistorySelector, Run, RunHandle, SavedRun


class ResultsStore(Protocol):
    def put(self, run: Run) -> None: ...
    def open_run(
        self, experiment_id: str, analysis_spec_hash: str, run_id: str | None = None
    ) -> RunHandle: ...
    def query(
        self, experiment_id: str, analysis_spec_hash: str, run_id: str | None = None
    ) -> pa.Table: ...
    def history(self, experiment_id: str, selector: HistorySelector) -> pa.Table: ...
    def saved_runs(self, experiment_id: str) -> tuple[SavedRun, ...]:
        """List an experiment's saved runs across its analyses, oldest first.

        Order is save time, then run ID, then analysis hash. Runs are found by reading
        the saved manifest of every run in the directory or schema, so a listed run's
        contents are checked when it is opened. An unreadable record refuses
        ``store.run.corrupt``: in a directory the context's ``path`` names the damaged
        file, in a warehouse its ``table`` names the table. Move or drop it, restore
        it from a backup if one exists, then list again.
        """
