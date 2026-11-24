"""Warehouse fetch observers and independent binary64 transport oracles."""

from contextlib import contextmanager
from struct import pack


class _FetchObserver:
    def __init__(self, cursor, fetched):
        self._raw = cursor
        self.fetched = fetched
        self._statement = ""

    def __enter__(self):
        self._raw.__enter__()
        return self

    def __exit__(self, *args):
        return self._raw.__exit__(*args)

    def cursor(self, *args, **kwargs):
        return _FetchObserver(self._raw.cursor(*args, **kwargs), self.fetched)

    def _record(self, rows):
        columns = tuple(column[0] for column in self._raw.description or ())
        self.fetched.append((columns, rows, self._statement))

    def fetchall(self):
        rows = self._raw.fetchall()
        self._record(rows)
        return rows

    def fetchone(self):
        row = self._raw.fetchone()
        self._record([] if row is None else [row])
        return row

    def fetchmany(self, size=None):
        rows = self._raw.fetchmany() if size is None else self._raw.fetchmany(size)
        self._record(rows)
        return rows

    def __getattr__(self, name):
        attribute = getattr(self._raw, name)
        if name not in {"execute", "sql"} or not callable(attribute):
            return attribute

        def observed(*args, **kwargs):
            if args:
                self._statement = str(args[0])
            result = attribute(*args, **kwargs)
            return self if result is self._raw else result

        return observed


@contextmanager
def observe_fetched_rows(backend):
    original = backend.con
    fetched = []
    backend.con = _FetchObserver(original, fetched)
    try:
        yield fetched
    finally:
        backend.con = original


BIN_COLUMNS = (
    "metric",
    "cell",
    "exponent",
    "signed_sum",
    "square_low",
    "square_cross",
    "square_high",
)


def expected_bin_rows(values):
    bins = {}
    for (metric, cell), observations in values.items():
        for value in observations:
            if value == 0:
                continue
            bits = int.from_bytes(pack(">d", float(value)), "big")
            encoded_exponent = (bits >> 52) & 0x7FF
            significand = bits & (2**52 - 1)
            if encoded_exponent:
                significand += 2**52
            if bits >> 63:
                significand = -significand
            exponent = encoded_exponent - 1075 if encoded_exponent else -1074
            low, high = abs(significand) % 2**26, abs(significand) // 2**26
            powers = bins.setdefault((metric, cell, exponent), [0, 0, 0, 0])
            powers[0] += significand
            powers[1] += low * low
            powers[2] += 2 * high * low
            powers[3] += high * high
    return tuple(sorted((*key, *(str(value) for value in powers)) for key, powers in bins.items()))


def fetched_bin_rows(columns, rows):
    if "signed_sum" not in columns:
        return ()
    observed = []
    for row in rows:
        record = dict(zip(columns, row, strict=True))
        if record["signed_sum"] is not None:
            observed.append(tuple(record[name] for name in BIN_COLUMNS))
    return tuple(sorted(observed))
