"""Whether a table shows that arms were handed out by a property, and the weights that spread each
arm over the properties' bins as the units of a comparison are spread."""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from scipy import special

FLAG = 0.001  # under this chance, the table shows that arms were handed out by a property
MIN_EXPECTED = 5  # a bin expecting fewer units than this in the rarest arm leaves the flag's test
SWEEPS = 10  # at most this many rounds of matching each property in turn
SETTLED = 1e-6  # the rounds stop once every arm's share of every bin is within this


class Weighed(NamedTuple):
    """Each compared arm's mean, the variance of that mean, and its effective count."""

    mean: np.ndarray
    variance: np.ndarray
    count: np.ndarray


class UnitCells(NamedTuple):
    """The combinations of bins that occur: each unit's cell, and each property's bin per cell."""

    of: np.ndarray
    bins: list[np.ndarray]


def handed_out_by(code: np.ndarray, arm: np.ndarray, arms: int) -> bool:
    """Whether arm and bin are dependent in the table of units, by Pearson's chi-square under FLAG.

    `code` is each unit's bin of the property, from 0; `arm` each unit's arm, from 0 to arms - 1.
    While more than two arms have units and any bin was left out of the test, the rarest arm's
    units leave the test and it is tested again; a flag at any round stands, so that an arm with a
    few units cannot hide a dependence the other arms show.
    """
    while True:
        counts = np.bincount(arm, minlength=arms)
        live = np.flatnonzero(counts)
        table, kept = _flag_table(code, arm, arms)
        if _dependent(table):
            return True
        if live.size <= 2 or kept == 1:
            return False
        leaving = arm != live[np.argmin(counts[live])]
        code, arm = code[leaving], arm[leaving]


def _dependent(table: np.ndarray) -> bool:
    """Whether the table's arms and bins are dependent: Pearson's chi-square under FLAG."""
    # an arm left with no unit has no expected count: the table does not show the dependence
    if table.shape[0] < 2 or table.shape[1] < 2 or (table.sum(axis=0) == 0).any():
        return False
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / table.sum()
    chi = ((table - expected) ** 2 / expected).sum()
    return bool(special.chdtrc((table.shape[0] - 1) * (table.shape[1] - 1), chi) < FLAG)


def _flag_table(code: np.ndarray, arm: np.ndarray, arms: int) -> tuple[np.ndarray, float]:
    """The bins and arms the flag is tested on, and the share of units in the bins that stay."""
    width = int(code.max()) + 1
    table = np.bincount(code * arms + arm, minlength=width * arms).reshape(width, arms)
    table = table[:, table.sum(axis=0) > 0].astype(float)
    table = table[table.sum(axis=1) > 0]
    if table.size == 0:
        return table, 0.0
    share = table.sum(axis=0) / table.sum()
    table = table[table.sum(axis=1) * share.min() >= MIN_EXPECTED]
    return table, table.sum() / code.size


def kept_cells(n: np.ndarray, bins: Sequence[np.ndarray], compared: np.ndarray) -> np.ndarray:
    """The cells a set keeps: a bin in which a compared arm has no unit leaves, with its cells,
    until none does.
    """
    nc = n[:, compared]
    keep = n.sum(axis=1) > 0
    changed = True
    while changed:
        changed = False
        for b in bins:
            per = _by_place(_places(b[keep], nc.shape[1]), nc[keep], int(b.max()) + 1)
            gone = keep & (per == 0).any(axis=1)[b]
            if gone.any():
                keep &= ~gone
                changed = True
    return keep


def weights_of(
    n: np.ndarray,
    bins: Sequence[np.ndarray],
    compared: np.ndarray,
    keep: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The cells a set keeps, and each kept cell's weight for each compared arm.

    `n` holds the set's units by cell and arm. The cells are those `kept_cells` keeps, unless the
    caller has found them and passes them as `keep`. Then each compared arm's weights spread them
    over each property's bins as the set's units are spread, in rounds that stop once settled or
    after SWEEPS. The rows of the weights follow the cells kept.
    """
    if keep is None:
        keep = kept_cells(n, bins, compared)
    nc = n[:, compared]
    if not keep.any():
        return keep, np.empty((0, compared.size))
    cells = nc[keep]
    target = n[keep].sum(axis=1)
    kept = [b[keep] for b in bins]
    shares = []
    for b in kept:
        t = np.bincount(b, weights=target, minlength=int(b.max()) + 1)
        shares.append(t / t.sum())
    k = cells.shape[1]
    places = [_places(b, k) for b in kept]

    def share(i: int, weighed: np.ndarray) -> np.ndarray:
        """Each arm's share of each bin of property i, in a weighted (cells, arms) matrix."""
        mass = _by_place(places[i], weighed, shares[i].size)
        return mass / mass.sum(axis=0)

    w = np.ones(cells.shape)
    first = None  # property 0's share at the last check's w, which the next sweep reuses
    for _ in range(SWEEPS):
        for i, t in enumerate(shares):
            current = first if i == 0 and first is not None else share(i, cells * w)
            factor = np.divide(t[:, None], current, out=np.zeros_like(current), where=current > 0)
            w *= factor[kept[i]]
        first = None
        if len(kept) == 1:
            break
        x = cells * w
        now = [share(i, x) for i in range(len(kept))]
        first = now[0]
        worst = max(float(np.abs(s - t[:, None]).max()) for s, t in zip(now, shares, strict=True))
        if worst < SETTLED:
            break
    return keep, w


def weigh(
    n: np.ndarray,
    s: np.ndarray,
    q: np.ndarray,
    bins: Sequence[np.ndarray],
    compared: np.ndarray,
    keep: np.ndarray | None = None,
) -> Weighed | None:
    """Each compared arm's results over a set of units, weighted by `weights_of`; None if no cell is left.

    `n`, `s` and `q` hold by cell and arm the set's units, the sums of their outcomes and the sums
    of the squares of their outcomes. `bins` gives each property's bin of each cell. `keep` is the
    cells to weigh, as `kept_cells` found them, when the caller has them already.
    """
    if keep is None:
        keep = kept_cells(n, bins, compared)
    _, w = weights_of(n, bins, compared, keep)
    if not keep.any():
        return None
    counts = n[keep][:, compared]
    s, q = s[keep][:, compared], q[keep][:, compared]
    sw = (counts * w).sum(axis=0)
    sw2 = (counts * w * w).sum(axis=0)
    mean = (w * s).sum(axis=0) / sw
    squares = (w * w * q).sum(axis=0) - 2 * mean * (w * w * s).sum(axis=0) + mean * mean * sw2
    return Weighed(mean, np.maximum(squares / sw**2, 0), sw**2 / sw2)


def cells_of(codes: Sequence[np.ndarray]) -> UnitCells:
    """The combinations of the properties' bins that occur among the units.

    `codes` holds each property's bin of each unit, from 0. Cells are numbered in order of their
    combined code.
    """
    widths = [int(code.max()) + 1 for code in codes]
    cross = np.zeros(codes[0].shape, dtype=np.int64)
    for code, width in zip(codes, widths, strict=True):
        cross = cross * width + code
    uniq, of = np.unique(cross, return_inverse=True)
    bins, rest = [], uniq.copy()
    for width in reversed(widths):
        bins.append(rest % width)
        rest //= width
    return UnitCells(of, bins[::-1])


def _places(bin_: np.ndarray, k: int) -> np.ndarray:
    """Each (cell, arm) pair's place in a (bin, arm) matrix, flattened: a property's sums use it."""
    return (bin_[:, None] * k + np.arange(k)).ravel()


def _by_place(places: np.ndarray, cells: np.ndarray, width: int) -> np.ndarray:
    """The sums of a (cells, arms) matrix by bin, given each place from `_places`: a (width, arms)
    array."""
    k = cells.shape[1]
    return np.bincount(places, weights=cells.ravel(), minlength=width * k).reshape(width, k)
