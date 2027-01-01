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
    While more than two arms have units and the bins left in the test hold under half of the units,
    the rarest arm's units leave the test and it is tested again; a flag at any round stands, so
    that an arm with a few units cannot hide a dependence the other arms show.
    """
    while True:
        counts = np.bincount(arm, minlength=arms)
        live = np.flatnonzero(counts)
        table, kept = _flag_table(code, arm, arms)
        if _dependent(table):
            return True
        if live.size <= 2 or kept >= 0.5:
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
            per = _by_bin(b[keep], nc[keep], int(b.max()) + 1)
            gone = keep & (per == 0).any(axis=1)[b]
            if gone.any():
                keep &= ~gone
                changed = True
    return keep


def weights_of(
    n: np.ndarray, bins: Sequence[np.ndarray], compared: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The cells a set keeps, and each kept cell's weight for each compared arm.

    `n` holds the set's units by cell and arm. The cells `kept_cells` keeps, then each compared
    arm's weights spread them over each property's bins as the set's units are spread, in rounds
    that stop once settled or after SWEEPS. The rows of the weights follow the cells kept.
    """
    return weights_kept(n, bins, compared, kept_cells(n, bins, compared))


def weights_kept(
    n: np.ndarray, bins: Sequence[np.ndarray], compared: np.ndarray, keep: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """`weights_of` over the cells `keep`, as `kept_cells` found them; a caller finds them once."""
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
    w = np.ones(cells.shape)
    for _ in range(SWEEPS):
        for b, t in zip(kept, shares, strict=True):
            share = _shares(b, cells * w, t.size)
            factor = np.divide(t[:, None], share, out=np.zeros_like(share), where=share > 0)
            w *= factor[b]
        if len(kept) == 1:
            break
        worst = max(
            float(np.abs(_shares(b, cells * w, t.size) - t[:, None]).max())
            for b, t in zip(kept, shares, strict=True)
        )
        if worst < SETTLED:
            break
    return keep, w


def weigh(
    n: np.ndarray,
    s: np.ndarray,
    q: np.ndarray,
    bins: Sequence[np.ndarray],
    compared: np.ndarray,
) -> Weighed | None:
    """Each compared arm's results over a set of units, weighted by `weights_of`; None if no cell is left.

    `n`, `s` and `q` hold by cell and arm the set's units, the sums of their outcomes and the sums
    of the squares of their outcomes. `bins` gives each property's bin of each cell.
    """
    return weigh_kept(n, s, q, bins, compared, kept_cells(n, bins, compared))


def weigh_kept(
    n: np.ndarray,
    s: np.ndarray,
    q: np.ndarray,
    bins: Sequence[np.ndarray],
    compared: np.ndarray,
    keep: np.ndarray,
) -> Weighed | None:
    """`weigh` over the cells `keep`, as `kept_cells` found them; a caller finds them once."""
    _, w = weights_kept(n, bins, compared, keep)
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


def _by_bin(bin_: np.ndarray, cells: np.ndarray, width: int) -> np.ndarray:
    """The sums of a (cells, arms) matrix by bin: a (width, arms) array."""
    k = cells.shape[1]
    idx = (bin_[:, None] * k + np.arange(k)).ravel()
    return np.bincount(idx, weights=cells.ravel(), minlength=width * k).reshape(width, k)


def _shares(bin_: np.ndarray, weighed: np.ndarray, width: int) -> np.ndarray:
    """Each arm's share of each bin of a weighted (cells, arms) matrix."""
    mass = _by_bin(bin_, weighed, width)
    return mass / mass.sum(axis=0)
