"""Whether a table shows that arms were handed out by a property, and the weights that spread each
arm over the properties' bins as the units of a comparison are spread."""

import math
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


def handed_out_by(code: np.ndarray, arm: np.ndarray, arms: int) -> bool:
    """Whether arm and bin are dependent in the table of units, by Pearson's chi-square under FLAG.

    `code` is each unit's bin of the property, from 0; `arm` each unit's arm, from 0 to arms - 1.
    While more than two arms have units and any bin was left out of the test, the rarest arm's
    units leave the test and it is tested again; a flag at any round stands, so that an arm with a
    few units cannot hide a dependence the other arms show.
    """
    width = int(code.max()) + 1
    table = np.bincount(code * arms + arm, minlength=width * arms).reshape(width, arms)
    table = table[:, table.any(axis=0)].astype(float)
    while True:
        table = table[table.any(axis=1)]
        share = table.sum(axis=0) / table.sum()
        tested = table[table.sum(axis=1) * share.min() >= MIN_EXPECTED]
        by_bin, by_arm = tested.sum(axis=1), tested.sum(axis=0)
        # an arm left with no unit has no expected count: the table does not show the dependence
        if min(tested.shape) > 1 and by_arm.all():
            expected = np.outer(by_bin, by_arm) / tested.sum()
            chi = ((tested - expected) ** 2 / expected).sum()
            if special.chdtrc((tested.shape[0] - 1) * (tested.shape[1] - 1), chi) < FLAG:
                return True
        if table.shape[1] <= 2 or len(tested) == len(table):
            return False
        table = np.delete(table, np.argmin(table.sum(axis=0)), axis=1)


def kept_cells(n: np.ndarray, bins: Sequence[np.ndarray], compared: np.ndarray) -> np.ndarray:
    """The cells a set keeps: a bin in which a compared arm has no unit leaves, with its cells,
    until none does.
    """
    nc = n[:, compared]
    keep = n.sum(axis=1) > 0
    before = None
    while before != (before := keep.sum()):
        for b in bins:
            per = _by_place(_places(b[keep], nc.shape[1]), nc[keep], int(b.max()) + 1)
            keep &= ~(per == 0).any(axis=1)[b]
    return keep


def weights_of(
    n: np.ndarray, bins: Sequence[np.ndarray], compared: np.ndarray, keep: np.ndarray
) -> np.ndarray:
    """The weight of each cell of `keep` (`kept_cells`) for each compared arm.

    `n` holds the set's units by cell and arm. Each compared arm's weights spread it over each
    property's bins as the set's units are spread, in rounds that stop once settled or after
    SWEEPS.
    """
    cells = n[keep][:, compared]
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
    for _ in range(SWEEPS):
        for i, t in enumerate(shares):
            current = share(i, cells * w)
            factor = np.divide(t[:, None], current, out=np.zeros_like(current), where=current > 0)
            w *= factor[kept[i]]
        if len(kept) == 1:
            break
        x = cells * w
        worst = max(np.abs(share(i, x) - t[:, None]).max() for i, t in enumerate(shares))
        if worst < SETTLED:
            break
    return w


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
    of the squares of their outcomes. `bins` gives each property's bin of each cell. `keep` is what
    `kept_cells` gives, where the caller has it.
    """
    if keep is None:
        keep = kept_cells(n, bins, compared)
    if not keep.any():
        return None
    w = weights_of(n, bins, compared, keep)
    counts = n[keep][:, compared]
    s, q = s[keep][:, compared], q[keep][:, compared]
    sw = (counts * w).sum(axis=0)
    sw2 = (counts * w * w).sum(axis=0)
    mean = (w * s).sum(axis=0) / sw
    squares = (w * w * q).sum(axis=0) - 2 * mean * (w * w * s).sum(axis=0) + mean * mean * sw2
    return Weighed(mean, np.maximum(squares / sw**2, 0), sw**2 / sw2)


def cells_of(codes: Sequence[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    """The combinations of the properties' bins that occur: each unit's, and each property's bin
    in each. `codes` holds each property's bin of each unit, from 0.
    """
    widths = [int(code.max()) + 1 for code in codes]
    if math.prod(widths) < 2**62:
        cross = np.zeros(codes[0].shape, dtype=np.int64)
        for code, width in zip(codes, widths, strict=True):
            cross = cross * width + code
        _, first, of = np.unique(cross, return_index=True, return_inverse=True)
    else:
        rows = np.stack(codes, axis=1)
        _, first, of = np.unique(rows, axis=0, return_index=True, return_inverse=True)
    return of, [code[first] for code in codes]


def _places(bin_: np.ndarray, k: int) -> np.ndarray:
    """Each (cell, arm) pair's place in a (bin, arm) matrix, flattened: a property's sums use it."""
    return (bin_[:, None] * k + np.arange(k)).ravel()


def _by_place(places: np.ndarray, cells: np.ndarray, width: int) -> np.ndarray:
    """The sums of a (cells, arms) matrix by bin, given each place from `_places`: a (width, arms)
    array."""
    k = cells.shape[1]
    return np.bincount(places, weights=cells.ravel(), minlength=width * k).reshape(width, k)
