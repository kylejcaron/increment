"""Shared by the generators: tails from R, 50-digit numbers and the case-file writer."""

import json
import subprocess
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path

getcontext().prec = 50
_R = subprocess.Popen(
    ["R", "--vanilla", "--no-echo"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
)


def r(expression):
    """Evaluate an R expression and return its value, printed with 17 significant digits."""
    _R.stdin.write(f'cat(sprintf("%.17g", {expression}), "\\n")\n')
    _R.stdin.flush()
    return Decimal(_R.stdout.readline().strip())


def exact(value):
    """The rational number a decimal literal denotes."""
    return Fraction(str(value))


def dec(value):
    """A rational number at 50 significant digits."""
    return Decimal(value.numerator) / Decimal(value.denominator)


def write(family, source, tolerance, cases):
    """Write cases/<family>.json with one case per line."""
    head = json.dumps({"family": family, "source": source, "tolerance": tolerance})[:-1]
    rows = ",\n".join("  " + json.dumps(case) for case in cases)
    path = Path(__file__).parents[1] / f"{family}.json"
    path.write_text(f'{head}, "cases": [\n{rows}\n]}}\n')
