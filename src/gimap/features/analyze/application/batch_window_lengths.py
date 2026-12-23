"""The ``#`` line of a batch table of window fits on GISAXS frames whose peak is broad: its 2π/q is a length scale,
not the particles' distance, and it has no L (Physics and Methods 7.14, 8.4)."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

from src.gimap.shared.radial_peaks import BROAD_RELATIVE_WIDTH

BROAD_LINE = ("{peak} 2pi/q (nm): the peak is broader than {share:.0f} % of its q in {k} of {n} frames, as the "
              "correlation peak of particles on a surface is: its 2pi/q is an in-plane length scale, typically larger "
              "than their mean centre distance, since a falling form factor moves so broad a peak to lower q (a model "
              "fit gives the distance); its width is the spread of their distances, so it has no L")
_LENGTH = re.compile(r"^(.*) 2pi/q \(nm\)$")


def _number(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number


def broad_length_lines(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """One line per peak of a GISAXS window table (columns ``<peak> 2pi/q (nm)``) that is broad in some frame."""
    columns = dict.fromkeys(column for row in rows for column in row)
    peaks = [match.group(1) for column in columns if (match := _LENGTH.match(str(column)))]
    lines = []
    for peak in peaks:
        q = [_number(row.get(f"{peak} q (1/A)")) for row in rows]
        fwhm = [_number(row.get(f"{peak} FWHM (1/A)")) for row in rows]
        fitted = [(a, b) for a, b in zip(q, fwhm) if math.isfinite(a) and math.isfinite(b) and a > 0]
        broad = sum(1 for a, b in fitted if b > BROAD_RELATIVE_WIDTH * a)
        if broad:
            lines.append(BROAD_LINE.format(peak=peak, share=100 * BROAD_RELATIVE_WIDTH, k=broad, n=len(fitted)))
    return lines


__all__ = ["BROAD_LINE", "broad_length_lines"]
