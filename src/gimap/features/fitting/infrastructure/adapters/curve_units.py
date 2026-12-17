"""Read the q unit of a curve file using the shared column and comment rules."""

from pathlib import Path
from typing import Optional

from src.gimap.shared.curve_units import ANGSTROM, BOTH_UNITS, COMMENTS, NM, _units_in, q_header, stated_q_unit


def file_q_unit(path, *, preview_only: bool = False) -> Optional[str]:
    """The unit of q the file at ``path`` states (``stated_q_unit``), checking for conflicting later blocks.
    ``OSError`` when it cannot be read."""
    with Path(path).open(encoding="utf-8-sig", errors="replace") as stream:
        return q_header(stream, check_blocks=not preview_only)[1]


__all__ = ["ANGSTROM", "BOTH_UNITS", "NM", "file_q_unit", "stated_q_unit"]
