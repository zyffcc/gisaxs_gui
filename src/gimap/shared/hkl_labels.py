"""One hkl label for a peak that lies on several reflections of one phase.

The assignment (Physics and Methods 7.10, eq. 7.42) names the reflection nearest the fitted q and lists the others
within the window. When two reflections of the same phase lie that close (110 and 002 of a tetragonal perovskite),
the nearest one changes from frame to frame with the noise in q: the label joins them, ordered by q_hkl, so the same
peak keeps the name ``002/110`` in every frame.
"""

from __future__ import annotations

from typing import Any, Mapping


SHOWN = 3
"""At most this many hkl in a label, then ``/…`` (at large q many reflections of one phase lie within a window)."""


def hkl_label(record: Mapping[str, Any]) -> str:
    """The hkl of an assigned peak and those of the same phase also within its window, by q_hkl (``002/110``)."""
    labels = [(record.get("q_hkl") or 0.0, str(record.get("hkl") or ""))]
    labels += [(other.get("q_hkl") or 0.0, str(other.get("hkl") or "")) for other in record.get("alternatives") or ()
               if other.get("phase") == record.get("phase") and other.get("hkl")]
    names = list(dict.fromkeys(label for _, label in sorted(labels) if label))
    return "/".join(names[:SHOWN]) + ("/…" if len(names) > SHOWN else "")


__all__ = ["SHOWN", "hkl_label"]
