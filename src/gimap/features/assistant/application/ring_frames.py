"""A powder or calibrant measured in transmission is not a sample of particles.

Analyze's Auto takes a frame without an incidence angle that shows complete sharp rings about the direct beam
(``analyze/domain/ring_frame.py``) as transmission at small angles; at wide angles SAXS is chosen in Analyze. When at
least three rings of a transmission frame are also narrow for their radius and for the gap to the next ring, they are
the Bragg rings of a powder, calibrant or ordered mesophase, and the run fits their peaks
(``powder_procedure``) instead of giving the numbers of a particle SAXS curve (``transmission_procedure``). A given αi
or technique is the person's statement and is never second-guessed."""

from __future__ import annotations

from typing import Optional

TRANSMISSION_ITEM = "technique"
POWDER_MIN_RINGS = 3
"""Complete powder rings a frame must show for its peaks to be fitted."""


def transmission_rings(workbench, status: Optional[dict], incidence_given: bool) -> Optional[int]:
    """The number of complete powder rings when the frame is to be analysed as a powder in transmission; ``None``
    otherwise (αi given or set, no geometry, a workbench that cannot look, or fewer powder rings than the rule asks
    for: the rings of a form factor are complete too, but broad)."""
    geometry = (status or {}).get("geometry") or {}
    if incidence_given or not geometry or abs(float(geometry.get("incidence_deg") or 0.0)) > 1e-9:
        return None
    look = getattr(workbench, "ring_frame", None)
    if look is None:
        return None
    try:
        found = look() or {}
    except Exception:  # a frame that cannot be judged is analysed as before
        return None
    powder = int(found.get("powder_rings") or 0)
    return powder if found.get("is_ring_frame") and powder >= POWDER_MIN_RINGS else None


__all__ = ["POWDER_MIN_RINGS", "TRANSMISSION_ITEM", "transmission_rings"]
