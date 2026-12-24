"""A window that holds more than its peaks (Physics and Methods 7.14).

When a weighted fit without a halo scatters far more than its σ (χ²ᵣ above ``POOR_CHI2``) and the window reaches more
than ``WIDE_REACH`` FWHM beyond its outer peaks, the peaks are fitted again in the outer peaks ± ``NARROW_REACH`` FWHM
(twice: the second time from the first refit's widths). When that fit is better (χ²ᵣ at most ``POOR_CHI2`` or half
the first), a peak whose FWHM changes by more than ``WIDTH_CHANGE`` has its width, and so its Scherrer L, decided by
the window: the curve beyond the peak (a form-factor lobe, a curved background, another feature) is not the
straight background the fit assumes. Its FWHM and L are then not determined, and its note gives both widths and the
narrower window.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Callable, Optional, Sequence

from ..domain.peak_window import AS_WIDE, AT_EDGE, NOT_SIGNIFICANT, WIDTH_BY_WINDOW, WindowFit

POOR_CHI2 = 10.0
"""χ²ᵣ above which a fit is poor enough to test its window (as ``peak_window_table.SCATTERED_CHI2``)."""
WIDE_REACH = 4.0
"""A window reaching more than this many FWHM beyond its outer peaks on either side is tested."""
NARROW_REACH = 2.5
"""The narrower window: the outer peaks ± this many FWHM (inside the window)."""
WIDTH_CHANGE = 0.15
"""A peak whose FWHM changes by more than this share in the narrower window has its width decided by the window …"""
BETTER_SHARE = 0.5
"""… when the narrower fit is better: χ²ᵣ at most ``POOR_CHI2`` or this share of the first (a misfit of the curve
beyond the peak drops out; one of the peak's own shape does not, and its width is then not blamed on the window)."""
MIN_POINTS = 8
"""Fewest points per peak in the narrower window."""
WIDTH_IN_NARROW = ("FWHM {fwhm} Å⁻¹ in this window, {narrow} Å⁻¹ in {low} to {high} Å⁻¹ (the peaks ± {reach} FWHM, "
                   "χ²ᵣ = {chi2}): the window holds more than the peak, so narrow it before quoting FWHM or L")
"""The note of such a peak, after ``WIDTH_BY_WINDOW`` …"""
OR_HALO = "on an amorphous halo, fit the halo under the peak instead (Halo)"
"""… and on a wide-angle curve, after that."""
NO_SIZE_WINDOW = "no size: the window decides the width"
NARROW_COMMENT = ("narrower window: chi2_red {chi2} > {poor:g} and the window reaches more than {wide:g} FWHM beyond "
                  "the outer peaks, so they were fitted again in {axis} = {low} to {high} 1/A (the peaks +- {reach:g} "
                  "FWHM; chi2_red there {narrow_chi2}); {changed}")
"""The ``#`` line of a saved table on the narrower window."""
NARROW_CHANGED = "the FWHM of peak {numbers} changed by more than {share:g} %: no FWHM or L in this window"
NARROW_SAME = "every FWHM within {share:g} %: the window does not decide the widths"
NARROW_NOT_BETTER = "the fit there is not better, so the misfit is not the window's: the widths are kept"
TEMPLATES = (WIDTH_IN_NARROW,)


def _clean(fit: WindowFit) -> bool:
    return bool(fit.peaks) and all(
        math.isfinite(peak.center) and math.isfinite(peak.fwhm) and peak.fwhm > 0 and not peak.unresolved_with
        and not any(flag in peak.note for flag in (AS_WIDE, AT_EDGE, NOT_SIGNIFICANT)) for peak in fit.peaks)


def _about_peaks(fit: WindowFit, window: tuple[float, float], seeds: Sequence[float]) -> tuple[float, float]:
    """The outer peaks of ``fit`` ± ``NARROW_REACH`` FWHM, holding every starting peak, inside ``window``."""
    first = min(fit.peaks, key=lambda peak: peak.center)
    last = max(fit.peaks, key=lambda peak: peak.center)
    low = min([first.center - NARROW_REACH * first.fwhm, *(seed - 0.5 * first.fwhm for seed in seeds)])
    high = max([last.center + NARROW_REACH * last.fwhm, *(seed + 0.5 * last.fwhm for seed in seeds)])
    return max(window[0], low), min(window[1], high)


def reaches_far(fit: WindowFit, window: tuple[float, float]) -> bool:
    """Whether ``window`` reaches more than ``WIDE_REACH`` FWHM beyond the outer peaks of ``fit`` on either side."""
    first = min(fit.peaks, key=lambda peak: peak.center)
    last = max(fit.peaks, key=lambda peak: peak.center)
    return max((first.center - window[0]) / first.fwhm, (window[1] - last.center) / last.fwhm) > WIDE_REACH


def narrow_check(fit: WindowFit, window: tuple[float, float], seeds: Sequence[Any],
                 refit: Callable[[tuple[float, float], list], WindowFit]) -> dict[str, Any]:
    """The peaks of a poor fit refitted in the narrower window (``refit(window, start)``): ``window``, ``chi2_red``,
    ``fwhm``, ``fwhm_err`` (of every peak there) and ``changed`` (0-based, the peaks whose FWHM changed by more than
    ``WIDTH_CHANGE``); ``{}`` when the fit is not poor, a peak is at a limit, unresolved or not significant, the window
    does not reach far, or the refits fail. The caller tests only fits without a halo, which needs a wide window."""
    if not (fit.ok and fit.weighted and math.isfinite(fit.chi2_red) and fit.chi2_red > POOR_CHI2 and _clean(fit)):
        return {}
    if not reaches_far(fit, window):
        return {}
    starts = [float(seed["center"]) if isinstance(seed, dict) else float(seed) for seed in seeds]
    best, begin, narrow = None, fit.as_start(), _about_peaks(fit, window, starts)
    for _ in range(2):  # (the second time from the widths of the first refit, which are nearer the peaks' own)
        other = refit(narrow, begin)
        if (not other.ok or len(other.peaks) != len(fit.peaks) or not _clean(other)
                or other.points < MIN_POINTS * len(fit.peaks)):
            break
        best = (narrow, other)
        again = _about_peaks(other, window, starts)
        if abs(again[0] - narrow[0]) + abs(again[1] - narrow[1]) <= 0.05 * (narrow[1] - narrow[0]):
            break
        narrow, begin = again, other.as_start()
    if best is None:
        return {}
    narrow, other = best
    better = other.chi2_red <= max(POOR_CHI2, BETTER_SHARE * fit.chi2_red)
    changed = [index for index, (wide, near) in enumerate(zip(fit.peaks, other.peaks))
               if better and abs(wide.fwhm - near.fwhm) > WIDTH_CHANGE * near.fwhm]
    return {"window": [float(narrow[0]), float(narrow[1])], "chi2_red": float(other.chi2_red),
            "fwhm": [float(peak.fwhm) for peak in other.peaks],
            "fwhm_err": [float(peak.fwhm_err) for peak in other.peaks], "changed": changed, "better": better,
            "reach_fwhm": NARROW_REACH}


def with_narrow_check(rows: tuple, check: dict[str, Any], halo_possible: bool = False) -> tuple:
    """``rows`` with ``WIDTH_BY_WINDOW`` and ``WIDTH_IN_NARROW`` in the note of every peak whose width the window
    decides (``check["changed"]``), and no Scherrer size for it; ``OR_HALO`` too on a curve that can have a halo."""
    changed = set(check.get("changed", ()))
    if not changed:
        return rows
    low, high = check["window"]
    marked = []
    for index, row in enumerate(rows):
        if index not in changed:
            marked.append(row)
            continue
        said = WIDTH_IN_NARROW.format(fwhm=f"{row.fwhm:.3g}", narrow=f"{check['fwhm'][index]:.3g}", low=f"{low:.4g}",
                                      high=f"{high:.4g}", reach=f"{NARROW_REACH:g}", chi2=f"{check['chi2_red']:.3g}")
        parts = (row.note, WIDTH_BY_WINDOW, said, OR_HALO if halo_possible else "")
        marked.append(replace(row, note="; ".join(part for part in parts if part),
                              size_nm=None, size_err_nm=None, size_lower_bound=False, size_range_nm=None,
                              size_note=NO_SIZE_WINDOW))
    return tuple(marked)


def narrow_comment(check: dict[str, Any], chi2_red: float, axis: str = "q") -> Optional[str]:
    """The ``#`` line of a saved table on the narrower window, or ``None`` when none was tried."""
    if not check:
        return None
    changed = check.get("changed", ())
    said = (NARROW_CHANGED.format(numbers=", ".join(str(index + 1) for index in changed), share=100 * WIDTH_CHANGE)
            if changed else NARROW_SAME.format(share=100 * WIDTH_CHANGE) if check.get("better", True)
            else NARROW_NOT_BETTER)
    return NARROW_COMMENT.format(chi2=f"{chi2_red:.3g}", poor=POOR_CHI2, wide=WIDE_REACH, axis=axis,
                                 low=f"{check['window'][0]:.6g}", high=f"{check['window'][1]:.6g}",
                                 reach=NARROW_REACH, narrow_chi2=f"{check['chi2_red']:.3g}", changed=said)


__all__ = [
    "BETTER_SHARE", "MIN_POINTS", "NARROW_REACH", "NO_SIZE_WINDOW", "OR_HALO", "POOR_CHI2", "TEMPLATES", "WIDE_REACH",
    "WIDTH_CHANGE", "WIDTH_IN_NARROW",
    "narrow_check", "narrow_comment", "reaches_far", "with_narrow_check",
]
