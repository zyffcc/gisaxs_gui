"""The scale of a background frame from the dose of the sample and the background (Physics and Methods 4.6).

A background measured for 10 s and subtracted from a 30 s frame with scale 1 removes a third of what the frame
holds of it; the curves still look plausible. The dose follows the frame normalisation's own model, t_exp · M
(section 4.12): with a monitor from the header and an exposure time, the monitor is a rate (a flux, a ring current)
and the ratio is (t_I / t_B)(M_I / M_B); with a monitor and no exposure it is an integrated count, M_I / M_B; else
t_I / t_B. For a sum of N frames the header gives the sums: a rate is their mean weighted by the exposures
(``summed_header_values``). For a frame in transmission, with the sample's total transmission T (Normalisation) and the
background measurement's T_B (1 for air or the empty beam, the empty cell's or the buffer's transmission), both against
the empty beam: I = D_I T (S + S_B) and B = D_B T_B S_B, so S = (I − r (T/T_B) B) / (D_I T) and the scale is
r · T / T_B. In grazing incidence no constant scale is exact (the film attenuates the substrate's scattering by an
amount that depends on q and the exit angle), and the transmissions are not used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional

from .normalisation import EXPOSURE_KEY, HEADER, OFF, VALUE

MISMATCH = 0.02
"""Scale 1 is said to be wrong when the dose ratio differs from 1 by more than this (exposure times are exact,
monitors fluctuate by a few tenths of a percent)."""

EXPOSURES = "exposure times"
MONITOR = "monitor {key}"
EXPOSURES_AND_MONITOR = "exposure times and monitor {key}"
NO_BACKGROUND_EXPOSURE = "the background frame's header gives no exposure time"
NO_SAMPLE_EXPOSURE = "this frame's header gives no exposure time"
NO_BACKGROUND_MONITOR = "the background frame's header has no monitor {key}"
NO_SAMPLE_MONITOR = "this frame's header has no monitor {key}"
"""Where a ratio comes from, and why there is none (English: the interface translates them)."""


@dataclass(frozen=True)
class BackgroundRatio:
    """``value``: the sample's dose over the background's, or ``None`` with ``why``; ``source``: what it was taken
    from. ``exposures`` and ``monitors``: (sample, background), each ``None`` where not used or not known.
    ``transmissions``: the sample's and the background's transmission (T, T_B) entered for a frame in transmission,
    each ``None`` when not; ``transmitted``: ``value`` includes T / T_B."""

    value: Optional[float]
    source: str = ""
    why: str = ""
    exposures: tuple[Optional[float], Optional[float]] = (None, None)
    monitors: tuple[Optional[float], Optional[float]] = (None, None)
    monitor_key: Optional[str] = None
    transmissions: tuple[Optional[float], Optional[float]] = (None, None)
    transmitted: bool = False

    def record(self) -> dict:
        return {"value": self.value, "source": self.source or None, "why": self.why or None,
                "exposure_s": list(self.exposures), "monitor": list(self.monitors), "monitor_key": self.monitor_key,
                "transmissions": list(self.transmissions), "transmitted": self.transmitted}


def _transmission(value: Any) -> Optional[float]:
    t = _positive(value)
    return t if t is not None and t <= 1.0 else None


def with_transmissions(ratio: BackgroundRatio, sample: Optional[float], background: Optional[float]) -> BackgroundRatio:
    """``ratio`` of a frame in transmission with the sample's transmission ``sample`` and the background's
    ``background`` (each 0 < T ≤ 1, against the empty beam) kept, and the value times T / T_B when both are known
    (which can exceed 1: a dilute sample in a buffer that absorbs more than the solute)."""
    known = (_transmission(sample), _transmission(background))
    if ratio.value is None or None in known:
        return replace(ratio, transmissions=known)
    return replace(ratio, value=ratio.value * known[0] / known[1], transmissions=known, transmitted=True)


def _positive(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _exposure(header: Mapping[str, Any]) -> Optional[float]:
    return _positive((header or {}).get(EXPOSURE_KEY))


def _monitor(header: Mapping[str, Any], key: str) -> Optional[float]:
    return _positive(((header or {}).get("monitors") or {}).get(key))


def background_ratio(sample: Mapping[str, Any], background: Mapping[str, Any], normalisation=None,
                     frames: int = 1) -> BackgroundRatio:
    """The dose ratio of a frame (``sample``: its ``header_values``, of a sum of ``frames`` frames the sums) and a
    background frame (``background``: its ``header_values``), as the frame ``normalisation`` counts the dose."""
    exposure_source = getattr(normalisation, "exposure", OFF)
    t_sample = _exposure(sample)
    if t_sample is None and exposure_source == VALUE:  # the time typed for every frame: of a sum, N times it
        typed = _positive(getattr(normalisation, "exposure_s", None))
        t_sample = None if typed is None else typed * max(1, int(frames))
    t_background = _exposure(background)
    key = getattr(normalisation, "monitor_key", None) if getattr(normalisation, "monitor", OFF) == HEADER else None
    times = (t_sample, t_background)
    exposure_why = NO_BACKGROUND_EXPOSURE if t_background is None else NO_SAMPLE_EXPOSURE
    if key:
        m_sample, m_background = _monitor(sample, key), _monitor(background, key)
        if m_sample is not None and m_background is not None:
            monitors = (m_sample, m_background)
            if exposure_source == OFF:  # an integrated count: the dose itself
                return BackgroundRatio(m_sample / m_background, MONITOR.format(key=key), monitors=monitors,
                                       monitor_key=key)
            if t_sample is not None and t_background is not None:  # a rate (of a sum, its mean) times the exposure
                weighted = (sample.get("rates") or {}).get(key) if int(frames) > 1 else None
                rate = weighted if weighted is not None and weighted > 0 else m_sample / max(1, int(frames))
                return BackgroundRatio(t_sample / t_background * rate / m_background,
                                       EXPOSURES_AND_MONITOR.format(key=key), exposures=times,
                                       monitors=(rate, m_background), monitor_key=key)
            return BackgroundRatio(None, why=exposure_why, exposures=times, monitors=monitors, monitor_key=key)
        missing = (NO_BACKGROUND_MONITOR if m_background is None else NO_SAMPLE_MONITOR).format(key=key)
        if t_sample is not None and t_background is not None:  # the exposure alone, saying which monitor is missing
            return BackgroundRatio(t_sample / t_background, EXPOSURES, why=missing, exposures=times, monitor_key=key)
        return BackgroundRatio(None, why=missing, exposures=times, monitor_key=key)
    if t_sample is not None and t_background is not None:
        return BackgroundRatio(t_sample / t_background, EXPOSURES, exposures=times)
    return BackgroundRatio(None, why=exposure_why, exposures=times)


@dataclass(frozen=True)
class BackgroundScale:
    """The scale used (``value``), whether it came from the ratio (``auto``) and the ratio found. ``check``: what
    the Mask step asks to look at — ``"ratio"`` (scale 1 left while the dose ratio differs), ``"sum"`` (scale 1 left
    for a sum of frames with no exposure times), ``"transmission"`` (a frame in transmission with a dose ratio, Auto
    or scale 1, without the sample's or the background's transmission: the background behind the sample is attenuated
    by T / T_B, which the scale leaves out; after ``"ratio"``, which offers the dose ratio first),
    ``"transmission_scale"`` (a frame in transmission, scale 1, no dose
    ratio: the scale is the user's to enter, the dose ratio times T / T_B), else ``""``. An entered scale other than 1
    is the user's and never checked. ``in_transmission``: the frame is measured in transmission."""

    value: float
    auto: bool
    ratio: BackgroundRatio
    summed: int = 1
    in_transmission: bool = False

    @property
    def check(self) -> str:
        untouched = not self.auto and self.value == 1.0
        known = self.ratio.value is not None
        if untouched and known and abs(self.ratio.value - 1.0) > MISMATCH:
            return "ratio"
        if self.in_transmission and known and (untouched or self.auto) and None in self.ratio.transmissions:
            return "transmission"
        if untouched and not known and self.summed > 1:
            return "sum"
        if self.in_transmission and untouched and not known:
            return "transmission_scale"
        return ""

    @property
    def source(self) -> str:
        return self.ratio.source if self.auto else "entered"

    def record(self) -> dict:
        return {"value": float(self.value), "source": self.source, "auto": bool(self.auto), "check": self.check or None,
                "summed_frames": int(self.summed), "ratio": self.ratio.record(), "tolerance": MISMATCH,
                "in_transmission": bool(self.in_transmission)}


def _dose_text(ratio: Mapping[str, Any]) -> str:
    """``exposure times 30 s / 10 s``, ``monitor I0 3.6e+06 / 1.2e+06`` … (English, for the records)."""
    times, monitors = ratio.get("exposure_s") or [None, None], ratio.get("monitor") or [None, None]
    parts = []
    if ratio.get("source") and "exposure" in ratio["source"] and None not in times:
        parts.append(f"exposure times {times[0]:g} s / {times[1]:g} s")
    if ratio.get("source") and "monitor" in ratio["source"] and None not in monitors:
        parts.append(f"monitor {ratio.get('monitor_key')} {monitors[0]:.4g} / {monitors[1]:.4g}")
    if ratio.get("transmitted"):
        sample, background = ratio["transmissions"]
        parts.append(f"transmissions T = {sample:.4g}, T_B = {background:.4g}")
    return ", ".join(parts) or str(ratio.get("source") or "")


def record_line(record: Mapping[str, Any], name: str, index: int = 0) -> str:
    """The line of a curve file's ``#`` header and the run report for a background frame subtracted with
    ``record`` (``BackgroundScale.record``)."""
    ratio = record.get("ratio") or {}
    if record.get("auto"):
        how = f"dose ratio: {_dose_text(ratio)}"
    else:
        found = (f"; dose ratio {ratio['value']:.4g} from {_dose_text(ratio)}" if ratio.get("value") is not None
                 else f"; no dose ratio: {ratio.get('why')}" if ratio.get("why") else "")
        how = "entered" + found
    if int(record.get("summed_frames") or 1) > 1:
        how += f"; frame summed from {int(record['summed_frames'])}"
    return f"background frame: {name} (index {int(index)}) x {float(record['value']):.4g} ({how}), subtracted after the dark frame"


def background_scale(corrections, ratio: BackgroundRatio, summed: int = 1, *,
                     in_transmission: bool = False) -> BackgroundScale:
    """``corrections.background_scale``, or with ``background_scale_auto`` the dose ratio when there is one (for a
    frame ``in_transmission``, times T / T_B when the normalisation's transmission T and the background's
    ``background_transmission`` are both entered)."""
    if in_transmission:
        ratio = with_transmissions(ratio, getattr(getattr(corrections, "normalisation", None), "transmission", None),
                                   getattr(corrections, "background_transmission", None))
    auto = bool(getattr(corrections, "background_scale_auto", False)) and ratio.value is not None
    value = float(ratio.value) if auto else float(corrections.background_scale)
    return BackgroundScale(value, auto, ratio, max(1, int(summed)), bool(in_transmission))


__all__ = ["record_line", "EXPOSURES", "EXPOSURES_AND_MONITOR", "MISMATCH", "MONITOR", "NO_BACKGROUND_EXPOSURE", "NO_BACKGROUND_MONITOR",
           "NO_SAMPLE_EXPOSURE", "NO_SAMPLE_MONITOR", "BackgroundRatio", "BackgroundScale", "background_ratio",
           "background_scale", "with_transmissions"]
