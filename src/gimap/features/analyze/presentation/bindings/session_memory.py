"""What Analyze remembers between sessions for the person: recently opened data and the last set-up.

* **Recent** — every file or folder opened (dialog, drop, Start page, Batch Export) is remembered,
  newest first, at most ``MAX_RECENT`` (settings ``analyze.recent``); File ▸ Open Recent and the Start
  page list them. Paths that no longer exist are left out.
* **Last set-up** — when Analyze closes after a frame was analysed, the set-up (geometry profile,
  masks, corrections, cut regions … as a settings file) is written to ``last_analyze_setup.json`` in
  the user folder. The next session offers it once, when its first frame is shown — never applied
  without asking, since a new beamtime may need other settings.
* **Instrument resolutions** — every calibrant given as the instrument's resolution (Use as Instrument Resolution)
  is kept with the date it was given, newest first, at most ``MAX_RESOLUTIONS`` (settings
  ``analyze.instrument_resolutions``); Fit Peaks in a Window offers the newest one of the frame's set-up, never takes
  it unasked. Clear forgets it.
"""

from __future__ import annotations

import datetime
import json
from dataclasses import replace
from pathlib import Path
from typing import Optional

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.instrument_resolution import InstrumentResolution
from src.gimap.shared.numbers import applied_angle

from ...application import settings_from_record, settings_record

MAX_RECENT = 8
RECENT_KEY = "recent"
MAX_RESOLUTIONS = 6
RESOLUTIONS_KEY = "instrument_resolutions"
SECTION = "analyze"


class SessionMemoryMixin:
    """Needs ``view_model`` (with ``settings`` and ``last_setup_path``), ``settings_summary``, ``_read_settings``."""

    _setup_offered = False

    # -- recent data ---------------------------------------------------------------------

    def recent_paths(self) -> list[Path]:
        settings = self.view_model.settings
        if settings is None:
            return []
        try:
            values = settings.get(SECTION, RECENT_KEY, []) or []
        except Exception:
            return []
        return [Path(value) for value in values if isinstance(value, str) and Path(value).exists()][:MAX_RECENT]

    def remember_recent(self, paths) -> None:
        settings = self.view_model.settings
        if settings is None or not paths:
            return
        try:
            known = [str(value) for value in (settings.get(SECTION, RECENT_KEY, []) or []) if isinstance(value, str)]
        except Exception:
            known = []
        new = [str(Path(path)) for path in paths]
        folded = {item.casefold() for item in new}
        merged = new + [item for item in known if item.casefold() not in folded]
        try:
            settings.set(SECTION, RECENT_KEY, merged[:MAX_RECENT])
            settings.save()
        except Exception:
            pass

    def forget_recent(self, path) -> bool:
        """Take ``path`` off Recent (it could not be opened); ``True`` when it was there."""
        settings = self.view_model.settings
        if settings is None:
            return False
        try:
            known = [str(value) for value in (settings.get(SECTION, RECENT_KEY, []) or []) if isinstance(value, str)]
            kept = [item for item in known if item.casefold() != str(Path(path)).casefold()]
            if len(kept) == len(known):
                return False
            settings.set(SECTION, RECENT_KEY, kept)
            settings.save()
        except Exception:
            return False
        return True

    def clear_recent(self) -> None:
        settings = self.view_model.settings
        if settings is not None:
            try:
                settings.set(SECTION, RECENT_KEY, [])
                settings.save()
            except Exception:
                pass

    # -- instrument resolutions -----------------------------------------------------------

    def saved_resolutions(self) -> list[tuple[InstrumentResolution, str]]:
        """The calibrants kept from earlier, (resolution, the date it was given), newest first."""
        settings = self.view_model.settings
        if settings is None:
            return []
        try:
            items = settings.get(SECTION, RESOLUTIONS_KEY, []) or []
        except Exception:
            return []
        read = [InstrumentResolution.from_stored(item) for item in items if isinstance(item, dict)]
        return [item for item in read if item is not None]

    def saved_resolution_for(self, geometry) -> Optional[tuple[InstrumentResolution, str]]:
        """The newest kept calibrant of the set-up of ``geometry`` (its distance, wavelength and pixel size)."""
        values = [getattr(geometry, name, None) for name in ("distance_m", "wavelength_angstrom", "pixel_size_x_m",
                                                             "pixel_size_y_m")]
        if not all(isinstance(value, (int, float)) and value > 0 for value in values):
            return None  # (a set-up not complete: nothing to compare)
        for resolution, given in self.saved_resolutions():
            if not resolution.differences(values[0], values[1], (values[2], values[3])):
                return resolution, given
        return None

    def remember_resolution(self, resolution: InstrumentResolution) -> None:
        """Keep ``resolution`` first; a calibrant kept already keeps the date it was first given."""
        kept = self.saved_resolutions()
        given = next((date for item, date in kept if item.same(resolution)), "") or datetime.date.today().isoformat()
        others = [(item, date) for item, date in kept if not item.same(resolution)]
        self._store_resolutions([(resolution, given), *others][:MAX_RESOLUTIONS])

    def forget_resolution(self, resolution: InstrumentResolution) -> None:
        self._store_resolutions([(item, date) for item, date in self.saved_resolutions() if not item.same(resolution)])

    def _store_resolutions(self, items) -> None:
        settings = self.view_model.settings
        if settings is None:
            return
        try:
            settings.set(SECTION, RESOLUTIONS_KEY, [resolution.stored(given) for resolution, given in items])
            settings.save()
        except Exception:
            pass

    # -- the last set-up -----------------------------------------------------------------

    def save_last_setup(self) -> Optional[Path]:
        """At the end of a session in which a frame was analysed: keep its set-up for the next one."""
        path = getattr(self.view_model, "last_setup_path", None)
        if path is None or self.view_model.state.analysis is None:
            return None
        try:
            record = settings_record(self.view_model.current_settings())
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        except (OSError, ValueError, TypeError):
            return None
        return Path(path)

    def decline_last_setup(self) -> None:
        """A project was opened: its own set-up wins, so the last session's is not offered (and an offer shown
        already goes)."""
        self._setup_offered = True
        offer = getattr(self, "_setup_offer", None)
        self._setup_offer = None
        if offer is not None:
            try:
                offer.close()
            except RuntimeError:  # closed already
                pass

    def _offer_last_setup(self) -> None:
        """Once per session, with the first frame: “use the set-up of your last session?”."""
        if self._setup_offered:
            return
        self._setup_offered = True
        path = getattr(self.view_model, "last_setup_path", None)
        if path is None or not Path(path).exists():
            return
        try:
            last = settings_from_record(json.loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return
        current = self.view_model.current_settings()
        if last.pin_series_cuts is None:  # (written before the pin existed: using it would leave the pin as it is)
            last = replace(last, pin_series_cuts=current.pin_series_cuts)
        if settings_record(last) == settings_record(current):
            return  # nothing would change

        def notice():
            return trf("Use the set-up of your last session? {summary}", summary=_setup_summary(last))

        self._setup_offer = show_toast(
            self.window(), notice(), refresh=notice, level="info",
            action=(tr("Use It"), lambda: self._read_settings(path)), timeout_ms=15000,
        )


def _setup_summary(settings) -> str:
    parts = [settings.mode.upper() if settings.mode != "auto" else tr("GISAXS or GIWAXS by angle")]
    if settings.profile_name:
        parts.append(tr("profile “{name}”").format(name=settings.profile_name))
    if settings.incidence_deg is not None:  # an αi typed for the beamtime, not the profile's
        parts.append(trf("αi {value}°", value=f"{settings.incidence_deg:g}"))
    if settings.sample_roll_deg is not None:
        parts.append(f"ψ {applied_angle(settings.sample_roll_deg, settings.sample_roll_measurement)}°")
    regions = len(settings.giwaxs.regions) + len(settings.gisaxs.regions)  # (GIWAXS regions, GISAXS cuts)
    if regions:
        parts.append(tr("{n} cut regions").format(n=regions))
    shapes = len(settings.corrections.mask_shapes) + (1 if settings.corrections.mask_path else 0)
    if shapes:
        parts.append(tr("{n} masks").format(n=shapes))
    if settings.corrections.mirror_fill:
        parts.append(tr("mirror filling"))
    return " · ".join(parts)


__all__ = ["MAX_RECENT", "MAX_RESOLUTIONS", "SessionMemoryMixin"]
