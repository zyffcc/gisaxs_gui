"""The incidence angle of the file names (``application/name_values.py``), for frames whose header gives none.

While the frame on screen is a 0° preview and its name — or the names of at least half of the listed files — give
an angle, the note beside the αi field offers it. Once the person takes it, every frame whose header gives no αi
takes the one of its own name (a typed αi still takes the place of all); the note then says so with a link that
stops it. A set-up applied from a file turns it off (the names of another run may mean another angle); a project
keeps it.
"""

from __future__ import annotations

from typing import Optional

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.i18n import tr, trf

from ...application.name_values import NameValue, NamedAngles, name_incidence, named_angles
from .incidence import MISSING_NOTE, MISSING_TIP, USE_NAME_ACTION

NAMES_LINK = "The file name says {value}°: use the file names"
NAMES_LIST_LINK = "The file names give αi (e.g. {value}°): use them"
"""Offered on a frame whose own name gives none (a dark, a calibrant) when most of the listed names do."""
NAMES_NONE_HERE = "αi missing · 0° used: none in this file name"
NAMES_TYPED = "The typed αi is used, not the file names"
NAMES_HTML = '{note} · <a href="names">{link}</a>'
FROM_NAMES_NOTE = "αi from the file names"
STOP_LINK = "Don't use them"
"""Beside "αi from the file names": goes back to the αi of the headers and the field (not a task's Stop)."""
STOP_HTML = '{note} · <a href="stop">{link}</a>'
NAMES_USED = ("αi from the file names: {low}–{high}° ({angles} angles) in {n} of {total} files, e.g. {name} → "
              "{value}°.")
NAMES_USED_ONE = "αi from the file names: {value}° in {n} of {total} files, e.g. {name}."
NAMES_LEFT = "Frames whose header and name give none stay a 0° preview."
NAMES_STOPPED = "αi from the file names is no longer used."
FROM_NAME_TIP = "αi {value}° from the file name ({token}). An αi typed here takes its place."


def _degrees(value: float) -> str:
    return f"{float(value):g}"


class IncidenceNamesMixin:
    """Needs ``view_model``, ``incidence_note_label``, ``keep_incidence_for_folder``, ``run_analysis`` and
    ``_show_incidence_state``."""

    def _incidence_named(self) -> NamedAngles:
        return named_angles(self.view_model.state.files)

    def _incidence_names_offer(self) -> Optional[tuple[str, NameValue]]:
        """The link beside a missing αi and its angle: of the frame on screen's name, or of the first listed name
        when at least half of them give one (the frame on screen may be a dark or a calibrant)."""
        analysis = self.view_model.state.analysis
        own = name_incidence(analysis.path) if analysis is not None else None
        if own is not None:
            return NAMES_LINK, own
        named = self._incidence_named()
        return (NAMES_LIST_LINK, named.example[1]) if named.most and named.example is not None else None

    def _incidence_link(self, link: str) -> None:
        if link == "names":
            self.use_incidence_from_names(True)
        elif link == "stop":
            self.use_incidence_from_names(False)
        else:
            self.keep_incidence_for_folder()

    def _incidence_names_said(self) -> str:
        """What the file names give: the range of angles, how many files, an example."""
        named = self._incidence_named()
        if not named.named:
            return tr(NAMES_LEFT)
        name, value = named.example
        if len(named.angles) > 1:
            text = trf(NAMES_USED, low=_degrees(named.angles[0]), high=_degrees(named.angles[-1]),
                       angles=len(named.angles), n=named.named, total=named.total, name=name,
                       value=_degrees(value.value))
        else:
            text = trf(NAMES_USED_ONE, value=_degrees(value.value), n=named.named, total=named.total, name=name)
        return text + (" " + tr(NAMES_LEFT) if named.named < named.total else "")

    def use_incidence_from_names(self, on: bool) -> None:
        """Every frame whose header gives no αi takes the one of its file name (``on``), or no longer."""
        self.view_model.set_incidence_from_names(on)
        # (a toast: the status line says the analysis that follows; the note keeps it in its tooltip)
        show_toast(self.window(), self._incidence_names_said() if on else tr(NAMES_STOPPED), level="info")
        self._show_incidence_state()
        self.run_analysis()

    def _show_incidence_names(self, missing: bool, carried: bool) -> bool:
        """The note beside the αi field while the names are used, or while they could be (``missing``: the frame
        on screen is a 0° preview); ``False``: neither, or an αi typed for another folder says its own note."""
        label, state = self.incidence_note_label, self.view_model.state
        if state.incidence_from_names and not carried:
            analysis = state.analysis
            # (a 0° preview whose name gives an angle was analysed before the names were chosen: the run that
            # follows takes it)
            none_here = missing and (analysis is None or name_incidence(analysis.path) is None)
            note = NAMES_TYPED if state.incidence_deg is not None else NAMES_NONE_HERE if none_here else FROM_NAMES_NOTE
            label.setText(trf(STOP_HTML, note=tr(note), link=tr(STOP_LINK)))
            label.setToolTip(self._incidence_names_said())
            label.setVisible(True)
            return True
        offer = self._incidence_names_offer() if missing and not carried else None
        if offer is None:
            return False
        link, value = offer
        label.setText(trf(NAMES_HTML, note=tr(MISSING_NOTE), link=trf(link, value=_degrees(value.value))))
        label.setToolTip(tr(MISSING_TIP))
        label.setVisible(True)
        return True

    def _incidence_name_tip(self, analysis) -> Optional[str]:
        """The tooltip of the αi field while the frame's αi is that of its file name (``None``: it is not)."""
        metadata = (analysis.metadata or {}) if analysis is not None else {}
        token = metadata.get("incidence_name_token")
        if not token or self.view_model.state.incidence_deg is not None:
            return None
        return trf(FROM_NAME_TIP, value=_degrees(metadata["incidence_deg"]), token=token)


__all__ = ["FROM_NAME_TIP", "IncidenceNamesMixin", "NAMES_LINK", "NAMES_LIST_LINK", "NAMES_NONE_HERE", "NAMES_STOPPED",
           "NAMES_TYPED", "NAMES_USED", "NAMES_USED_ONE",
           "USE_NAME_ACTION"]
