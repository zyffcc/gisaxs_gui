"""What the single-curve page says about its curve: the Curve step's card (the points, the q range, the unit of q
and whether σ is in the file), the fitting range in its fields, and how the points are weighted.

σ decides how much a fit can be trusted, so where it is missing it is said as a warning — in the curve card and
in the Fit step — never only in a fold or a tooltip. With σ, the weighting is the residual plot's tooltip (its axis
Δ/σ shows on every step that σ is used).
"""

from __future__ import annotations

import math
from pathlib import Path

from src.gimap.app.presentation.i18n import tr, trf

from ...application.curve_intake import IntakeNote, SIGMA_ESTIMATED, intake_notes, sigma_level
from ...application.models import InSituSourceFrame
from ...application.single_fit import NM_PER_A, prepare_points
from ..intake_texts import note_text, warning_lines
from ..unit_texts import converted_note
from ..views.step_widgets import show_line
from .export_context import column_details
from .model_editor import WEIGHT_CHOICES

CURVE_LINE = "{points} points, |q| {low}–{high} nm⁻¹; {fitted} in the fitting range"
CURVE_TIP = "|q| {low_a}–{high_a} Å⁻¹"
SIGMA_FROM_FILE = "σ from the file"
NO_SIGMA_CARD = ("⚠ No σ in the file. Predict parameters: a relative σ of {percent} %, estimated from the scatter of "
                 "ln I about its trend. Refine and Search: ln I is fitted, every point weighted alike.")
NO_SIGMA_FIT = "⚠ No σ in the file: every point weighted alike"
"""The Fit step's line for Refine and Search; for Predict parameters it is ``curve_intake.SIGMA_ESTIMATED``, the
sentence the 1D Predict window and its records use for the same estimate."""
NO_SIGMA_WHY = ("No σ in the file: Refine and Search give every point the same relative weight (ln I is fitted).",
                "No σ in the file: Predict parameters takes a relative σ from the scatter of ln I about its trend "
                "(at least 1 %), the same in the 1D Predict window.")
"""What a missing σ means for each action of the Fit step (the warnings' tooltip)."""
OPENED = "Opened {name}."
WEIGHTED_TIP = "Residuals: {formula}. Each point is weighted by 1/σ from the file."


class CurveInfoMixin:
    """Needs the page's ``session``, ``_data()``, ``_unit_line()`` and the widgets of the Curve and Fit steps."""

    def _curve_folder(self, curve):
        """Shortest distinguishing folder for equal file names opened on this page."""
        if curve is None or not curve.path:
            return ""
        folder = InSituSourceFrame.from_token(curve.path).path.parent
        if not hasattr(self, "_curve_folders"):
            self._curve_folders = {}
        known = self._curve_folders.setdefault(curve.name, set())
        known.add(folder)
        if len(known) < 2:
            return ""
        for depth in range(1, len(folder.parts) + 1):
            tail = folder.parts[-depth:]
            if not any(other != folder and other.parts[-depth:] == tail for other in known):
                return Path(*tail).as_posix()
        return folder.as_posix()

    def _curve_title(self, curve):
        if curve is None:
            return ""
        parent = self._curve_folder(curve)
        return "/".join((parent, curve.name)) if parent else curve.name

    def _track_starting_model(self, curve):
        previous = self.session.curve
        self._curve_folder(curve)
        unchanged = (previous is getattr(self, "_carry_curve", None)
                     and self.session.model is getattr(self, "_initial_model", None))
        self._carry_curve = None
        if previous is None or not (self.session.edited or self.session.result_is_current()):
            return
        if unchanged and not self.session.result_is_current() and hasattr(self, "_carry_source"):
            self._carry_curve = curve
        elif previous.path != curve.path:
            self._carry_curve = curve
            self._carry_source = self._curve_title(previous)

    def _show_curve_identity(self, curve):
        title = self._curve_title(curve)
        if (curve is not None and curve is getattr(self, "_carry_curve", None)
                and self.session.model is self._initial_model and not self.session.result_is_current()):
            title = trf("{name} · Starting model from {previous}", name=title, previous=self._carry_source)
        self.curve_chip.setText(title)
        self.plot.set_title(converted_note(curve.source_unit) if curve is not None else "")  # q read ≠ q shown
        path = str(curve.path or "") if curve else ""
        self.curve_chip.setToolTip(title + "\n" + path if title != self._curve_title(curve) else path)

    def _project_file_changed(self, curve) -> bool:
        """The project's curve file is not the one saved with it (both SHA-256 known), and no fit on it since."""
        saved = getattr(self, "_project_digest", None)
        current = (curve.source or {}).get("sha256") if curve is not None else None
        return bool(saved and current and saved != current) and not self.session.result_is_current()

    def _curve_rail(self, curve, data) -> bool:
        if curve is None:
            self.step_rail.set_state("curve", "pending", tr("Open a curve"))
            return False
        if self._project_file_changed(curve):
            self.step_rail.set_state("curve", "warn", tr("File changed"))
            return True
        self.step_rail.set_state("curve", "ok", self._rail_points(0 if data is None else data.q.size))
        return False

    def _fill_curve_card(self) -> None:
        curve, problem = self.session.curve, ""
        try:
            data = self.session.data()
        except ValueError as exc:
            data, problem = None, tr(str(exc))
        full = None if curve is None else self.session.all_points()
        if curve is None or full is None or not full.q.size:  # the plot says how to open a curve
            self.curve_card.hide()
            self.curve_info.setText("")
            self.curve_card.setToolTip("")
            show_line(self.sigma_warning, "")
            show_line(self.weighting_note, "")
            show_line(self.curve_notes_label, "")
            return
        low, high = float(full.q.min()), float(full.q.max())
        for spin, value in ((self.range_min_spin, low), (self.range_max_spin, high)):
            spin.blockSignals(True)
            spin.setRange(0.0, high * 10)
        chosen = self.session.q_range or (low, high)
        self.range_min_spin.setValue(chosen[0])
        self.range_max_spin.setValue(chosen[1])
        for spin in (self.range_min_spin, self.range_max_spin):
            spin.blockSignals(False)
        fitted = 0 if data is None else data.q.size
        mode = self.session.model.weighting
        file_notes = self.curve_notes(predict=True)
        missing = any(n.kind == "sigma_estimated" for n in file_notes) or curve.sigma is None
        lines = [trf(CURVE_LINE, points=full.q.size, low=f"{low:.4g}", high=f"{high:.4g}", fitted=fitted)]
        saved = getattr(self, "_project_digest", None)
        current = (curve.source or {}).get("sha256")
        changed = self._project_file_changed(curve)
        if changed:
            lines.insert(0, trf("⚠ File changed. SHA-256 {old} → {new}. Previous range and exclusions reset.",
                                old=saved[:12], new=current[:12]))
        elif saved and current and saved == current:
            lines.append(trf("File matches the project (SHA-256 {digest}).", digest=current[:12]))
        source_curve, observation = getattr(self, "_cut_record", None) or (None, {})
        band = observation.get("qz_band") if source_curve is curve else None
        if isinstance(band, dict) and band.get("selection") == "pixel_centres":
            try:
                lo, hi = map(float, band["edges_A_inv"])
                pixels = int(band["pixels"])
                if math.isfinite(lo) and math.isfinite(hi) and lo < hi and pixels > 0:
                    lines.append(trf("qz {low}–{high} Å⁻¹ · {count} pixel centres", low=f"{lo:.6g}",
                                     high=f"{hi:.6g}", count=pixels))
            except (KeyError, ValueError, TypeError, OverflowError):
                pass
        mapping, ignored = column_details(curve)
        if mapping:
            lines.append(trf("Columns used: {mapping}", mapping=mapping))
            if ignored:
                columns = ", ".join(map(str, ignored[:5])) + (" …" if len(ignored) > 5 else "")
                lines.append(trf("Columns left out: {columns}", columns=columns))
        elif source_curve is curve and curve.path and not observation.get("curve_source"):
            # Plain text read by position. The optional fourth pixel count is not dQ.
            roles = "q 1 · I 2" + (" · σ 3" if curve.sigma is not None else "")
            lines.append(trf("Columns by position: {mapping}", mapping=roles))
        if not missing:
            lines.append(tr(SIGMA_FROM_FILE))
        if curve.dq is not None:
            lines.append(tr("dQ from the file"))
        notes = file_notes if mode == "file" else self.curve_notes()
        kept = [note for note in notes if note.kind == "nonpositive" and not note.values.get("left_out")]
        lines += [note_text(note) for note in kept]  # with σ they are fitted like any point: said, not a warning
        lines += [line for line in [self._unit_line()] if line]  # where its unit of q came from (the last line)
        self.curve_info.setText("\n".join(lines))
        self.curve_card.setToolTip(trf(CURVE_TIP, low_a=f"{low / NM_PER_A:.4g}", high_a=f"{high / NM_PER_A:.4g}"))
        self.curve_card.show()
        why = "\n".join(tr(text) for text in NO_SIGMA_WHY) if missing and mode == "file" else ""
        level = next((note.values["percent"] for note in file_notes if note.kind == "sigma_estimated"), "–")
        other = warning_lines(n for n in notes if n.kind != "sigma_estimated" and n not in kept)  # the unit, I ≤ 0
        predict = getattr(self, "method", lambda: "")() == "predict"
        if mode == "file":
            card = [trf(NO_SIGMA_CARD, percent=level)] if missing else []
            step = [tr(NO_SIGMA_FIT)] if missing else []
        else:
            card = [trf("Refine and Search use {weights}.", weights=tr(WEIGHT_CHOICES[mode]))]
            step = list(card)
        if problem:
            card.append("⚠ " + problem)
            step.append("⚠ " + problem)
        step += other
        if predict:
            step = ["⚠ " + trf(SIGMA_ESTIMATED, percent=level)] if missing else []
            step += warning_lines(n for n in file_notes if n.kind != "sigma_estimated" and
                                  (n.kind != "nonpositive" or n.values.get("left_out")))
        if changed:
            step.insert(0, tr("File changed. Check the q unit and range before fitting."))
        show_line(self.sigma_warning, "\n".join(card + other))
        show_line(self.weighting_note, "\n".join(step))
        # Results: next to the values, whatever was assumed of the curve they are of
        show_line(self.curve_notes_label, "\n".join(other + card))
        for label in (self.sigma_warning, self.weighting_note):
            label.setToolTip(why)

    def curve_notes(self, *, predict=False) -> list:
        """What is to be said of the curve as it is fitted (``application.curve_intake.IntakeNote``; ``kind``:
        ``q_unit``, ``sigma_estimated``, ``nonpositive``; the counts and numbers in ``values``)."""
        curve, session = self.session.curve, self.session
        if curve is None:
            return []
        try:
            mode = "file" if predict else session.model.weighting
            made = prepare_points(curve, session.side, session.q_range, session.excluded, weighting=mode)
        except ValueError:
            return []
        data = made.data
        estimated = mode == "file" and data.sigma is None
        count = made.negative + made.zero
        notes = intake_notes(curve.q, unit=curve.source_unit, unit_from=curve.unit_from,
                            level=sigma_level(data.q, data.intensity) if estimated else None,
                            negative=made.negative if mode == "file" else 0, zero=made.zero if mode == "file" else 0,
                            points=int(data.q.size), left_out=estimated,
                            invalid_sigma=made.invalid_sigma, unreadable=getattr(curve, "rows_left_out", 0))
        if mode != "file" and count:
            notes.append(IntakeNote("nonpositive", "{count} points with I ≤ 0 were left out for the selected weights.",
                                    {"count": count, "left_out": True}))
        return notes

    def _clear_open_notice(self):
        notice = getattr(self, "_open_notice", None)
        if notice is not None:
            from src.gimap.app.presentation.components.toast import visible_toasts
            if notice in visible_toasts(self.window()):
                notice.close()
            self._open_notice = None

    def _opened_status(self, name: str, note=None, *, opening=()) -> None:
        """The status line after a curve opened: ``note`` (its unit differs from the saved one) or “Opened …”, and
        what was assumed of the curve that changes a result (the unit's range, negative and zero intensities);
        ``opening``: what opening the curve did to the model, as ``(text, values)`` (the beam tail, tail_ranges.py;
        Background's lower limit, background_sign.py)."""
        said = [n for n in self.curve_notes() if n.kind in ("q_unit", "nonpositive", "sigma_invalid", "unreadable_rows")]
        warn = note or any(n.kind in ("q_unit", "sigma_invalid", "unreadable_rows") or n.values.get("left_out") for n in said)
        first = note or (lambda: trf(OPENED, name=name))
        changes = tuple(opening)
        tail = lambda: [trf(text, **values) for text, values in changes]  # noqa: E731
        self._open_notice = self._status(lambda: " ".join([first(), *(note_text(n) for n in said), *tail()]),
                                         "warning" if warn else "ok")

    def _residuals_tip(self, weighted: bool) -> str:
        """The residual plot's tooltip: its formula and, with σ, how the points are weighted."""
        if weighted:
            if self.session.model.weighting in ("relative", "poisson"):
                return trf("Residuals: {formula}", formula="Δ/σ = (I − model)/σ") + " · " + tr(
                    WEIGHT_CHOICES[self.session.model.weighting])
            return trf(WEIGHTED_TIP, formula="Δ/σ = (I − model)/σ")
        return tr("Residuals: {formula}").format(formula="Δ ln I = ln(I / model)")


__all__ = ["CURVE_LINE", "CurveInfoMixin", "NO_SIGMA_CARD", "NO_SIGMA_FIT", "OPENED", "SIGMA_FROM_FILE", "WEIGHTED_TIP"]
