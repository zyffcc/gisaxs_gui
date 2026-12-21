"""Fit trend under the Parameter trend of a batch fit (Physics and Methods 11.21; User Manual, Series ▸ batch fit).

Folded: open, it fits the chosen model to the points between Fit from and Fit to at once and on every change, draws the
fitted curve over the points, and says the answer first (with its range, points and χ²ᵥ), then what may mislead or
why nothing is given and what to do. Avrami (JMAK) is offered against time (frame numbers with a caveat), α of a
straight line through Δd/d₀ only against a temperature in K or °C.
"""

from __future__ import annotations

import html
import math
import re
from typing import Optional

import numpy as np
from PyQt5.QtCore import QSignalBlocker

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.app.presentation.theme import set_role
from src.gimap.shared.numbers import format_number

from ...application.fit_trend import fit_parameter_trend, is_change, is_temperature, is_time, thermal_expansion
from ...domain.trend_fit import (
    AT_BOUND, AVRAMI, CHI2, DELAY, EXPONENTIAL, FEW, FEW_X, JUMP, LINE, MIN_POINTS, N_UNUSUAL, NO_PLATEAU, NO_STEP,
    NONPOSITIVE, NOT_CONVERGED, ORIGIN, PARAMETERS, POOR, POWER_LAW, SHORT_RANGE, TAU_LONG, TAU_SHORT, TIGHT,
    UNWEIGHTED,
    TrendFit, avrami_rate, transformed_fraction,
)

RANGE = "{low}–{high}{unit}"
FIT_CHI = ", χ²ᵥ = {chi2}"
"""(Numbers and symbols: not translated.)"""
FIT_UNWEIGHTED = ", unweighted"
LINE_RESULT = "Straight line ({range}, {points} points): slope {slope}, intercept {intercept}{fit}."
ALPHA_RESULT = ("Apparent thermal expansion along this spacing ({range}, {points} points): α = ({alpha}) × 10⁻⁶ "
                "K⁻¹{fit}.")
EXPONENTIAL_RESULT = ("Exponential approach ({range}, {points} points): τ = {tau}; y from {y0} at the first point to "
                      "{y_inf} at the limit{fit}.")
AVRAMI_RESULT = ("Avrami ({range}, t₀ = {t0}, {points} points): n = {n}, t½ = {t_half} after t₀ (half transformed at "
                 "{t50}); y from {y_a} before to {y_b} at the end{fit}.")
FREE_ORIGIN_LINE = ("With t₀ fitted as well: t₀ = {t0}, n = {n}, t½ = {t_half}. The errors above take t₀ as exact: "
                    "quote the line above if t₀ is known from the experiment, otherwise these.")
POWER_RESULT = ("Power law ({range}, x₀ = {x0}, {points} points; {skipped} at or before x₀ left out): β = {beta}, "
                "A = {A}{fit}.")
RATE_TIP = "k = ln 2 / t½ⁿ = {k} (in units of x⁻ⁿ): compare t½ between runs, not k, whose unit changes with n."
WHY = {
    FEW: "Not fitted: {points} points between Fit from and Fit to; this model needs at least {need}.",
    FEW_X: "Not fitted: fewer than {distinct} different x between Fit from and Fit to; this model needs them.",
    NOT_CONVERGED: "Not determined: the fit did not converge. Try another range or model.",
    AT_BOUND: "Not determined: a parameter stopped at the edge of its range. Check the range (and t₀ for Avrami).",
    POOR: ("Not determined: the model explains less than half of the scatter of the points (R² = {r2}). Try "
           "another model or range."),
    NO_PLATEAU: ("Not determined: the end of the transformation is not in the range (X = {last} at the last point, "
                 "below 0.85). Extend Fit to, or measure until the trend levels off."),
    JUMP: ("Not determined: too few points lie in the transformation (fewer than two between 10 % and 90 % "
           "transformed, or more than 25 % at the first point after t₀), so n cannot be told. Set t₀ to the start "
           "of growth, or use frames closer in time."),
    NO_STEP: "Not determined: the step from y_a to y_b is less than 5 times its error.",
    TAU_LONG: ("Not determined: the points do not settle τ (more than twice the range fitted, or its error above "
               "half its value): they cannot tell an exponential approach from a straight line. Extend Fit to, or fit "
               "a straight line."),
    TAU_SHORT: ("Not determined: τ is shorter than a third of the step between points: the change is faster than "
                "the frames."),
    NONPOSITIVE: "Not fitted: a power law needs every value in the range above 0.",
    SHORT_RANGE: ("Not determined: x − x₀ spans less than a factor of 2 in the range, so β cannot be told. Extend the "
                  "range, or set x₀ to the start."),
}
AXIS_AVRAMI = ("Not fitted: Avrami (JMAK) describes a transformation at constant temperature against time. Choose "
               "Time, or a logged time, in Frame axis above the Series map.")
NOTES = {
    CHI2: ("The residuals exceed the points' errors (χ²ᵥ = {chi2}): the model may not follow the trend, or the frames "
           "scatter more than their errors; the errors given are scaled by √χ²ᵥ."),
    TIGHT: ("The points scatter about the model much less than their errors (χ²ᵥ = {chi2}): their errors may be too "
            "large, or neighbouring frames share their errors (a common background or normalisation); the errors "
            "given rest on the points' errors, not on the scatter."),
    UNWEIGHTED: "The points have no errors: the fit is unweighted, its errors from the scatter about the model.",
    N_UNUSUAL: "n lies outside the usual 0.5–4.5 of JMAK: check t₀ and that the temperature was constant.",
    DELAY: "The trend stays flat for a while after t₀: set t₀ to the start of growth; a delay before it inflates n.",
}
ORIGIN_NOTE = ("The points put the start of growth at t₀ = {t0}, not at the t₀ entered: with t₀ fitted, n = {n} and "
               "t½ = {t_half}. If the transformation began then (an incubation time), set t₀ to it: n depends "
               "strongly on t₀.")
USE_ORIGIN = "Use t₀ = {t0}"
PER_UNIT = "per {unit}"
"""The slope's unit when y has none (an area in counts)."""
FRAME_TIME = "Frame numbers are used as time: this assumes frames equally spaced in time."
AREA_FRACTION = ("A peak area as the fraction transformed assumes the orientation and the dose stay the same; if the "
                 "texture changed, fit the ring's rDoC (its relative crystallinity over every orientation, from a "
                 "batch fit of the orientation of a ring) instead.")
POWER_ORIGIN = ("Assumes y → 0 at x₀: growth from a finite size (L³ − L₀³ = k t of ripening) gives a lower apparent "
                "β.")
CTE_NOTE = ("Apparent, along the direction of this cut: in a film on a substrate the in-plane expansion is held by "
            "the substrate and the out-of-plane one is larger than in the bulk. A heating stage that moves the sample "
            "shifts every q (the line above the plot says by how much here) unless a reference peak aligns the "
            "distance.")
ORIGIN_SYMBOL = {AVRAMI: "t₀", POWER_LAW: "x₀"}
"""The label of the entered origin: a symbol, the same in every language."""
FIT_NAME = {LINE: "straight line", EXPONENTIAL: "exponential approach", AVRAMI: "Avrami (JMAK)",
            POWER_LAW: "power law"}
"""The fitted curve's name in the figure's legend (figure content: English)."""


def _unit(label: str) -> str:
    found = re.search(r"\(([^()]*)\)\s*$", str(label or ""))
    return found.group(1).strip() if found else ""


def _error_text(error: float) -> str:
    """Two significant digits without an exponent (100, not 1e+02), or nan."""
    if not math.isfinite(error):
        return "nan"
    if error == 0 or not 1e-6 <= abs(error) < 1e9:
        return f"{error:.2g}"
    return np.format_float_positional(error, precision=2, unique=False, fractional=False, trim="-")


def _value(fit: TrendFit, name: str, unit: str = "") -> str:
    text = format_number(fit.value(name), fit.error(name))
    return f"{text} {unit}" if unit else text


class SeriesTrendFitMixin:
    """Needs the widgets of ``SeriesFitView._setup_trend_fit``, ``_series_fit_entries``, ``_series_fit_axis`` and
    the Series axis (``_series_map``, ``_series_axis_kind``, ``_series_quantity``)."""

    _trend_fit: Optional[TrendFit] = None
    _trend_fit_key = None
    _trend_fit_auto = (math.nan, math.nan)
    _trend_fit_origin = math.nan  # the t₀ the data give (the link in the note), or NaN
    _trend_fit_saved: tuple = (None, ())
    """What the saved table adds to the fit: α (value, 1σ, per K) or None, and the caveats said (English)."""

    def _connect_trend_fit(self) -> None:
        self.trend_fit_section.expandedChanged.connect(lambda _open: self._series_fit_draw_trend())
        self.trend_fit_note.linkActivated.connect(self._trend_use_origin)
        self.trend_fit_model.currentIndexChanged.connect(self._trend_model_chosen)
        for spin in (self.trend_fit_from, self.trend_fit_to, self.trend_fit_origin):
            spin.valueChanged.connect(lambda _value: self._series_fit_draw_trend())
        self._trend_model_chosen()

    def _trend_use_origin(self, _link: str = "") -> None:
        if math.isfinite(self._trend_fit_origin):
            self.trend_fit_origin.setValue(self._trend_fit_origin)  # (refits at once)

    def _trend_model(self) -> str:
        return str(self.trend_fit_model.currentData() or LINE)

    def _trend_model_chosen(self, *_args) -> None:
        model = self._trend_model()
        self.trend_fit_origin_label.setText(ORIGIN_SYMBOL.get(model, ORIGIN_SYMBOL[POWER_LAW]))
        self.trend_fit_origin_label.setVisible(model in (AVRAMI, POWER_LAW))
        self.trend_fit_origin.setVisible(model in (AVRAMI, POWER_LAW))
        self.trend_fit_origin.setToolTip(tr("Avrami: the start of the transformation (not fitted)") if model == AVRAMI
                                         else tr("Power law: the x at which y would be 0 (not fitted)"))
        with QSignalBlocker(self.trend_fit_origin):
            self.trend_fit_origin.setValue(self.trend_fit_from.value() if model == AVRAMI else 0.0)
        if hasattr(self, "_series_fit_entries"):
            self._series_fit_draw_trend()

    def _trend_axis(self, entries) -> tuple[str, str]:
        """``(kind, unit)`` of the trend's x: ``frame``, ``time`` (s) or ``quantity`` (its unit, maybe empty)."""
        series = getattr(self, "_series_map", None)
        if series is None or self._series_fit_axis(entries) is None:
            return "frame", ""
        kind = self._series_axis_kind(series)
        if kind == "time":
            return kind, "s"
        found = self._series_quantity(series) if kind == "quantity" else None
        return kind, str(getattr(found, "unit", "") or "")

    def _trend_reset_range(self, x: np.ndarray, y: np.ndarray, key, axis) -> None:
        """Fit from and Fit to the first and last point: for another parameter or frame axis, and while they still
        hold the values set here (a batch that is still running adds frames); t₀ follows Fit from the same way."""
        shown = x[np.isfinite(x) & np.isfinite(y)]
        if not shown.size:
            return
        low, high = float(shown.min()), float(shown.max())
        new = (key, axis) != self._trend_fit_key
        self._trend_fit_key = (key, axis)
        if new:  # the axis' unit beside each value, and decimals to a thousandth of the range
            unit = str(axis[-1][1] if isinstance(axis[-1], tuple) else "")
            decimals = min(4, max(0, 3 - math.floor(math.log10(high - low)))) if high > low else 2
            for spin in (self.trend_fit_from, self.trend_fit_to, self.trend_fit_origin):
                spin.setSuffix(f" {unit}" if unit else "")
                with QSignalBlocker(spin):
                    spin.setDecimals(decimals)
        step = 10.0 ** -self.trend_fit_from.decimals()  # rounded outwards: the first and last points stay in range
        low = round(math.floor(low / step + 1e-9) * step, 12)  # (1e-9: 0.6 / 0.1 is 5.999…)
        high = round(math.ceil(high / step - 1e-9) * step, 12)
        auto_low, auto_high = self._trend_fit_auto
        spins = [(self.trend_fit_from, auto_low, low), (self.trend_fit_to, auto_high, high)]
        if self._trend_model() == AVRAMI:
            spins.append((self.trend_fit_origin, auto_low, low))
        for spin, before, value in spins:
            if new or math.isnan(before) or math.isclose(spin.value(), before, abs_tol=0.5 * step):
                with QSignalBlocker(spin):
                    spin.setValue(value)
        self._trend_fit_auto = (low, high)

    def _series_trend_fit(self, entries, key, x: np.ndarray, y: np.ndarray, y_label: str):
        """Fit the model when Fit trend is open and say the result; the fitted curve ``(x, y, name)`` to draw, or
        ``None``."""
        self._trend_reset_range(x, y, key, (id(getattr(self, "_series_fit_run", None)), y_label,
                                            self._trend_axis(entries)))
        self._trend_fit, self._trend_fit_saved, self._trend_fit_origin = None, (None, ()), math.nan
        result, note = self.trend_fit_result, self.trend_fit_note
        if not self.trend_fit_section.is_expanded() or key is None:
            result.clear()
            result.setToolTip("")
            note.hide()
            return None
        model = self._trend_model()
        kind, x_unit = self._trend_axis(entries)
        caveats = []  # (English: words of the saved table, translated on the page)
        if model == AVRAMI and kind == "quantity" and not is_time(x_unit):
            self._trend_say(tr(AXIS_AVRAMI), [], refused=True)
            return None
        if model == AVRAMI and kind == "frame":
            caveats.append(FRAME_TIME)
        rows = [entry.values if entry.ok else None for entry in entries]
        origin = self.trend_fit_origin.value() if model in (AVRAMI, POWER_LAW) else None
        fit, values = fit_parameter_trend(rows, key, x, model, x_from=self.trend_fit_from.value(),
                                          x_to=self.trend_fit_to.value(), origin=origin)
        self._trend_fit = fit
        y_unit = _unit(y_label)
        free, link = fit.free_origin if ORIGIN in fit.notes else {}, ""
        if free:  # the data put t₀ elsewhere: said with what it gives, refused or not, and one click sets it
            unit = f" {x_unit}" if x_unit else ""
            caveats.insert(0, (ORIGIN_NOTE, {"t0": format_number(*free["t0"]) + unit, "n": format_number(*free["n"]),
                                             "t_half": format_number(*free["t_half"]) + unit}))  # (first: the link)
            value, error = free["t0"]  # (to the precision of its error, as the note gives it)
            digits = 1 - math.floor(math.log10(error)) if error > 0 else self.trend_fit_origin.decimals()
            self._trend_fit_origin = round(value, min(max(digits, 0), self.trend_fit_origin.decimals()))
            link = str(trf(USE_ORIGIN, t0=f"{self._trend_fit_origin:.4g}{unit}"))
        if not fit.ok:
            self._trend_say(self._trend_why(fit), self._trend_words(caveats), refused=True, link=link)
            self._trend_fit_saved = (None, tuple(caveats))
            return None
        text = self._trend_result(fit, values, key, kind, x_unit, y_unit)
        caveats.extend((NOTES[code], {"chi2": f"{fit.chi2r:.3g}"}) for code in fit.notes if code in NOTES)
        if model == AVRAMI and "area" in str(key).lower():
            caveats.append(AREA_FRACTION)
        if model == POWER_LAW:
            caveats.append(POWER_ORIGIN)
        alpha = None
        if model == LINE and is_change(key) and kind == "quantity" and is_temperature(x_unit):
            caveats.append(CTE_NOTE)
            alpha = thermal_expansion(fit, values)
        self._trend_say(text, self._trend_words(caveats), refused=False, link=link)
        self._trend_fit_saved = (alpha, tuple(caveats))
        if model == AVRAMI:
            k, k_error = avrami_rate(fit)
            result.setToolTip(str(trf(RATE_TIP, k=format_number(k, k_error))))
        grid, fitted = fit.curve
        return grid, fitted, FIT_NAME[model]

    @staticmethod
    def _trend_words(caveats, translate=True) -> list[str]:
        words = []
        for caveat in caveats:
            template, values = caveat if isinstance(caveat, tuple) else (caveat, {})
            words.append(str(trf(template, **values)) if translate else template.format(**values))
        return words

    def _trend_result(self, fit: TrendFit, values, key, kind: str, x_unit: str, y_unit: str) -> str:
        low, high = fit.x_range
        span = RANGE.format(low=f"{low:.4g}", high=f"{high:.4g}", unit=f" {x_unit}" if x_unit else "")
        suffix = FIT_CHI.format(chi2=f"{fit.chi2r:.3g}") if fit.weighted else str(tr(FIT_UNWEIGHTED))
        common = {"range": span, "points": fit.points, "fit": suffix}
        per = f"{y_unit}/{x_unit}" if y_unit and x_unit else y_unit or (str(trf(PER_UNIT, unit=x_unit)) if x_unit
                                                                          else "")
        if fit.model == LINE:
            if is_change(key) and kind == "quantity" and is_temperature(x_unit):
                alpha, error = thermal_expansion(fit, values)
                return str(trf(ALPHA_RESULT, alpha=format_number(alpha * 1e6, error * 1e6), **common))
            return str(trf(LINE_RESULT, slope=_value(fit, "b", per), intercept=_value(fit, "a", y_unit), **common))
        if fit.model == EXPONENTIAL:
            return str(trf(EXPONENTIAL_RESULT, tau=_value(fit, "tau", x_unit), y0=_value(fit, "y0", y_unit),
                           y_inf=_value(fit, "y_inf", y_unit), **common))
        if fit.model == AVRAMI:
            unit = f" {x_unit}" if x_unit else ""
            text = str(trf(AVRAMI_RESULT, t0=f"{fit.origin:.4g}{unit}", n=_value(fit, "n"),
                           t_half=_value(fit, "t_half", x_unit),
                           t50=format_number(fit.origin + fit.value("t_half"), fit.error("t_half")) + unit,
                           y_a=_value(fit, "y_a", y_unit), y_b=_value(fit, "y_b", y_unit), **common))
            free = fit.free_origin
            if free and ORIGIN not in fit.notes:  # (when it differs, the note says so, with a link)
                text += "\n" + str(trf(FREE_ORIGIN_LINE, t0=format_number(*free["t0"]) + unit,
                                        n=format_number(*free["n"]), t_half=format_number(*free["t_half"]) + unit))
            return text
        x0 = f"{fit.origin:.4g}" + (f" {x_unit}" if x_unit else "")
        return str(trf(POWER_RESULT, x0=x0, skipped=fit.skipped, beta=_value(fit, "beta"), A=_value(fit, "A"),
                       **common))

    def _trend_why(self, fit: TrendFit) -> str:
        template = WHY.get(fit.why, WHY[NOT_CONVERGED])
        last = float(transformed_fraction(fit, [fit.x_range[1]])[0]) if fit.why == NO_PLATEAU else math.nan
        need = max(MIN_POINTS, len(PARAMETERS[fit.model]) + 3)
        return str(trf(template, points=fit.points, need=need, distinct=len(PARAMETERS[fit.model]) + 1,
                       r2=f"{fit.r2:.2f}", last=f"{last:.2f}"))

    def _trend_say(self, text: str, notes, *, refused: bool, link: str = "") -> None:
        self.trend_fit_result.setText(str(text))
        self.trend_fit_result.setToolTip("")
        set_role(self.trend_fit_result, "warning" if refused else "")
        lines = [html.escape(str(note)) for note in notes]
        if link:
            lines[0] += f' <a href="origin">{html.escape(link)}</a>'  # (after the note that gives this t₀)
        self.trend_fit_note.setText("<br>".join(lines))
        set_role(self.trend_fit_note, "warning" if notes else "")
        self.trend_fit_note.setVisible(bool(notes))

    def _trend_fit_comments(self) -> list[str]:
        """The fit's lines for a saved trend table (empty when Fit trend is closed or nothing was fitted)."""
        fit = self._trend_fit
        if fit is None or not self.trend_fit_section.is_expanded():
            return []
        lines = [f"fit trend: {FIT_NAME[fit.model]} between x = {fit.x_range[0]:.6g} and {fit.x_range[1]:.6g}, "
                 f"{fit.points} points, " + ("weighted by 1/sigma^2" if fit.weighted else "unweighted")
                 + (f", origin {fit.origin:.6g}" if math.isfinite(fit.origin) else "")]
        alpha, caveats = self._trend_fit_saved
        notes = [f"fit trend, note: {words}" for words in self._trend_words(caveats, translate=False)]
        if not fit.ok:
            return lines + [f"fit trend: not determined ({fit.why})"] + notes
        parameters = ", ".join(f"{name} = {value:.6g} +- {_error_text(error)}"
                               for name, (value, error) in fit.parameters.items())
        lines.append(f"fit trend: {parameters}" + (f", chi2_reduced = {fit.chi2r:.4g}" if fit.weighted else "")
                     + " (Physics and Methods 11.21)")
        if fit.model == AVRAMI:
            k, k_error = avrami_rate(fit)
            lines.append(f"fit trend: k = ln 2 / t_half^n = {k:.6g} +- {_error_text(k_error)} (x units^-n)")
        if fit.free_origin:
            refit = ", ".join(f"{name} = {fit.free_origin[name][0]:.6g} +- {_error_text(fit.free_origin[name][1])}"
                              for name in ("t0", "n", "t_half"))
            lines.append(f"fit trend: with t0 fitted as well: {refit}")
        if alpha is not None:
            lines.append(f"fit trend: apparent linear thermal expansion along this spacing alpha = "
                         f"{alpha[0] * 1e6:.6g} +- {_error_text(alpha[1] * 1e6)} x 1e-6 1/K")
        return lines + notes

    def _trend_fit_column(self, x: np.ndarray) -> Optional[np.ndarray]:
        """The fitted model at every frame inside the range (NaN outside), or ``None``."""
        from ...domain.trend_fit import model_values

        fit = self._trend_fit
        if fit is None or not fit.ok or not self.trend_fit_section.is_expanded():
            return None
        x = np.asarray(x, dtype=float)
        inside = (x >= fit.x_range[0]) & (x <= fit.x_range[1])
        values = model_values(fit.model, x, fit.parameters, fit.origin, fit.x_range[0])
        return np.where(inside, values, math.nan)


__all__ = ["AXIS_AVRAMI", "NOTES", "SeriesTrendFitMixin", "WHY"]
