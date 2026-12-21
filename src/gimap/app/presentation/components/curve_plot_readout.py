"""Cursor coordinates, or the measured value nearest the cursor (a bin of a profile, a point of a series' trace),
in the units of the axes."""

from __future__ import annotations

import numpy as np

from src.gimap.shared.figures import break_at_gaps

from ..i18n import tr, trf


NO_POINTS = "No points between {low} and {high} {unit}"


class BinReadout:
    """One ascending profile. A break in the drawn line must not suggest a measured sample."""

    def __init__(self, x, y, pixels):
        self.x, self.y, self.pixels = map(np.asarray, (x, y, pixels))
        if (self.x.ndim != 1 or self.x.shape != self.y.shape or self.x.shape != self.pixels.shape
                or not np.isfinite(self.x).all() or np.any(np.diff(self.x) <= 0)):
            raise ValueError("A bin readout needs ordered coordinates and one pixel count per bin.")
        drawn_x, _ = break_at_gaps(self.x, self.y)
        self.gaps = np.diff(np.flatnonzero(np.isfinite(drawn_x))) > 1

    def text(self, x, x_symbol, x_unit, y_symbol, y_unit, *, log_y):
        missing = tr("No bin here")
        if not len(self.x) or not np.isfinite(x):
            return missing
        right = int(np.searchsorted(self.x, x))
        index = min(right, len(self.x) - 1)
        if right and x - self.x[right - 1] <= self.x[index] - x:
            index = right - 1
        if not np.isclose(x, self.x[index], atol=0, rtol=1e-12):
            if right == 0 or right == len(self.x):
                return missing
            if self.gaps[right - 1]:  # (a detector gap, a masked range: the curve and its CSV have no point there)
                return trf(NO_POINTS, low=f"{self.x[right - 1]:.4g}", high=f"{self.x[right]:.4g}", unit=x_unit).strip()
        y, pixels = self.y[index], self.pixels[index]
        if not np.isfinite(y) or not np.isfinite(pixels) or pixels <= 0:
            return missing
        if log_y and y <= 0:
            return tr("Non-positive bin hidden on log scale")
        return "\n".join((
            _with_spacing(_quantity(x_symbol, self.x[index], x_unit, digits=6), x_symbol, self.x[index], x_unit),
            _quantity(y_symbol, y, y_unit, digits=6),
            trf("Bin · {count} pixels", count=int(pixels)),
        ))


class PointReadout:
    """The measured point nearest the cursor along x (a series' trace: one point per frame), not the cursor's own
    coordinates, with the name of that point (its frame's file) when given. Within half the spacing of the points
    only: past that, or on a frame without a value, it says so."""

    def __init__(self, curves, names=None):
        xs, ys, labels, grid = [], [], [], []
        for index, (_name, x, y) in enumerate(curves):
            x, y = np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
            if x.shape != y.shape:
                raise ValueError("A point readout needs one y per x.")
            grid.append(x[np.isfinite(x)])
            keep = np.isfinite(x) & np.isfinite(y)
            xs.append(x[keep])
            ys.append(y[keep])
            given = names[index] if names is not None and index < len(names) and names[index] is not None else None
            labels.extend(np.asarray(given, dtype=object).ravel()[keep] if given is not None else [""] * int(keep.sum()))
        self.x = np.concatenate(xs) if xs else np.empty(0)
        self.y = np.concatenate(ys) if ys else np.empty(0)
        self.names = list(labels)
        steps = np.diff(np.unique(np.concatenate(grid))) if grid else np.empty(0)
        self.reach = 0.5 * float(np.median(steps)) if len(steps) else np.inf

    def text(self, x, x_symbol, x_unit, y_symbol, y_unit, *, log_y):
        if not len(self.x) or not np.isfinite(x):
            return tr("No measured point here")
        index = int(np.argmin(np.abs(self.x - x)))
        if abs(self.x[index] - x) > self.reach:
            return tr("No measured point here")
        y = self.y[index]
        if log_y and y <= 0:
            return tr("Non-positive value hidden on log scale")
        # The value first: a narrow plot cuts the end of the line.
        lines = [f"{_quantity(y_symbol, y, y_unit)} · {_quantity(x_symbol, self.x[index], x_unit, digits=6)}"]
        if self.names[index]:
            lines.append(str(self.names[index]))
        return "\n".join(lines)


def axis_parts(label: str, *, folded: bool = False, fallback: str = "x") -> tuple[str, str]:
    """Quantity and unit of an axis label: “q (Å⁻¹)” → (q, Å⁻¹), “χ or |χ| (°)” → (χ, °) or, while the halves
    are drawn on |x| (``folded``), (|χ|, °); “Intensity” → (I, “”); a name with its symbol last, its symbol
    (“Penetration depth Λ (nm)” → (Λ, nm))."""
    text, unit = str(label or "").strip(), ""
    start = text.rfind(" (")
    if start >= 0 and text.endswith(")"):
        text, unit = text[:start], text[start + 2:-1].strip()
    symbol = text.split(" or ")[0].strip() or fallback
    words = symbol.split()
    if len(words) > 1 and "/" not in symbol and not words[-1].isascii():  # “Penetration depth Λ” → Λ, “… αi” → αi
        symbol = words[-1]
    if folded:
        return f"|{symbol.strip('|')}|", unit
    return ("I" if symbol.lower() == "intensity" else symbol), unit


def _quantity(symbol: str, value: float, unit: str, *, digits=4) -> str:
    return f"{symbol} = {value:.{digits}g}" + (unit if unit in ("°", "%") else f" {unit}" if unit else "")


Q_COMPONENTS = ("qy", "qz", "q∥", "q_y", "q_z", "qyz", "qr", "q_r", "qxy", "q_xy")
"""Axes along one component of q: the readout gives 2π over it (a spacing along that direction)."""


def spacing_text(symbol: str, value: float, unit: str) -> str:
    """The spacing 2π/q of a q axis' value: “d = 6.302 Å” on q or |q|, “2π/qz = 12.57 nm” on a component (with bars,
    2π/|qy|, for a negative value); in Å below 100 Å, in nm from there. “” on any other axis or at q = 0."""
    bare = symbol.strip("|")
    if unit not in ("Å⁻¹", "nm⁻¹") or not np.isfinite(value) or value == 0:
        return ""
    if bare in ("q", "Q"):
        name = "d"
    elif bare in Q_COMPONENTS:
        name = f"2π/|{bare}|" if value < 0 or symbol.startswith("|") else f"2π/{bare}"
    else:
        return ""
    angstrom = 2.0 * np.pi / abs(value) * (10.0 if unit == "nm⁻¹" else 1.0)
    return f"{name} = {angstrom:.4g} Å" if angstrom < 100.0 else f"{name} = {angstrom / 10.0:.4g} nm"


def _with_spacing(text: str, symbol: str, value: float, unit: str) -> str:
    spacing = spacing_text(symbol, value, unit)
    return f"{text} ({spacing})" if spacing else text


def readout_text(plot, x: float, y: float) -> str:
    """“q = 0.0213 Å⁻¹ · I = 1.52e+04 counts/pixel” at the view position ``(x, y)`` of a ``CurvePlot``: an axis
    on log holds log10 of the value (10**v only there); quantities and units from the axis labels."""
    with np.errstate(over="ignore"):
        x = float(np.power(10.0, x)) if plot.log_x_check.isChecked() else x
        y = float(np.power(10.0, y)) if plot.log_check.isChecked() else y
    folded = any(half.startswith("|") for half in plot._shown_halves)
    x_symbol, x_unit = axis_parts(plot.plot.getAxis("bottom").labelText, folded=folded)
    y_symbol, y_unit = axis_parts(plot.plot.getAxis("left").labelText, fallback="y")
    if plot.bin_readout is not None:
        return plot.bin_readout.text(x, x_symbol, x_unit, y_symbol, y_unit, log_y=plot.log_check.isChecked())
    return f"{_with_spacing(_quantity(x_symbol, x, x_unit), x_symbol, x, x_unit)} · {_quantity(y_symbol, y, y_unit)}"
