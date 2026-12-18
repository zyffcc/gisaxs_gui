"""A row of the numbers without a model of a SAXS curve in words (Physics and Methods 6.12).

Analyze's Results and the report of an automatic analysis say the same row: its template (``not determined:
{reason}``, ``{rg} nm``), the values, the values of the reason template inside it, and notes after it. Each template is
translated on its own, so a row reads in the interface's language wherever it is shown."""

from __future__ import annotations

from .mesophase_text import SEPARATOR, WORDS, fill

INTENSITY_UNIT = "intensity units"
"""The unit of an invariant whose curve's label names none (translated)."""


def row_words(template: str, values: dict, translate=lambda text: text, reason_values=None, notes=()) -> str:
    """``template`` filled with ``values`` through ``translate``: the reason inside it filled with ``reason_values``,
    word values and an unnamed unit translated, and each of ``notes`` ((template, values) pairs) after it."""
    values = dict(values)
    if "reason" in values:
        values["reason"] = translate(values["reason"]).format(**dict(reason_values or {}))
    if values.get("unit") == INTENSITY_UNIT:
        values["unit"] = translate(INTENSITY_UNIT)
    for key in WORDS:
        if key in values:
            values[key] = translate(values[key])
    parts = [translate(template).format(**values)]
    parts += [fill(note, note_values, translate) for note, note_values in notes]
    return translate(SEPARATOR).join(parts)


__all__ = ["INTENSITY_UNIT", "row_words"]
