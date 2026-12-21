"""A control greyed out with the reason first in its tooltip, in the language shown.

A disabled control whose tooltip only describes what it does leaves the user guessing why it does nothing. The reason
comes first, the control's own tooltip after it. The own tooltip is kept in English (as the language switch keeps it)
and translated each time, so calling again after a switch of language shows both in the new language."""

from __future__ import annotations

from typing import Optional

from PyQt5.QtWidgets import QWidget

from src.gimap.app.presentation.i18n import tr


def explain_disabled(widget: QWidget, reason: Optional[str]) -> None:
    """Grey ``widget`` out with ``reason`` (English, translated here) first in its tooltip; ``None``: enabled again with
    its own tooltip."""
    own = widget.property("gimapOwnTip")
    if own is None:
        own = widget.property("gimapEn_tip") or widget.toolTip() or ""  # the English original of a translated tip
        widget.setProperty("gimapOwnTip", own)
    widget.setEnabled(reason is None)
    if reason is None:
        widget.setToolTip(tr(own) if own else "")
    else:
        widget.setToolTip(tr(reason) + ("\n" + tr(own) if own else ""))


__all__ = ["explain_disabled"]
