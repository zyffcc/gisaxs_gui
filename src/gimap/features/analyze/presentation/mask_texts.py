"""What the Mask step says of the person's mask: how many pixels it marks and how many it leaves out beyond the
detector gaps and flagged pixels. A mask that adds nothing (it covers only the gaps, as a detector mask often does) is
said in words, so that “0 more excluded” is not read as a mask that did not load."""

from __future__ import annotations

from src.gimap.app.presentation.i18n import tr, trf

USER_MASK_COUNTS = "· User mask before corrections: {marked} marked, {old} already excluded, {new} more excluded"
USER_MASK_NOTHING = ("· User mask ({marked} pixels) covers only pixels that were already excluded (detector gaps or "
                     "flagged pixels): it changes nothing.")
USER_MASK_EMPTY = "· User mask marks no pixels: it changes nothing."
MASK_MORE = "Mask: {count} more excluded"
MASK_NOTHING = "Mask changes nothing"


def user_mask_line(coverage: dict) -> str:
    """The Mask card's line of the user mask (``FrameAnalysis.user_mask_coverage``), in the interface language."""
    if int(coverage["newly_excluded"]) > 0:
        return trf(USER_MASK_COUNTS, marked=coverage["marked"], old=coverage["already_excluded"],
                   new=coverage["newly_excluded"])
    return trf(USER_MASK_NOTHING, marked=coverage["marked"]) if int(coverage["marked"]) else tr(USER_MASK_EMPTY)


def user_mask_state(coverage: dict) -> str:
    """The Mask step rail's short part of the user mask."""
    if int(coverage["newly_excluded"]) > 0:
        return trf(MASK_MORE, count=coverage["newly_excluded"])
    return tr(MASK_NOTHING)


__all__ = ["MASK_MORE", "MASK_NOTHING", "USER_MASK_COUNTS", "USER_MASK_EMPTY", "USER_MASK_NOTHING", "user_mask_line",
           "user_mask_state"]
