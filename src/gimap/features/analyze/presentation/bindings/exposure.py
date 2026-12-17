"""Header exposure cautions shared by the data and normalization steps."""
from src.gimap.app.presentation.i18n import tr, trf


def exposure_warning(analysis):
    metadata = getattr(analysis, "metadata", None) or {}
    counts = metadata.get("exposure_count_mismatch")
    if counts:
        return trf("Exposure unknown · {count} times for {frames} frames. Check the acquisition log.",
                   count=counts[0], frames=counts[1])
    if metadata.get("exposure_unit_assumed"):
        return tr("Exposure unit missing. Header normalization assumes seconds. Check for milliseconds.")
    return ""
