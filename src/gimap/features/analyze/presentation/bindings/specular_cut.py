"""The specular reflection inside the horizontal GISAXS cut, said in the Cuts step with *Mask it* (Physics and
Methods 8.7; User Manual, GISAXS: horizontal and vertical cut).

*Mask it* adds an ellipse of the spot's size, found in the frame, to the user mask (Mask step, where it can be removed
again), and says so in a notice: the status line is about the frame analysed again. A mask holds for every frame: in a run at several αi it covers the spot of this angle only, which the link's
tooltip says.
"""

from __future__ import annotations

from src.gimap.app.presentation.components.toast import show_toast
from src.gimap.app.presentation.i18n import tr, trf

from ...application import GISAXS, MaskShape
from ...domain.specular_cut import SPECULAR_IN_CUT

MASK_LINE = '{note} <a href="mask">Mask it</a>'
MASK_TIP = ("Adds an ellipse over the reflected beam to the user mask (Mask step, where it can be removed). A mask "
            "holds for every frame: in a run at several αi it covers the spot of this angle only.")
MASKED = "The specular reflection is masked: an ellipse of {width} × {height} pixels in the user mask (Mask step)."


class SpecularCutMixin:
    """Needs ``cuts_specular_label``, ``view_model`` and ``_append_edit`` (the Mask step)."""

    def _show_specular_cut(self, analysis) -> bool:
        """Say whether the frame's horizontal cut holds the specular reflection; ``True`` when it does."""
        label = self.cuts_specular_label
        found = self._specular_found(analysis)
        if found is None:
            label.hide()
            return False
        alpha = f"{float(found['alpha_i_deg']):.3g}"
        label.setText(trf(MASK_LINE, note=trf(SPECULAR_IN_CUT, alpha=alpha)))
        label.setToolTip(tr(MASK_TIP))
        label.show()
        return True

    @staticmethod
    def _specular_found(analysis):
        reduction = getattr(analysis, "reduction", None)
        if reduction is None or getattr(analysis, "kind", None) != GISAXS:
            return None
        return (reduction.markers or {}).get("specular_in_cut") or None

    def _mask_specular(self, _link: str = "") -> None:
        """Mask the reflected beam of the frame shown (the analysis runs again)."""
        found = self._specular_found(self.view_model.state.analysis)
        if found is None:
            return
        x, y = float(found["x_px"]), float(found["y_px"])
        width, height = float(found["half_width_px"]), float(found["half_height_px"])
        self._append_edit(MaskShape("ellipse", ((x - width, y - height), (x + width, y + height))))
        size = {"width": f"{2 * width:.0f}", "height": f"{2 * height:.0f}"}
        show_toast(self.window(), lambda: str(trf(MASKED, **size)), level="ok")


__all__ = ["MASKED", "MASK_LINE", "MASK_TIP", "SpecularCutMixin"]
