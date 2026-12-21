"""SAXS in transmission: the numbers of the full-ring I(q) that need no particle model (Physics and Methods 6.12).

A frame Analyze takes as transmission (the mode chosen, or Auto: no incidence angle and the frame scatters below the
beam as above it, or shows complete rings, or names a calibrant) has no sample horizon: there is no αi to ask for, no
horizontal cut and no Yoneda band. The run reports what Analyze's Results gives for it — radius of gyration, Porod
exponent, characteristic length, invariant — each with its status; a value to look at becomes a point to check with
its next step. No particle model is fitted here: Predict parameters is trained on GISAXS cuts, and Send to Fitting
takes the I(q) curve for a model fit. A frame of powder rings found by Auto is fitted peak by peak instead
(``powder_procedure``)."""

from __future__ import annotations

import time
from typing import Optional

from .giwaxs_decisions import correction_spread_decision, flat_field_decision, uncertainty_decision
from .pipeline_geometry import INCIDENCE_ITEM
from .pipeline_progress import FrameChanged, PipelineStopped

TRANSMISSION = "transmission"
INCIDENCE_NOT_USED = "not used in transmission"
INCIDENCE_NOT_USED_WHY = "a transmission measurement: the beam passes through the sample, so there is no sample horizon"
NUMBERS_ITEM = "model-free numbers"
NO_NUMBERS = "none: {why}"
FIT_NOT_RUN = ("Predict parameters is trained on GISAXS cuts; Send to Fitting takes the I(q) curve to fit a particle "
               "model (spheres with a size distribution, cylinders, …)")
BEAM_STOP_ITEM = "beam stop"
BEAM_STOP_STEP = "mask_beam_stop"
BEAM_STOP_MASKED = "masked: {pixels} pixels darker than {threshold} at the beam (one polygon with a 2-pixel margin)"
BEAM_STOP_MASKED_HOLDER = ("masked: {pixels} pixels darker than {threshold} at the beam and {lines} thin dark lines "
                           "running from it, its holder (one polygon with a 2-pixel margin)")
BEAM_STOP_MASKED_HOLDER_ONE = ("masked: {pixels} pixels darker than {threshold} at the beam and a thin dark line "
                               "running from it, its holder (one polygon with a 2-pixel margin)")
BEAM_STOP_MASKED_WHY = ("Find beam stop at its suggested threshold: its shadow and holder would otherwise enter I(q) at "
                        "low q as a false rise or peak. The polygon is in Analyze ▸ Mask & corrections")
BEAM_STOP_KEPT = "not traced"
BEAM_STOP_NOT_FOUND = "none found"
BEAM_STOP_LARGE = ("The dark area at the beam covers {share} % of the detector: more than a beam stop, so it was not "
                   "masked, and I(q) at low q may hold the edge of the shadow.")
BEAM_STOP_LARGE_HINT = "Draw the beam stop with Polygon in Analyze ▸ Mask & corrections, then run again."
BEAM_STOP_FAILED = "Find beam stop failed ({error}); I(q) at low q may hold the shadow of the beam stop."
SHADOW_ITEM = "shadow at the detector's edge"
SHADOW_FOUND = ("A dark region at the edge of the detector ({share} % of it, beginning at q = {q} Å⁻¹) is not masked: "
                "a shadow of the flight tube or a window? Left in, it pulls I(q) down above that q, and the invariant "
                "with it.")
SHADOW_FOUND_PX = ("A dark region at the edge of the detector ({share} % of it, {inner} px or more from the beam) is "
                   "not masked: a shadow of the flight tube or a window? Left in, it pulls I(q) down at high q, and "
                   "the invariant with it.")
SHADOW_HINT = ("Analyze ▸ Mask & corrections ▸ Preview shadow, check the red area and Apply mask edit, then run again; "
               "if the dark region is part of the sample's pattern, leave it.")
MARKS = {"ok": "usable as it is", "partial": "a range: the curve does not fix one value", "none": "no value"}
"""Why a row of the numbers is what it is, when it says nothing more (its fit range, its next step)."""


class TransmissionProcedureMixin:
    """Needs ``catalog``, ``_call``, ``_decide``, ``_attention``, ``_run``, ``stop``, ``events`` and ``progress``
    (``StandardPipeline``)."""

    _model_free: Optional[dict] = None

    def _analyse_transmission(self) -> None:
        self._run.attention = [item for item in self._run.attention if item.get("item") != INCIDENCE_ITEM]
        self._decide("incidence angle", INCIDENCE_NOT_USED, INCIDENCE_NOT_USED_WHY)
        status = self.catalog.results.status or {}
        flat = flat_field_decision(status)
        if flat is not None:
            self._run.decisions.append(flat)
        uncorrected = correction_spread_decision(status)
        if uncorrected is not None:
            self._run.decisions.append(uncorrected)
        self._mask_beam_stop()
        self._shadow_check()
        found = self._call("model_free")
        if found is None:
            return
        self._model_free = found
        rows = found.get("rows") or []
        if not rows:
            self._decide(NUMBERS_ITEM, NO_NUMBERS.format(why=found.get("why", "")), "Analyze ▸ Results gives none")
            return
        self._run.decisions.append(uncertainty_decision(status.get("error_model"), TRANSMISSION,
                                                        corrections=status.get("corrections")))
        for row in rows:
            if row.get("mark") == "check":
                self._attention(row["name"], row["text"], None, row.get("next") or row.get("tip") or "")
                if row.get("parts"):  # the window says it in its own language (``shared/model_free_words``)
                    self._run.attention[-1]["parts"] = row["parts"]
            else:
                self._decide(row["name"], row["text"], row.get("tip") or row.get("next") or MARKS.get(row.get("mark"), ""))
        self._decide("fit", "not run", FIT_NOT_RUN)

    def _mask_beam_stop(self) -> None:
        """Exclude the beam stop's shadow when the user mask is empty (``AnalysisWorkbench.mask_beam_stop``): a step of
        the run, said in the decisions; a shadow too large to be a beam stop is left for the person to draw."""
        mask = getattr(self.catalog.workbench, "mask_beam_stop", None)
        if mask is None:
            return
        if self.stop is not None and self.stop.is_set():
            raise PipelineStopped(BEAM_STOP_STEP)
        index = len(self._run.steps) + 1
        if self.events is not None:
            self.events({"state": "start", "tool": BEAM_STOP_STEP, "arguments": {}, "index": index})
        started, error = time.monotonic(), ""
        try:
            found = mask() or {}
        except (FrameChanged, PipelineStopped):
            raise
        except Exception as exc:  # the run goes on without the mask, and says so
            found, error = {}, str(exc) or type(exc).__name__
        summary = self._beam_stop_said(found, error)
        self._run.steps.append({"tool": BEAM_STOP_STEP, "arguments": {}, "summary": summary, "error": bool(error)})
        self.progress(f"{BEAM_STOP_STEP}: {summary}")
        if self.events is not None:
            self.events({"state": "done", "tool": BEAM_STOP_STEP, "arguments": {}, "index": index, "summary": summary,
                         "error": bool(error), "seconds": time.monotonic() - started})

    def _shadow_check(self) -> None:
        """A dark region at the detector's edge that no mask leaves out (``AnalysisWorkbench.edge_shadow``): a point
        to check, never masked by the run (the dark sector of an oriented sample can look alike)."""
        look = getattr(self.catalog.workbench, "edge_shadow", None)
        if look is None:
            return
        try:
            found = look() or {}
        except (FrameChanged, PipelineStopped):
            raise
        except Exception:  # (a check of its own: the run goes on without it)
            return
        if not found.get("found"):
            return
        share, q = f"{100 * float(found.get('share') or 0.0):.2g}", found.get("inner_q")
        text = (SHADOW_FOUND.format(share=share, q=f"{float(q):.3g}") if q is not None else
                SHADOW_FOUND_PX.format(share=share, inner=f"{float(found.get('inner_px') or 0.0):.0f}"))
        self._attention(SHADOW_ITEM, text, None, SHADOW_HINT)

    def _beam_stop_said(self, found: dict, error: str) -> str:
        """The decision or point to check for what ``mask_beam_stop`` found; the step's summary."""
        if error:
            self._attention(BEAM_STOP_ITEM, BEAM_STOP_FAILED.format(error=error), None, BEAM_STOP_LARGE_HINT)
            return f"failed: {error}"
        if found.get("status"):
            self.catalog.results.status = found["status"]
        if found.get("applied"):
            lines, threshold = int(found.get("holder_lines") or 0), f"{float(found['threshold']):.4g}"
            pixels = found.get("pixels")
            template = {0: BEAM_STOP_MASKED, 1: BEAM_STOP_MASKED_HOLDER_ONE}.get(lines, BEAM_STOP_MASKED_HOLDER)
            said = template.format(pixels=pixels, threshold=threshold, lines=lines)
            self._decide(BEAM_STOP_ITEM, said, BEAM_STOP_MASKED_WHY)
            return said
        if found.get("large"):
            self._attention(BEAM_STOP_ITEM, BEAM_STOP_LARGE.format(share=f"{100 * float(found['share']):.0f}"), None,
                            BEAM_STOP_LARGE_HINT)
            return "not masked: the dark area is larger than a beam stop"
        reason = str(found.get("reason") or "")
        self._decide(BEAM_STOP_ITEM, BEAM_STOP_KEPT if reason.startswith("the user mask") else BEAM_STOP_NOT_FOUND,
                     reason)
        return f"not masked: {reason}"

    def _transmission_report(self) -> Optional[dict]:
        """The rows and record of the numbers (``None`` when this run did not look for them)."""
        return self._model_free


__all__ = ["BEAM_STOP_FAILED", "BEAM_STOP_ITEM", "BEAM_STOP_KEPT", "BEAM_STOP_LARGE", "BEAM_STOP_LARGE_HINT",
           "BEAM_STOP_MASKED", "BEAM_STOP_MASKED_HOLDER", "BEAM_STOP_MASKED_HOLDER_ONE", "BEAM_STOP_MASKED_WHY",
           "BEAM_STOP_NOT_FOUND", "BEAM_STOP_STEP", "FIT_NOT_RUN", "INCIDENCE_NOT_USED", "INCIDENCE_NOT_USED_WHY",
           "MARKS", "NO_NUMBERS", "NUMBERS_ITEM", "SHADOW_FOUND", "SHADOW_FOUND_PX", "SHADOW_HINT", "SHADOW_ITEM",
           "TRANSMISSION", "TransmissionProcedureMixin"]
