"""Apply a frame measurement to the same Analyze controls as a manual edit."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

from src.gimap.shared.geometry.incidence_support import FRAME_SOURCE

from ..application.incidence_record import frame_incidence_record, incidence_choice, nominal_incidence
from ..application.sample_roll import measure_frame_angles, measure_frame_roll


class SampleRollAutomationMixin:
    def analysis_inputs(self):
        """Scientific inputs only. Display scale, zoom and theme do not change a result; nor does Keep entered αi
        while the αi applied stays the same, nor a measurement of αi from the frame (Measure from frame) that left
        it so: the geometry holds the αi used, so a change of it still counts; nor does the q window of I(χ), which
        a pole figure of one ring sets, nor a cut of the person's (a χ sector, a q box, a region): the automatic
        analysis cuts each ring itself and fits the full ring and its own sectors. The calibration is the profile
        used (its name, geometry and file), whether the frame named it or it was matched by detector."""
        analysis = self._page.view_model.state.analysis
        if analysis is not None:
            profile = analysis.resolution.profile if analysis.resolution else None
            reference = profile.poni_reference if profile else None
            # The profile used, not how it was asked for: the run's own profile (named for its frame until another
            # frame is shown) and the same profile matched by detector are one calibration ("Previous results
            # expired: the calibration changed" on stepping back to the frame analysed).
            request = replace(analysis.request, incidence_locked=False, incidence_measurement=None,
                              profile_name=profile.name if profile else None)
            if getattr(request, "giwaxs", None) is not None:
                request = replace(request, giwaxs=replace(request.giwaxs, chi_q_window=None, sector=None, box=None,
                                                          regions=()))
            return request, analysis.geometry, dict(reference) if reference else None

    @staticmethod
    def sample_roll_status(analysis):
        return {"sample_roll_override": getattr(analysis.request, "sample_roll_deg", None),
                "sample_roll_measurement": analysis.sample_roll_measurement,
                "incidence_measurement": analysis.incidence_measurement,
                "incidence_locked": getattr(analysis.request, "incidence_locked", False)}

    def prepare_frame_angles(self, roll_policy, roll_deg, critical_deg, yoneda_material=None, assume_fibre_normal=False):
        model = self._page.view_model
        frame = model.state.analysis
        fixed_roll = frame.geometry.sample_roll_deg if roll_policy == "keep" else roll_deg
        source = "run option"
        if critical_deg is None and yoneda_material is None:
            critical_deg = getattr(frame.request, "yoneda_critical_deg", None)
            yoneda_material = getattr(frame.request, "yoneda_material", None)
            source = ("Yoneda critical angle" if critical_deg is not None else
                      "material optical constants" if yoneda_material else "configured film critical angle")
        # An unresolved automatic ψ drops the previous frame override. Measure incidence
        # with the roll that will actually remain after that reduction.
        profile = frame.resolution.profile
        fallback = profile.geometry.sample_roll_deg if profile else 0.
        measure = partial(measure_frame_angles, frame, model.frames, roll_deg=fixed_roll,
                          critical_angle_deg=critical_deg, fallback_roll_deg=fallback, yoneda_material=yoneda_material,
                          assume_fibre_normal=assume_fibre_normal)
        return frame, measure, source

    def set_frame_angles(self, frame, roll_policy, roll_deg, roll, incidence, reference, source, critical_source,
                         locked, done):
        page = self._page
        model = page.view_model
        if model.state.analysis is not frame or model.request() != frame.request:
            done(False, "The frame or settings changed during the angle measurement.")
            return
        if source is None:
            reference, source = nominal_incidence(frame)
        estimates = incidence.as_dict()
        if estimates.get("critical_angle_deg") or estimates.get("yoneda_material"):
            estimates["critical_angle_source"] = critical_source
        applied, decision = incidence_choice(reference, estimates, locked=locked)
        entered = getattr(page, "_frame_entered", None) or ()
        if source == FRAME_SOURCE and len(entered) > 3 and entered[3][0] is not None:
            estimates.update(replaced_deg=float(entered[3][0]), replaced_source=entered[3][1] or "")
        record = frame_incidence_record(frame, estimates, origin="automatic", reference_deg=reference,
                                        reference_source=source, applied_deg=applied, decision=decision)
        if roll_policy == "measure":
            measured_roll = dict(roll.as_dict(), origin="automatic", path=record["path"],
                                 frame_index=record["frame_index"], summed_frames=record["summed_frames"])
            model.set_sample_roll(roll.deg if roll.significant else None, measured_roll)
        elif roll_policy == "set":
            model.set_sample_roll(roll_deg)
        model.set_incidence_measurement(record)
        page._sync_sample_roll_widgets()
        page._remember()
        self.reanalyse(done)

    def prepare_sample_roll(self):
        model = self._page.view_model
        analysis = model.state.analysis
        return analysis, partial(measure_frame_roll, analysis, model.frames)

    def set_sample_roll(self, degrees, measurement, original, done):
        page = self._page
        model = page.view_model
        if original is not None:
            if model.state.analysis is not original or model.request() != original.request:
                done(False, "The frame or settings changed while measuring sample roll.")
                return
            measurement = dict(measurement, origin="automatic", path=str(original.path),
                               frame_index=original.frame_index,
                               summed_frames=[[str(path), index] for path, index in original.summed_frames])
        model.set_sample_roll(degrees, measurement)
        page._sync_sample_roll_widgets()
        page._remember()
        self.reanalyse(done)
