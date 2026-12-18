"""User-visible translations for the Python-owned Qt view."""

from PyQt5 import QtCore


class GeometryCalibrationTranslations:
    def retranslateUi(self, GeometryCalibrationDialog):
        _translate = QtCore.QCoreApplication.translate
        GeometryCalibrationDialog.setWindowTitle(
            _translate("GeometryCalibrationDialog", "Geometry Calibration")
        )
        # The sections of this window have no description: their titles, groups and buttons say what they hold.
        self.calibrationInputTitle.setText(_translate("GeometryCalibrationDialog", "Input"))
        self.calibration_file_group.setTitle(
            _translate("GeometryCalibrationDialog", "Calibration image")
        )
        # Short enough for the narrowest left column; Open… and the empty preview list formats.
        self.path_edit.setPlaceholderText(
            _translate("GeometryCalibrationDialog", "Paste a path or use Open…")
        )
        self.open_button.setText(_translate("GeometryCalibrationDialog", "Open…"))
        self.framesLabel.setText(_translate("GeometryCalibrationDialog", "Frames:"))
        self.frame_mode_combo.setItemText(0, _translate("GeometryCalibrationDialog", "A single frame"))
        self.frame_mode_combo.setItemText(1, _translate("GeometryCalibrationDialog", "Sum of all frames"))
        self.frames_row.setToolTip(
            _translate(
                "GeometryCalibrationDialog",
                "This file holds several frames. Calibrate on one of them, or on the sum of all "
                "(counts add; a pixel that is invalid in any frame stays invalid).",
            )
        )
        self.calibration_input_group.setTitle(_translate("GeometryCalibrationDialog", "Experiment"))
        self.energyLabel.setText(_translate("GeometryCalibrationDialog", "Energy:"))
        self.energy_spin.setSuffix(_translate("GeometryCalibrationDialog", " keV"))
        self.standardLabel.setText(_translate("GeometryCalibrationDialog", "Standard:"))
        self.standard_combo.setToolTip(
            _translate(
                "GeometryCalibrationDialog",
                "Calibration standard. Auto Detect compares AgBH, LaB6, CeO2 and their mixture; choose Si, Au, Al2O3 "
                "or Cr2O3 by name. No standard measured: Analyze ▸ Geometry… ▸ Distance from a known peak sets the "
                "distance from one peak of known spacing in the sample.",
            )
        )
        self.estimatedDistanceLabel.setText(
            _translate("GeometryCalibrationDialog", "Estimated distance:")
        )
        self.estimated_distance_spin.setSuffix(_translate("GeometryCalibrationDialog", " mm"))
        self.estimated_distance_spin.setSpecialValueText(
            _translate("GeometryCalibrationDialog", "Optional")
        )
        self.rangeLabel.setText(_translate("GeometryCalibrationDialog", "Distance range:"))
        self.range_combo.setItemText(0, _translate("GeometryCalibrationDialog", "Auto · 30–10000 mm"))
        self.range_combo.setItemText(1, _translate("GeometryCalibrationDialog", "SAXS · 500–10000 mm"))
        self.range_combo.setItemText(2, _translate("GeometryCalibrationDialog", "WAXS · 30–1500 mm"))
        self.range_combo.setItemText(3, _translate("GeometryCalibrationDialog", "Custom"))
        self.range_combo.setToolTip(
            _translate(
                "GeometryCalibrationDialog",
                "Sample-to-detector distances the search tries. Custom uses the bounds in "
                "Advanced configuration.",
            )
        )
        self.pixelSizeLabel.setText(_translate("GeometryCalibrationDialog", "Pixel size:"))
        self.pixel_label.setText(_translate("GeometryCalibrationDialog", "Open an image"))
        self.detectorLabel.setText(_translate("GeometryCalibrationDialog", "Detector:"))
        self.detector_label.setText(_translate("GeometryCalibrationDialog", "Open an image"))
        self.detectorModelLabel.setText(_translate("GeometryCalibrationDialog", "Detector model:"))
        self.detector_combo.setToolTip(
            _translate(
                "GeometryCalibrationDialog",
                "Detector model; sets the pixel size. Auto detected keeps the pixel size from the "
                "file metadata.",
            )
        )
        self.calibrationAdvancedToggle.setText(
            _translate("GeometryCalibrationDialog", "Advanced configuration")
        )
        self.calibrationAdvancedDescription.setText(  # the tooltip of the toggle (bind_advanced_section)
            _translate(
                "GeometryCalibrationDialog",
                "Detector rotations, distance limits and preview overlays.",
            )
        )
        self.advanced_group.setTitle(
            _translate("GeometryCalibrationDialog", "Detector and display overrides")
        )
        self.pixelXLabel.setText(_translate("GeometryCalibrationDialog", "Pixel X (µm):"))
        self.pixelYLabel.setText(_translate("GeometryCalibrationDialog", "Pixel Y (µm):"))
        self.customMinLabel.setText(_translate("GeometryCalibrationDialog", "Custom minimum:"))
        self.custom_min_spin.setSuffix(_translate("GeometryCalibrationDialog", " mm"))
        self.customMaxLabel.setText(_translate("GeometryCalibrationDialog", "Custom maximum:"))
        self.custom_max_spin.setSuffix(_translate("GeometryCalibrationDialog", " mm"))
        self.background_check.setText(
            _translate("GeometryCalibrationDialog", "Subtract slowly varying background")
        )
        self.log_check.setText(_translate("GeometryCalibrationDialog", "Log intensity"))
        self.mask_check.setText(_translate("GeometryCalibrationDialog", "Show invalid-pixel mask"))
        self.rings_check.setText(_translate("GeometryCalibrationDialog", "Show ring overlays"))
        self.center_check.setText(_translate("GeometryCalibrationDialog", "Show beam centre lines"))
        self.calibrationRunTitle.setText(_translate("GeometryCalibrationDialog", "Run"))
        self.calibrate_button.setText(_translate("GeometryCalibrationDialog", "Auto Calibration"))
        self.cancel_button.setText(_translate("GeometryCalibrationDialog", "Cancel"))
        self.calibrationPreviewTitle.setText(_translate("GeometryCalibrationDialog", "Preview"))
        self.fit_image_button.setText(_translate("GeometryCalibrationDialog", "Reset view"))
        self.clean_preview_button.setText(_translate("GeometryCalibrationDialog", "Clean image"))
        self.expand_preview_button.setText(_translate("GeometryCalibrationDialog", "Focus image"))
        self.manual_refine_button.setText(_translate("GeometryCalibrationDialog", "Manual refine"))
        self.preview_info_label.setText(
            _translate("GeometryCalibrationDialog", "Open a calibration image to begin")
        )
        self.preview_empty_label.setText(
            _translate("GeometryCalibrationDialog", "Open a .nxs, .cbf, .tif or .edf calibration image")
        )
        self.calibrationResultsTitle.setText(_translate("GeometryCalibrationDialog", "Results"))
        self.result_group.setTitle(_translate("GeometryCalibrationDialog", "Selected solution"))
        self.resultCenterXTitle.setText(_translate("GeometryCalibrationDialog", "Beam center X:"))
        self.result_center_x.setText(_translate("GeometryCalibrationDialog", "—"))
        self.resultCenterYTitle.setText(_translate("GeometryCalibrationDialog", "Beam center Y:"))
        self.result_center_y.setText(_translate("GeometryCalibrationDialog", "—"))
        self.resultDistanceTitle.setText(_translate("GeometryCalibrationDialog", "Distance:"))
        self.result_distance.setText(_translate("GeometryCalibrationDialog", "—"))
        self.resultRotationTitle.setText(
            _translate("GeometryCalibrationDialog", "Detector tilt:")
        )
        self.result_rotation.setText(_translate("GeometryCalibrationDialog", "—"))
        self.resultRingsTitle.setText(_translate("GeometryCalibrationDialog", "Matched rings:"))
        self.result_rings.setText(_translate("GeometryCalibrationDialog", "—"))
        self.resultRmsTitle.setText(_translate("GeometryCalibrationDialog", "RMS residual:"))
        self.result_rms.setText(_translate("GeometryCalibrationDialog", "—"))
        self.resultConfidenceTitle.setText(_translate("GeometryCalibrationDialog", "Confidence:"))
        self.result_confidence.setText(_translate("GeometryCalibrationDialog", "—"))
        self.resultWarningTitle.setText(_translate("GeometryCalibrationDialog", "Warning:"))
        self.result_warning.setText(_translate("GeometryCalibrationDialog", "—"))
        self.candidates_group.setTitle(
            _translate("GeometryCalibrationDialog", "Candidate solutions")
        )
        item = self.candidate_table.horizontalHeaderItem(0)
        item.setText(_translate("GeometryCalibrationDialog", "Standard"))
        item = self.candidate_table.horizontalHeaderItem(1)
        item.setText(_translate("GeometryCalibrationDialog", "Distance"))
        item = self.candidate_table.horizontalHeaderItem(2)
        item.setText(_translate("GeometryCalibrationDialog", "Center"))
        item = self.candidate_table.horizontalHeaderItem(3)
        item.setText(_translate("GeometryCalibrationDialog", "Rings"))
        item = self.candidate_table.horizontalHeaderItem(4)
        item.setText(_translate("GeometryCalibrationDialog", "RMS"))
        item = self.candidate_table.horizontalHeaderItem(5)
        item.setText(_translate("GeometryCalibrationDialog", "Confidence"))
        self.calibrationManualToggle.setText(
            _translate("GeometryCalibrationDialog", "Advanced manual refinement")
        )
        self.calibrationManualDescription.setText(  # the tooltip of the toggle (bind_advanced_section)
            _translate(
                "GeometryCalibrationDialog",
                "Fine-tune the selected solution: centre, distance or which detected ring belongs to which "
                "theoretical peak.",
            )
        )
        self.manual_group.setTitle(_translate("GeometryCalibrationDialog", "Use manual values"))
        self.manual_hint.setText(
            _translate(
                "GeometryCalibrationDialog",
                "Drag the center marker on the preview or edit the values. The overlay updates "
                "at once; Apply and Export use these values.",
            )
        )
        self.manualXLabel.setText(_translate("GeometryCalibrationDialog", "Center X (px):"))
        self.manualYLabel.setText(_translate("GeometryCalibrationDialog", "Center Y (px):"))
        # One sentence wherever a beam centre is read or typed: which pixels the numbers are.
        pixel_note = _translate(
            "GeometryCalibrationDialog",
            "Direct-beam position in detector pixels, the same as in Analyze: pixel j spans [j, j+1] "
            "(the centre of the first pixel is 0.5), x from the left edge and y from the top edge.",
        )
        for widget in (
            self.resultCenterXTitle,
            self.result_center_x,
            self.resultCenterYTitle,
            self.result_center_y,
            self.manualXLabel,
            self.manual_x,
            self.manualYLabel,
            self.manual_y,
        ):
            widget.setToolTip(pixel_note)
        self.manualDistanceLabel.setText(_translate("GeometryCalibrationDialog", "Distance (mm):"))
        self.detectedRingLabel.setText(_translate("GeometryCalibrationDialog", "Detected ring:"))
        self.theoryPeakLabel.setText(_translate("GeometryCalibrationDialog", "Theoretical peak:"))
        self.refine_ring_button.setText(
            _translate("GeometryCalibrationDialog", "Fit selected ring")
        )
        self.reset_manual_button.setText(_translate("GeometryCalibrationDialog", "Reset edits"))
        self.reset_manual_button.setToolTip(
            _translate(
                "GeometryCalibrationDialog",
                "Restore the selected center and distance from before these edits.",
            )
        )
        self.calibrationExportTitle.setText(_translate("GeometryCalibrationDialog", "Export"))
        self.calibrationExportDescription.setText(
            _translate(
                "GeometryCalibrationDialog",
                "Import or save a calibration, or apply the selected result to the project.",
            )
        )
        self.import_button.setText(_translate("GeometryCalibrationDialog", "Import Calibration…"))
        self.export_button.setText(_translate("GeometryCalibrationDialog", "Export Calibration…"))
        self.apply_button.setText(_translate("GeometryCalibrationDialog", "Apply"))
        self.close_button.setText(_translate("GeometryCalibrationDialog", "Close"))
        self.export_button.setToolTip(_translate(
            "GeometryCalibrationDialog",
            "The full result (.json): every candidate, the 1σ and the warnings, to open again here with Import "
            "Calibration…. Also writes a pyFAI .poni if you choose that type.",
        ))
        self.export_poni_button.setToolTip(_translate(
            "GeometryCalibrationDialog",
            "The geometry alone as a pyFAI .poni: for a collaborator, pyFAI or another program, and for Geometry ▸ "
            "Load .poni… in Analyze.",
        ))
        self.apply_button.setToolTip(_translate(
            "GeometryCalibrationDialog",
            "Save this geometry as the detector's instrument profile: Analyze uses it for the frames of this "
            "detector. The window stays open.",
        ))
        self.close_button.setToolTip(_translate(
            "GeometryCalibrationDialog", "Close the window. A result not applied is not used by Analyze.",
        ))
