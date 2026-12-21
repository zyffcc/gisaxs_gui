"""Load ordered mask recipes and detector bitmaps, and export the current user mask."""

import json
from dataclasses import replace
from html import escape
from pathlib import Path

from PyQt5.QtWidgets import QFileDialog

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.detector_io.mask_files import write_mask_export

from ...application import MaskImage, MaskRule, analysis_metadata, mask_edit_from_record, mask_edit_record
from ..texts import message_text

FORMATS = {
    ".json": "GIMaP masks (*.json)", ".edf": "EDF (*.edf)", ".tif": "TIFF (*.tif *.tiff)",
    ".npy": "NumPy (*.npy)", ".msk": "Fit2D (*.msk)",
}
ALL_MASKS = "Masks (*.json *.edf *.tif *.tiff *.npy *.msk)"
MASK_SUFFIXES = (".json", ".edf", ".tif", ".tiff", ".npy", ".msk")
MASK_BESIDE = "Mask file beside the frame, not loaded: {name}"
"""A file named like a mask in the frame's folder that no mask of the session uses: offered, never loaded by itself
(the person decides whether it belongs to this detector and this run)."""
MASK_BESIDE_STEP = "Mask not loaded: {name} beside the frame"
"""The same in the step rail, while no user mask is loaded: first in the step's line, which a narrow rail cuts."""
NOT_JSON = "{name} is not a GIMaP masks file (it is not valid JSON)."
NO_MASK_LIST = "{name} is not a GIMaP masks file (it has no masks list)."


class _NotMasks(ValueError):
    pass


def _shapes_of(path: Path) -> list:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise _NotMasks(NOT_JSON) from exc
    try:
        items = record["masks"]
        if not isinstance(items, list):
            raise _NotMasks(NO_MASK_LIST)
        edits = [mask_edit_from_record(item) for item in items]
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise _NotMasks(NO_MASK_LIST) from exc
    imported = []
    for edit in edits:
        sources = tuple(dict.fromkeys((*edit.sources, str(path.resolve()))))
        if isinstance(edit, MaskImage):
            edit = replace(edit, path=str((path.parent / edit.path).resolve()))
        imported.append(replace(edit, sources=sources))
    return imported


_NAMED: dict[Path, tuple[int, list[Path]]] = {}
"""Per folder, its modification time and its files named like a mask: a series folder may hold tens of thousands of
frames (or be on a network share), and every frame shown asks. The time can stay the same across a quick rename
(Windows stamps files from a clock of about 15 ms), so a listed file that is gone lists the folder again too."""


def _named_masks(folder: Path) -> list[Path]:
    try:
        stamp = folder.stat().st_mtime_ns
        listed = _NAMED.get(folder)
        if listed is None or listed[0] != stamp or not all(path.exists() for path in listed[1]):
            if len(_NAMED) > 64:
                _NAMED.clear()
            # listed again when a file was added, removed or renamed
            listed = _NAMED[folder] = (stamp, [path for path in folder.iterdir() if "mask" in path.name.lower()
                                               and path.suffix.lower() in MASK_SUFFIXES and path.is_file()])
    except OSError:
        return []
    return listed[1]


def masks_beside(frame, loaded=()) -> list[Path]:
    """Files whose name contains “mask” in the folder of ``frame`` (mask formats only, not the frame), not in
    ``loaded``."""
    frame = Path(frame)
    used = {Path(path).resolve() for path in loaded} | {frame.resolve()}
    found = [path for path in _named_masks(frame.parent) if path.exists() and path.resolve() not in used]
    return sorted(found, key=lambda path: path.name.lower())


class MaskFilesMixin:
    _mask_beside: Path | None = None

    def _offer_mask_beside(self, analysis=None) -> None:
        """The Mask step names a mask file in the frame's folder that is not loaded, with Load."""
        analysis = analysis if analysis is not None else self.view_model.state.analysis
        corrections = self.view_model.state.corrections
        loaded = [corrections.mask_path] if corrections.mask_path else []
        loaded += [edit.path for edit in corrections.mask_shapes if getattr(edit, "kind", "") == "image"]
        found = masks_beside(analysis.path, loaded) if analysis is not None and analysis.path else []
        self._mask_beside = found[0] if found else None
        label = self.mask_beside_label
        if not found:
            label.hide()
            return
        link = '<a href="load">{}</a>'.format(tr("Load"))
        label.setText(" · ".join((trf(MASK_BESIDE, name=escape(found[0].name)), link)))
        label.setToolTip(str(found[0]))
        label.show()

    def _mask_beside_step(self, coverage) -> str:
        """For the step rail: the file beside the frame while no user mask is loaded (``coverage`` is None)."""
        found = self._mask_beside if coverage is None else None
        return trf(MASK_BESIDE_STEP, name=found.name) if found is not None else ""

    def _load_mask_beside(self, _link: str = "") -> None:
        if self._mask_beside is not None:
            self.load_masks(self._mask_beside)
    def save_masks(self, path: str | Path | None = None):
        state = self.view_model.state
        corrections = state.corrections
        edits = list(corrections.mask_shapes)
        if corrections.mask_path:
            edits.insert(0, MaskImage(str(Path(corrections.mask_path).resolve())))
        if not edits:
            return None
        if path is None:
            folder = self.export_target() or Path(self._last_folder or ".")
            filters = ";;".join(tr(label) for label in FORMATS.values())
            path, selected = QFileDialog.getSaveFileName(self, tr("Save Masks"), str(folder / "masks"), filters)
            if not path:
                return None
            if not Path(path).suffix:
                suffix = next((ext for ext, label in FORMATS.items() if tr(label) == selected), ".json")
                path += suffix
        path = Path(path)
        analysis = state.analysis
        record = {
            "software": "GIMaP Analyze", "convention": "row 0 at top, pixel centres at half integers, non-zero = masked",
            "frame_shape": list(analysis.shape) if analysis is not None else None,
            "masks": [mask_edit_record(edit) for edit in edits],
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            mask = None
            if path.suffix.lower() != ".json":
                if analysis is None or analysis.corrections != corrections or self._center_analysis_pending:
                    raise ValueError("Wait for the current frame analysis before saving a mask image.")
                record["analysis"] = analysis_metadata(analysis)
                sources = {Path(p).resolve() for edit in edits for p in edit.sources}
                sources.update(Path(edit.path).resolve() for edit in edits if isinstance(edit, MaskImage))
                sources.add(Path(analysis.path).resolve())
                sources.update(Path(p).resolve() for p in record["analysis"].get("source_files", ()))
                sources.update(Path(p).resolve() for p, _index in analysis.summed_frames or ())
                outputs = {path.resolve(), path.with_suffix(path.suffix + ".json").resolve()}
                if sources & outputs:
                    raise ValueError("Choose a different output file to preserve the mask and frame sources.")
                mask = analysis.drawn_mask
                if mask is None:
                    raise ValueError("The displayed frame has no user mask.")
            write_mask_export(path, record, mask)
        except (OSError, ValueError) as exc:
            self._status(trf("Could not save the mask: {error}", error=message_text(exc)), "error")
            return None
        self.notify_written(trf("Saved {name}", name=path.name), path.parent)
        self._masks_folder = path.parent
        return path

    def load_masks(self, path: str | Path | None = None) -> bool:
        if path is None:
            # where masks were saved or loaded last (a mask often lies beside the data), else the data folder
            kept = getattr(self, "_masks_folder", None)
            start = kept if kept is not None and Path(kept).is_dir() else self._last_folder
            path, _ = QFileDialog.getOpenFileName(self, tr("Load Masks"), str(start or ""), tr(ALL_MASKS))
            if not path:
                return False
        path = Path(path)
        vm = self.view_model
        corrections = vm.state.corrections
        try:
            if path.suffix.lower() == ".json":
                edits = _shapes_of(path)
                for edit in edits:
                    if isinstance(edit, MaskImage):
                        vm.check_mask_image(edit.path)
                analysis = vm.state.analysis
                if analysis is not None:
                    if analysis.geometry is None and any(edit.kind == "q_annulus" for edit in edits):
                        raise ValueError("A beam-centred q annulus needs detector geometry.")
                    if any(isinstance(edit, MaskRule) and edit.relative for edit in edits):
                        # A relative threshold needs valid samples after all the preceding edits.
                        vm.preview_user_mask(analysis, replace(
                            corrections, mask_shapes=(*corrections.mask_shapes, *edits)))
                self._observe_setup()
                vm.set_mask_shapes((*corrections.mask_shapes, *edits))
            else:
                vm.check_mask_image(path)
                self._observe_setup()
                if not corrections.mask_path and not corrections.mask_shapes:
                    vm.set_mask_path(path.resolve())
                else:
                    vm.add_mask_shape(MaskImage(str(path.resolve())))
        except _NotMasks as exc:
            self._status(trf(str(exc), name=path.name), "error")
            return False
        except OSError as exc:
            self._status(trf("Could not read the masks: {error}", error=exc.strerror or exc), "error")
            return False
        except ValueError as exc:
            self._status(trf("Mask not loaded: {error}", error=message_text(exc)), "error")
            return False
        self._refresh_mask_list()
        self._status(trf("Masks loaded from {name}", name=path.name), "ok")
        self._masks_folder = path.parent
        self.run_analysis()
        return True
