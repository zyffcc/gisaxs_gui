"""CBF / NeXus / HDF5 / TIFF / EDF detector image loading adapter."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

from .metadata import extract_cbf_metadata, extract_edf_metadata, extract_nxs_metadata
from .models import DetectorImage, detector_values
from .module_gaps import zero_gaps
from .side_files import side_file_metadata
from .written_metadata import cbf_written_text, restore_written, sync_fields
from .nexus_datasets import (  # noqa: F401  (re-exported: the dataset choosers import them from here)
    DEFAULT_DATASET_PATH,
    AmbiguousDatasetError,
    _dataset_candidates,
    select_nxs_dataset,
)
from .nexus_files import NO_IMAGE
from .nexus_layout import HDF5_SUFFIXES, cached_layout, is_hdf5, open_nexus
from .nexus_reading import NXS_REJECT_MASK_BITS, nxs_invalid_pixel_mask, read_nexus_frame  # noqa: F401


DETECTOR_SUFFIXES = (".cbf", ".tif", ".tiff", ".edf") + HDF5_SUFFIXES


def detect_nxs_frame_count(file_path: str | Path, dataset_path: Optional[str] = None) -> int:
    """Frames of the NeXus / HDF5 source ``file_path`` belongs to (1 for every other format).

    For a module set that is the number of frames every module holds.
    """
    path = Path(file_path)
    if not is_hdf5(path):
        return 1
    layout = cached_layout(path, dataset_path)
    if layout.kind == "no_image":
        raise ValueError(NO_IMAGE.format(name=path.name))
    return int(layout.frames)


def nxs_series_paths(path: str | Path) -> list[Path]:
    """Return all P03 module files belonging to the selected NXS source.

    The files are a set only when their content says so (``nexus_layout``); a file that cannot be
    read now stands alone.
    """
    path = Path(path)
    if not is_hdf5(path):
        return [path]
    try:
        layout = cached_layout(path)
    except Exception:  # noqa: BLE001 - listing never fails on an unreadable file; reading it says why
        return [path]
    if layout.kind != "module_set":
        return [path]
    return [path.parent / member.name for member in layout.members]  # in the folder as the caller named it


def _companion_nxs_paths(scan_root: Path) -> list[Path]:
    """One detector folder below the scan, skipping folders that disappear or cannot be read."""
    candidates = []
    for directory, subdirs, names in os.walk(scan_root, followlinks=True):
        folder = Path(directory)
        if folder != scan_root:
            subdirs.clear()
            candidates.extend(folder / name for name in names if Path(name).match("*.nxs"))
    return sorted(candidates)


def _gap_pixels(raw, metadata: dict) -> Optional[np.ndarray]:
    """The module gaps of a Pilatus frame that hold 0 (``module_gaps.zero_gaps``), recorded in ``metadata``."""
    gaps, record = zero_gaps(raw)
    if record is not None:
        metadata["module_gaps"] = record
        if metadata.get("mask_semantics"):
            metadata["mask_semantics"] += "; module gaps of the detector layout that hold 0"
    return gaps


def _read_cbf(path: Path) -> DetectorImage:
    try:
        import fabio
    except ImportError as exc:
        raise ImportError("fabio is required to read CBF calibration images.") from exc
    with fabio.open(str(path)) as cbf:
        if cbf.data is None:
            raise ValueError(f"Empty CBF detector image: {path}")
        data = detector_values(cbf.data)
        metadata = extract_cbf_metadata(cbf.header, data.shape)
        metadata["stored_dtype"] = str(np.asarray(cbf.data).dtype)  # Pilatus: int32 counts, −1/−2 gap codes
        written = cbf.header.get("GIMaP_metadata")
        gaps = _gap_pixels(cbf.data, metadata)
    restore_written(metadata, written or cbf_written_text(path))  # a frame GIMaP saved: the values it wrote
    invalid = ~np.isfinite(data) | (data < 0)
    if gaps is not None:
        invalid |= gaps
    # Beam_xy is (column, row) in pixels of the stored image, which is also
    # the canonical frame here (row 0 at the top, origin at the pixel corner,
    # as pyFAI reads it).  Headers are often stale; Analyze uses this centre
    # only when the user opts in.
    if metadata.get("header_beam_xy_px") is not None:
        metadata["header_beam_center"] = tuple(float(v) for v in metadata["header_beam_xy_px"])
    # Beamline CBF headers often contain detector settings but not incident
    # energy.  A simultaneous detector normally writes an NXS file under a
    # sibling directory of the same scan; read only its lightweight metadata.
    if metadata.get("energy_kev") is None:
        for companion in _companion_nxs_paths(path.parent.parent):
            try:
                if not companion.is_file():
                    continue
                with open_nexus(companion) as handle:
                    companion_metadata = extract_nxs_metadata(handle)
                if companion_metadata.get("energy_kev"):
                    metadata["energy_kev"] = companion_metadata["energy_kev"]
                    metadata["wavelength_angstrom"] = companion_metadata["wavelength_angstrom"]
                    metadata["energy_source"] = f"companion NXS: {companion}"
                    break
            except Exception:
                continue
    fields = {key: metadata[key] for key in (
        "detector_name", "pixel_size_x_m", "pixel_size_y_m", "energy_kev", "wavelength_angstrom", "distance_m", "beam_center_x_px", "beam_center_y_px"
    )}
    return DetectorImage(data=data, mask=invalid, source_path=path, metadata=metadata, **fields)


def _read_edf(path: Path) -> DetectorImage:
    import fabio

    image = fabio.open(str(path))
    try:
        if image.data is None:
            raise ValueError(f"Empty EDF detector image: {path}")
        raw = np.array(image.data, copy=True)
        header = dict(image.header)
    finally:
        image.close()
    if raw.ndim == 3:
        raw = raw[0]
    data = detector_values(raw)
    # Like TIFF, values stay as stored (negative integer sentinels are Analyze's call);
    # only the header's explicit Dummy marks pixels without data here.
    invalid = ~np.isfinite(data)
    metadata = extract_edf_metadata(header, data.shape)
    metadata["stored_dtype"] = str(raw.dtype)
    restore_written(metadata, header.get("GIMaP_metadata"))  # a frame GIMaP saved: the values it wrote with it
    try:
        dummy = float(header.get("Dummy", 0.0))
        tolerance = float(header.get("DDummy", 0.0))
    except ValueError:
        dummy, tolerance = 0.0, 0.0
    if dummy != 0.0:  # the SAXS-package convention: |value − Dummy| ≤ DDummy marks a pixel without data
        invalid |= np.abs(data - dummy) <= max(tolerance, 0.0)
    gaps = _gap_pixels(raw, metadata)
    if gaps is not None:
        invalid |= gaps
    # Center_1/2 are (column, row) in pixels of the stored array, from the corner of the first pixel (the SAXS
    # package's keywords, as pyFAI reads them); like Beam_xy, used only when asked for or with no geometry in use.
    if metadata.get("header_beam_xy_px") is not None:
        metadata["header_beam_center"] = tuple(float(v) for v in metadata["header_beam_xy_px"])
    metadata["reader"] = "fabio"
    fields = {key: metadata[key] for key in (
        "detector_name", "pixel_size_x_m", "pixel_size_y_m", "energy_kev", "wavelength_angstrom", "distance_m",
        "beam_center_x_px", "beam_center_y_px",
    )}
    return DetectorImage(data=data, mask=invalid, source_path=path, metadata=metadata, **fields)


def _saved_detector_sum(description, data):
    """Recognise only a GIMaP sum with the same stored pixels. Never follow paths in an image."""
    import hashlib
    import math

    tag = "GIMaP_metadata="
    if not isinstance(description, str) or not description.startswith(tag) or len(description) > 4_000_000:
        return {}
    try:
        record = json.loads(description[len(tag):]).get("gimap_raw_sum")
        if not isinstance(record, dict) or record.get("schema") != 1:
            return {}
        n = record["frames"]
        if type(n) is not int or n < 2 or list(data.shape) != record["shape"] or data.dtype.name != record["dtype"]:
            return {}
        stored = np.ascontiguousarray(data, dtype=data.dtype.newbyteorder("<"))
        if hashlib.sha256(stored).hexdigest() != record["pixels_sha256"]:
            return {}
        result = {"saved_detector_sum": n}
        if record.get("contains_sums") is True:
            result["sum_contains_sums"] = True
        t = record.get("total_exposure_s")
        if type(t) in (float, int) and math.isfinite(t) and t > 0:
            result.update(exposure_time_s=float(t), exposure_source="GIMaP sum: total exposure")
        else:
            missing = record.get("unconfirmed_exposures")
            if type(missing) is int and 0 < missing <= n:
                result["sum_unconfirmed_exposures"] = missing
                first = record.get("first_unconfirmed_input")
                if type(first) is int and 1 <= first <= n - missing + 1:
                    result["sum_first_unconfirmed"] = first
        return result
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError, OverflowError):
        return {}


def _bare_name(name):
    """A file name without folders (a name written in an image is never followed as a path), or ``None``."""
    plain = isinstance(name, str) and name and "/" not in name and "\\" not in name and name not in (".", "..")
    return name if plain and len(name) < 300 else None


def _sigma_of(description):
    """The frame a σ frame GIMaP wrote belongs to (its file name, ``sigma_of``), from the σ frame's own metadata."""
    tag = "GIMaP_metadata="
    if not isinstance(description, str) or not description.startswith(tag) or len(description) > 4_000_000:
        return {}
    try:
        record = json.loads(description[len(tag):])
        name, digest = _bare_name(record.get("gimap_sigma_of")), record.get("gimap_sigma_of_sha256")
    except (ValueError, AttributeError, RecursionError):
        return {}
    if not name:
        return {}
    found = {"sigma_of": name}
    if isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
        found["sigma_of_sha256"] = digest  # (the pixels of its frame: still its frame when renamed)
    return found


def _combined_positions(description, data):
    """A frame GIMaP combined from several detector positions (Analyze ▸ Combine Detector Positions…), recognised
    only with the same stored pixels: the number of frames and the name of its record beside it."""
    import hashlib

    tag = "GIMaP_metadata="
    if not isinstance(description, str) or not description.startswith(tag) or len(description) > 4_000_000:
        return {}
    try:
        info = json.loads(description[len(tag):]).get("gimap_detector_positions")
        if not isinstance(info, dict) or info.get("schema") != 1:
            return {}
        frames, record = info["frames"], info.get("record")
        if (type(frames) is not int or frames < 2 or list(data.shape) != info["shape"]
                or data.dtype.name != info["dtype"]):
            return {}
        stored = np.ascontiguousarray(data, dtype=data.dtype.newbyteorder("<"))
        if hashlib.sha256(stored).hexdigest() != info["pixels_sha256"]:
            return {}
        combined = {"frames": frames, "record": _bare_name(record), "sigma": _bare_name(info.get("sigma")),
                    "pixels_sha256": info["pixels_sha256"]}
        combined.update(_combined_details(info, frames))
        return {"combined_positions": combined}
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return {}


def _whole(value, low: int, high: int):
    return value if type(value) is int and low <= value <= high else None


def _combined_details(info: dict, frames: int) -> dict:
    """What a combined frame says of how it was made, each value checked (anything else is left out): the detector
    positions, the gap guard of its frames, the pixels no frame covered, and each frame's name and whole-pixel shift
    (with its exposure, and the intensity factor of one scaled to the overlap)."""
    details = {}
    for key, high in (("positions", frames), ("gap_guard_px", 20), ("uncovered", 10**9)):
        value = _whole(info.get(key), 1 if key == "positions" else 0, high)
        if value is not None:
            details[key] = value
    inputs = info.get("inputs")
    if isinstance(inputs, list) and len(inputs) == frames:
        read = []
        for entry in inputs:
            if not isinstance(entry, dict):
                return details
            name = _bare_name(entry.get("name"))
            rows, cols = _whole(entry.get("rows"), -100_000, 100_000), _whole(entry.get("cols"), -100_000, 100_000)
            if name is None or rows is None or cols is None:
                return details
            item = {"name": name, "rows": rows, "cols": cols}
            for key in ("intensity_factor", "exposure_s"):
                value = entry.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 < value < 1e6:
                    item[key] = float(value)
            read.append(item)
        details["inputs"] = read
    return details


def _read_tiff(path: Path) -> DetectorImage:
    reader = "pillow"
    try:
        from PIL import Image
        with Image.open(path) as image:
            if image.tag_v2.get(258) == (64,):  # Pillow reads 64-bit samples as 32-bit float: fabio keeps them
                raise ValueError("64-bit samples")
            data = np.asarray(image)
            description = image.tag_v2.get(270)
            # Pillow exposes 32-bit unsigned TIFF samples as signed mode I.
            if (data.dtype == np.int32 and image.tag_v2.get(258) == (32,)
                    and image.tag_v2.get(339, (1,)) == (1,)):
                data = data.view(np.uint32)
    except (ImportError, OSError, ValueError):
        # Some detector TIFFs store signed 32-bit samples with WhiteIsZero.
        # Matplotlib uses Pillow too, so retrying there cannot decode these.
        # FabIO preserves scientific pixel values, including valid negatives;
        # interpreting detector-specific invalid codes belongs to preprocessing.
        import fabio

        detector = fabio.open(str(path))
        try:
            if detector.data is None:
                raise ValueError(f"Empty TIFF detector image: {path}")
            data = np.array(detector.data, copy=True)
            description = detector.header.get("imageDescription")
        finally:
            detector.close()
        reader = "fabio"
    if data.ndim == 3:
        data = np.mean(data[..., :3], axis=2)
    stored_dtype = str(np.asarray(data).dtype)
    metadata = {"format": "tiff", "reader": reader, "transformations": [], "stored_dtype": stored_dtype}
    metadata.update(_saved_detector_sum(description, data))
    metadata.update(_combined_positions(description, data))
    metadata.update(_sigma_of(description))
    restore_written(metadata, description)  # a frame GIMaP saved: the values it wrote with it
    gaps = _gap_pixels(data, metadata)
    sentinel = _uint32_sentinel(data, metadata)
    data = detector_values(data, sentinel)
    invalid = ~np.isfinite(data)
    if sentinel is not None:
        data[sentinel] = np.nan
        invalid |= sentinel
    if gaps is not None:
        invalid |= gaps
    return DetectorImage(data, invalid, path, metadata=metadata)


def _uint32_sentinel(raw: np.ndarray, metadata: dict) -> Optional[np.ndarray]:
    """Pixels of an unsigned 32-bit frame at 0xFFFFFFFF: the code for a gap or bad pixel, as in NeXus files.

    Read as signed (before Pillow's samples were taken as unsigned) they wrapped to −1 and were left out; they still
    are. The largest value of an 8- or 16-bit frame is a saturated pixel, not a missing one, and stays data."""
    if raw.dtype != np.uint32:
        return None
    sentinel = raw == np.iinfo(np.uint32).max
    count = int(np.count_nonzero(sentinel))
    metadata["sentinel_pixels"] = count
    if not count:
        return None
    metadata["mask_semantics"] = "True is invalid; unsigned 32-bit pixels at 0xFFFFFFFF hold no data"
    return sentinel


def load_detector_image(
    path: str | Path,
    *,
    frame_idx: int = 0,
    dataset_path: Optional[str] = None,
) -> DetectorImage:
    source = Path(path).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"Calibration image was not found: {source}")
    suffix = source.suffix.lower()
    if suffix in HDF5_SUFFIXES:
        image = read_nexus_frame(cached_layout(source, dataset_path), frame_idx, source_path=source)
        sync_fields(image)
        return image
    readers = {".cbf": _read_cbf, ".tif": _read_tiff, ".tiff": _read_tiff, ".edf": _read_edf}
    if suffix not in readers:
        raise ValueError(f"Unsupported detector image {source.name}: use CBF, NeXus/HDF5, TIFF or EDF.")
    image = readers[suffix](source)
    image.metadata.update(side_file_metadata(source, image.metadata))  # the beamline's .txt beside the image
    image.metadata["file_time"] = _file_time(source)
    sync_fields(image)
    return image


def _file_time(path: Path) -> Optional[str]:
    """When the file was last written (its modification time, local, to the microsecond): a time of the frame finer
    than a header stamp of whole seconds, as long as the file was not copied without its times (``series_times``
    checks it against the header)."""
    from datetime import datetime

    try:
        return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="microseconds")
    except (OSError, ValueError, OverflowError):
        return None


def dump_metadata(image: DetectorImage) -> str:
    return json.dumps(image.metadata, indent=2, default=str)
