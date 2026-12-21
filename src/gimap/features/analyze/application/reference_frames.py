"""Detector references, their file versions and exposure times."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.gimap.shared.detector_io.output_values import floating

from ..domain import valid_pixels
from ..domain.normalisation import EXPOSURE_KEY, header_values
from ..domain.flat_field import NOT_2D
from .reduction_inputs import image_stamp


@dataclass(frozen=True)
class ReferenceFrame:
    data: np.ndarray
    valid: np.ndarray
    exposure_s: float | None
    version: tuple
    header: dict = field(default_factory=dict, compare=False)
    """Exposure time and monitors of the header (``header_values``): the dose of a background frame."""
    sigma_of: str | None = field(default=None, compare=False)
    """Of a σ frame GIMaP wrote: the name of the frame it belongs to (``None``: not said)."""
    sigma_of_sha256: str | None = field(default=None, compare=False)
    """… and the SHA-256 of that frame's stored pixels (its frame also when renamed)."""

    def belongs_to(self, frame) -> bool:
        """Whether this σ frame may be used for ``frame`` (``{"name", "sha256"}`` of the frame analysed): one that
        names the pixels of its frame, only for those pixels (also renamed, never replaced); one that names only a
        file name, for that name; one that names no frame, for any."""
        if not self.sigma_of or not frame:
            return True
        if self.sigma_of_sha256:
            return frame.get("sha256") == self.sigma_of_sha256
        return self.sigma_of == frame.get("name")


def file_version(path, index, frames) -> tuple:
    return str(path), int(index), image_stamp(path, frames)


def read_reference(frames, version, kind) -> ReferenceFrame:
    filename, index = version[:2]
    path = Path(filename)
    if kind in ("flat", "sigma") and path.suffix.lower() == ".npy":
        raw, mask, meta = np.load(path, allow_pickle=False), None, {}
        if not np.issubdtype(raw.dtype, np.number):
            if kind == "flat":
                raise ValueError(f"The flat field {path.name} holds no numbers.")
            raise ValueError("The reference frame must contain numeric values.")
        meta["stored_dtype"] = raw.dtype.str
    else:
        image = frames.load(path, index)
        raw, mask, meta = image.data, image.mask, image.metadata or {}
    # A NumPy flat may be double precision. Preserve its mean before casting its response to float32.
    data = np.asarray(raw) if kind == "flat" else np.asarray(raw, dtype=np.float32)
    if data.ndim != 2:
        if kind == "flat":
            raise ValueError(NOT_2D.format(name=path.name, dimensions=data.ndim))
        raise ValueError("The reference frame must be a single 2D image.")
    valid = valid_pixels(data, mask, negatives_valid=floating(meta.get("stored_dtype", "")))
    header = header_values(meta)
    return ReferenceFrame(data, valid, header[EXPOSURE_KEY], version, header, meta.get("sigma_of"),
                          meta.get("sigma_of_sha256"))


def dark_scale(reference: ReferenceFrame, dark: ReferenceFrame | None, fallback: float,
               already_subtracted: bool, manual: float | None = None) -> tuple[float, str]:
    if already_subtracted:
        return 0.0, "already dark-subtracted"
    if dark is None:
        return 0.0, "no dark frame"
    if manual is not None:
        return manual, "entered"
    if reference.exposure_s is not None and dark.exposure_s is not None:
        return reference.exposure_s / dark.exposure_s, "exposure times"
    return fallback, "sample dark scale"


def detector_counts(raw: np.ndarray, corrections, *, exposures: int = 1) -> np.ndarray:
    """Raw ADU to counts. An already dark-subtracted reference carries zero offsets."""
    if corrections.offset_adu and exposures:
        raw = raw - np.float32(corrections.offset_adu * exposures)
    return raw * np.float32(corrections.counts_per_adu) if corrections.counts_per_adu != 1 else raw
