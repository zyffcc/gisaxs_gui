"""Geometry values repeated in the selected solution, candidates table and Apply confirmation."""

from src.gimap.shared.numbers import format_number

from .pixel_coordinates import shown_center


def geometry_text(candidate) -> tuple[str, str, str]:
    x, y = shown_center(candidate)
    if candidate.manually_adjusted:
        # Keep the last editable decimal visible even above 1000 mm.
        return tuple(format_number(value, value_only=True, digits=8 if abs(value) >= 10000 else 7)
                     for value in (x, y, candidate.distance_mm))
    return (
        format_number(x, candidate.center_x_sigma_px, value_only=True, digits=7),
        format_number(y, candidate.center_y_sigma_px, value_only=True, digits=7),
        format_number(candidate.distance_mm, candidate.distance_sigma_mm, value_only=True, digits=6),
    )



def uncertainty_text(candidate) -> dict:
    """``{"x", "y", "distance"}``: the 1σ of the beam centre and the distance, two significant digits, or ``{}`` when
    the solution has none (a manual geometry, an unverified estimate, a fit without them)."""
    if candidate.manually_adjusted or candidate.insufficient_support:
        return {}
    sigmas = (candidate.center_x_sigma_px, candidate.center_y_sigma_px, candidate.distance_sigma_mm)
    if any(value is None or not value > 0 for value in sigmas):
        return {}
    x, y, distance = (format_number(value, value, value_only=True) for value in sigmas)
    return {"x": x, "y": y, "distance": distance}
