"""The island height of a poor fit (χ²ᵣ above 10, or not converged) is not a measurement: like Single analysis,
Fitting and Fit Several Curves Together give it as not determined, with this fit's value in brackets and no ±."""
from src.gimap.app.presentation.i18n import translate
from src.gimap.features.fitting.presentation.single.results import HEIGHT_POOR, ISLAND_HEIGHT, height_lines


def test_a_poor_fit_gives_its_island_height_as_not_determined_without_its_error():
    heights = [(0, 3.908, 0.095, False)]
    assert height_lines(heights) == [ISLAND_HEIGHT.format(values="1: 3.908 ± 0.095 nm")]
    assert height_lines(heights, poor=True) == [ISLAND_HEIGHT.format(values="1: not determined (poor fit) (3.91 nm)")]
    assert translate(HEIGHT_POOR, "zh") == "未确定（拟合不佳）"
