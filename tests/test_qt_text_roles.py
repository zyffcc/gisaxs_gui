"""Text that Qt reads through a QVariant (a model's ``data``, ``setItemData``, ``setData``) must be a plain ``str``.

``trf`` returns ``FormattedText``, a ``str`` subclass that keeps its template for live notices. PyQt5 passes a ``str``
subclass to Qt as a Python object, not as a string: a view then draws nothing. The frame list of a multi-frame file
(a NeXus series, a multi-frame EDF) was empty for that reason."""

from __future__ import annotations

import ast
from pathlib import Path

from src.gimap.app.presentation.i18n import trf

ROOT = Path(__file__).resolve().parents[1]


def test_a_multi_frame_file_lists_its_frames_as_text(qt_application) -> None:
    from PyQt5.QtWidgets import QStyledItemDelegate, QStyleOptionViewItem

    from src.gimap.features.analyze.presentation.frame_listing import FrameListingModel

    model = FrameListingModel()
    model.reset_sources([("/data/run.nxs", range(3), "run.nxs", 3, "run.nxs · 3 frames")])
    option = QStyleOptionViewItem()
    QStyledItemDelegate().initStyleOption(option, model.index(1))  # what a view draws in the row
    assert option.text == "2 · run.nxs"


def test_formatted_text_reaches_qt_only_as_str(qt_application) -> None:
    from PyQt5.QtCore import QStringListModel, Qt

    model = QStringListModel([""])
    model.setData(model.index(0), trf("{frame} · {name}", frame=1, name="run.nxs"), Qt.ToolTipRole)
    assert not isinstance(model.data(model.index(0), Qt.ToolTipRole), str)  # (why the rule below exists)


VARIANT_SETTERS = ("setData", "setItemData", "setProperty", "setValue", "setUserData")
"""Qt calls that keep a QVariant: a model's, an item's or an action's data, a widget property (a style sheet's
``[name="…"]`` would not match), a QSettings value (stored as a pickled object, not text)."""


def _calls_trf(node) -> bool:
    return isinstance(node, ast.Call) and getattr(node.func, "id", None) == "trf"


def test_no_model_or_item_data_is_given_trf_text_unconverted() -> None:
    problems = []
    for path in sorted((ROOT / "src" / "gimap").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for function in ast.walk(tree):
            if isinstance(function, ast.FunctionDef) and function.name in ("data", "headerData"):
                for node in ast.walk(function):
                    if isinstance(node, ast.Return) and node.value is not None and (
                            _calls_trf(node.value) or isinstance(node.value, ast.IfExp)
                            and (_calls_trf(node.value.body) or _calls_trf(node.value.orelse))):
                        problems.append(f"{path.name}:{node.lineno} {function.name} returns trf(…): wrap it in str()")
        for node in ast.walk(tree):
            name = getattr(getattr(node, "func", None), "attr", None)
            if not isinstance(node, ast.Call):
                continue
            stored = node.args if name in VARIANT_SETTERS else [
                word.value for word in node.keywords if word.arg == "userData"] if name in ("addItem", "insertItem") else []
            if any(map(_calls_trf, stored)):
                problems.append(f"{path.name}:{node.lineno} {name}(trf(…)): wrap it in str()")
    assert problems == []
