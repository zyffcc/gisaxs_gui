"""Review fixes, Labs: the status messages made at run time can be translated (trf)."""

from __future__ import annotations

import ast
import string
from pathlib import Path

import pytest
from PyQt5.QtWidgets import QMessageBox

from src.gimap.app.presentation.i18n import ZH, apply_language
from tests.test_labs_trainset import _trainset

ROOT = Path(__file__).resolve().parents[1]
LABS = [ROOT / "src" / "gimap" / "features" / name / "presentation" for name in ("trainset", "prediction")]
# Calls that put a message in front of the user: the status bar, the activity log, a message box, a toast,
# a job status line. A composed (f-string, .format, %) English text there can never match the zh table.
MESSAGE_CALLS = {
    "emit", "_append_status_message", "information", "warning", "critical", "question", "show_toast",
    "set_local_job_status", "set_preview_busy", "set_what_if_busy",
}


def _sources():
    for folder in LABS:
        for path in sorted(folder.rglob("*.py")):
            if "__pycache__" not in path.parts:
                yield path, ast.parse(path.read_text(encoding="utf-8"))


def _composed(node) -> bool:
    """An f-string with a value, a ``.format`` or a ``%`` on a literal (a ``"\\n".join`` of data is allowed)."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "join":
        return False
    if isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("tr", "trf"):
        return False
    if isinstance(node, ast.JoinedStr):
        return any(isinstance(value, ast.FormattedValue) for value in node.values)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format":
        template = node.func.value  # tr(template).format(...) is trf: the table holds the template
        return not (isinstance(template, ast.Call) and getattr(template.func, "id", "") == "tr")
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Mod) and isinstance(node.left, ast.Constant):
            return True
        return _composed(node.left) or _composed(node.right)
    if isinstance(node, ast.IfExp):
        return _composed(node.body) or _composed(node.orelse)
    return False


def test_no_labs_message_is_composed_where_the_zh_table_cannot_match_it():
    found = []
    for path, tree in _sources():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if name in MESSAGE_CALLS and any(_composed(argument) for argument in node.args):
                found.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert found == [], "compose these with trf(template, **values) and give the template its Chinese"


def test_every_labs_template_has_its_chinese_with_the_same_fields():
    """Each literal tr()/trf() text of Trainset and 2D Prediction is in the zh table (exact English key),
    and a template keeps its {fields} in Chinese (trf fills them in after the lookup)."""
    missing, fields = [], []
    for path, tree in _sources():
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("tr", "trf") and node.args):
                continue
            first = node.args[0]
            if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
                continue
            english = first.value
            if english not in ZH:
                missing.append(english)
                continue
            names = {field for _, field, _, _ in string.Formatter().parse(english) if field}
            if names != {field for _, field, _, _ in string.Formatter().parse(ZH[english]) if field}:
                fields.append(english)
    assert missing == [] and fields == []


def _message(window) -> str:
    return window.statusbar.currentMessage()


@pytest.fixture(autouse=True)
def _no_modal_boxes(monkeypatch):
    """A message box would wait for a click offscreen: record it instead."""
    shown = []
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *args, **kwargs: shown.append(args)))
    return shown


def test_the_formatted_status_messages_reach_the_bar_in_chinese(tmp_path, _no_modal_boxes):
    window, trainset, page = _trainset(tmp_path)
    try:
        # English is unchanged: the templates give the very text the f-strings gave.
        trainset._region_created("beam_center", {"x": 12.0, "y": 34.5})
        assert _message(window) == "Beam center selected at x=12.0, y=34.5 px"
        apply_language("zh")
        trainset._load_reference(str(tmp_path / "reference.npy"))
        key = "Loaded reference scattering file: {name}"
        assert _message(window) == ZH[key].format(name="reference.npy") != key.format(name="reference.npy")
        trainset._region_created("beam_center", {"x": 12.0, "y": 34.5})
        key = "Beam center selected at x={x:.1f}, y={y:.1f} px"
        assert _message(window) == ZH[key].format(x=12.0, y=34.5)
        trainset._begin_mask("rectangle")
        assert _no_modal_boxes == []
        # One fixed sentence per shape (wave 2b, labs-4): neither language says "a ellipse".
        assert _message(window) == ZH["Draw a rectangular fixed mask in ROI coordinates"]
        trainset._begin_mask("ellipse")
        assert _message(window) == ZH["Draw an elliptical fixed mask in ROI coordinates"]
    finally:
        apply_language("en")
        window.close()


def test_a_failed_preview_is_marked_failed_in_either_language(tmp_path):
    window, trainset, page = _trainset(tmp_path)
    try:
        apply_language("zh")
        trainset._preview_busy = True
        trainset._preview_failed("BornAgain is not installed")
        assert page.preview_job_status._state == "failed"
        assert ZH["Preview failed: {error}"].format(error="BornAgain is not installed") in (
            page.preview_job_status.message_label.text()
        )
    finally:
        apply_language("en")
        window.close()
