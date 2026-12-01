"""Review check, Labs: the fixed status texts of Trainset and 2D Prediction have their Chinese."""

from __future__ import annotations

import ast
from pathlib import Path

from src.gimap.app.presentation.i18n import ZH

ROOT = Path(__file__).resolve().parents[1]
LABS = [ROOT / "src" / "gimap" / "features" / name / "presentation" for name in ("trainset", "prediction")]
# The argument that holds the message, per call: the shared status bar (runtime translates it with tr()),
# the activity log, a job status line (JobStatus translates it), a loader error shown in a message box.
MESSAGE_ARGUMENT = {
    "_append_status_message": 0,
    "set_preview_busy": 2,
    "set_local_job_status": 1,
    "set_what_if_busy": 1,
}
SIGNALS = {"status_updated", "error_occurred"}


def _literals(node):
    """The fixed texts an argument can be: a literal, either branch of ``a if c else b``, the fallback of
    ``error or "..."``, or inside tr()."""
    if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "tr" and node.args:
        return _literals(node.args[0])
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.IfExp):
        return _literals(node.body) + _literals(node.orelse)
    if isinstance(node, ast.BoolOp):
        return [text for value in node.values for text in _literals(value)]
    return []


def _message_arguments(call: ast.Call):
    func = call.func
    if not isinstance(func, ast.Attribute):
        return []
    if func.attr == "emit" and isinstance(func.value, ast.Attribute) and func.value.attr in SIGNALS:
        return call.args[:1]
    index = MESSAGE_ARGUMENT.get(func.attr)
    return call.args[index:index + 1] if index is not None else []


def test_every_fixed_labs_status_text_has_its_chinese():
    missing = []
    for folder in LABS:
        for path in sorted(folder.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not isinstance(node, ast.Call):
                    continue
                for argument in _message_arguments(node):
                    for text in _literals(argument):
                        if any(character.isalpha() for character in text) and text.strip() not in ZH:
                            missing.append(f"{path.relative_to(ROOT)}:{node.lineno} {text!r}")
    assert missing == []
