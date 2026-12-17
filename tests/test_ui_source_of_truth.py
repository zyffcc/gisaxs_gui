"""Architecture tests for hand-maintained Python Views: layout only, no workflow or runtime imports. (Which view
files exist is not listed here: adding or renaming one needs no test change.)"""

from __future__ import annotations

import ast
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src" / "gimap"

def _all_view_paths() -> list[Path]:
    return sorted(
        path
        for path in SOURCE_ROOT.rglob("*_view.py")
        if "presentation" in path.parts and "views" in path.parts
    )


def test_qt_designer_sources_and_generated_modules_are_retired() -> None:
    assert list(SOURCE_ROOT.rglob("*.ui")) == []
    assert [path for path in SOURCE_ROOT.rglob("*.py") if "_generated" in path.parts] == []
    assert not (PROJECT_ROOT / "tools/compile_ui.py").exists()


def test_python_views_do_not_import_workflows_or_external_runtimes() -> None:
    forbidden_fragments = (
        ".application",
        ".domain",
        ".infrastructure",
        "controllers",
        "core.global_params",
        "tensorflow",
        "keras",
        "bornagain",
    )
    violations: list[str] = []
    for path in _all_view_paths():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            else:
                continue
            for module in modules:
                if any(fragment in module.casefold() for fragment in forbidden_fragments):
                    violations.append(f"{path.relative_to(PROJECT_ROOT)}:{node.lineno}: {module}")
    assert not violations, "Python View dependency violations:\n" + "\n".join(violations)


def test_python_views_are_hand_maintained_sources() -> None:
    forbidden_markers = (
        "Form implementation generated from reading ui file",
        "Any manual changes made to this file will be lost",
    )
    for path in _all_view_paths():
        source = path.read_text(encoding="utf-8")
        assert not any(marker in source for marker in forbidden_markers), path


def test_application_shell_view_contains_hosts_not_feature_controls() -> None:
    source = (
        SOURCE_ROOT / "app/presentation/views/main_window_view.py"
    ).read_text(encoding="utf-8")
    for host in (
        "predictPageHost",
        "gisaxsFittingPageHost",
        "comparePageHost",
        "analyzePageHost",
    ):
        assert host in source
    assert "gisaxsPredictPredictButton" not in source
    assert "FittingManualFittingButton" not in source
