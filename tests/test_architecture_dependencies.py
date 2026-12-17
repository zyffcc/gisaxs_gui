"""面向新 ``src/gimap`` 代码的依赖方向守护测试。"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GIMAP_ROOT = PROJECT_ROOT / "src" / "gimap"

DOMAIN_FORBIDDEN_MODULES = frozenset(
    {
        "bornagain",
        "keras",
        "pyqt5",
        "pyqt6",
        "pyside2",
        "pyside6",
        "tensorflow",
    }
)
APPLICATION_FORBIDDEN_SEGMENTS = frozenset(
    {
        "bornagain",
        "infrastructure",
        "keras",
        "presentation",
        "pyqt5",
        "pyqt6",
        "pyside2",
        "pyside6",
        "tensorflow",
    }
)

ALLOWED_LAYER_DEPENDENCIES = {
    # The domain is pure (no Qt, no files), so the interface may read its types and helpers. A fit, a solver, a job
    # or a record still runs through an application use case (docs/architecture/dependency-rules.md).
    "presentation": frozenset({"application", "domain"}),
    "application": frozenset({"domain"}),
    "domain": frozenset(),
    "infrastructure": frozenset({"application", "domain"}),
}


def _imported_names(source: str) -> list[tuple[str, int]]:
    """返回源码中的 import 名称及其行号，包括相对导入的目标名称。"""
    imports: list[tuple[str, int]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imports.extend((alias.name, node.lineno) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append((node.module, node.lineno))
            imports.extend((alias.name, node.lineno) for alias in node.names)
    return imports


def _absolute_imported_names(source: str) -> list[tuple[str, int]]:
    """返回真正的绝对 import；不把 ``from .calibration`` 误判为顶层包。"""
    imports: list[tuple[str, int]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imports.extend((alias.name, node.lineno) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imports.append((node.module, node.lineno))
    return imports


def _python_files_in_layer(layer: str) -> list[Path]:
    """查找 ``src/gimap`` 下属于指定架构层的 Python 文件。"""
    return sorted(
        file_path
        for file_path in GIMAP_ROOT.rglob("*.py")
        if layer in file_path.relative_to(GIMAP_ROOT).parts
    )


def _module_segments(module_name: str) -> set[str]:
    return {segment.casefold() for segment in module_name.split(".")}


def _domain_module_is_allowed(module_name: str) -> bool:
    root_module = module_name.split(".", maxsplit=1)[0].casefold()
    return root_module not in DOMAIN_FORBIDDEN_MODULES


def _layer_dependency_is_allowed(source_layer: str, target_layer: str) -> bool:
    return target_layer in ALLOWED_LAYER_DEPENDENCIES[source_layer]


@pytest.mark.parametrize("module_name", ["PyQt5", "tensorflow.keras", "bornagain"])
def test_domain_policy_rejects_gui_ml_and_simulation_runtimes(module_name: str) -> None:
    assert not _domain_module_is_allowed(module_name)


@pytest.mark.parametrize("module_name", ["numpy", "scipy.optimize"])
def test_domain_policy_allows_approved_numerical_libraries(module_name: str) -> None:
    assert _domain_module_is_allowed(module_name)


def test_domain_files_do_not_import_forbidden_runtimes() -> None:
    violations: list[str] = []
    for file_path in _python_files_in_layer("domain"):
        source = file_path.read_text(encoding="utf-8")
        for module_name, line_number in _imported_names(source):
            if not _domain_module_is_allowed(module_name):
                relative_path = file_path.relative_to(PROJECT_ROOT)
                violations.append(f"{relative_path}:{line_number}: {module_name}")

    assert not violations, "Domain 包含禁止的外部依赖：\n" + "\n".join(violations)


def test_presentation_can_depend_on_application_and_the_pure_domain() -> None:
    assert _layer_dependency_is_allowed("presentation", "application")
    assert _layer_dependency_is_allowed("presentation", "domain")
    assert not _layer_dependency_is_allowed("presentation", "infrastructure")


def test_presentation_files_do_not_import_concrete_adapters() -> None:
    violations: list[str] = []
    for file_path in _python_files_in_layer("presentation"):
        source = file_path.read_text(encoding="utf-8")
        for module_name, line_number in _imported_names(source):
            segments = _module_segments(module_name)
            if "infrastructure" in segments or "adapters" in segments:
                relative_path = file_path.relative_to(PROJECT_ROOT)
                violations.append(f"{relative_path}:{line_number}: {module_name}")

    assert not violations, "Presentation 不得直接构造具体 adapter：\n" + "\n".join(
        violations
    )


def test_presentation_files_do_not_import_legacy_utils_package() -> None:
    violations: list[str] = []
    for file_path in _python_files_in_layer("presentation"):
        source = file_path.read_text(encoding="utf-8")
        for module_name, line_number in _absolute_imported_names(source):
            if module_name.split(".", maxsplit=1)[0].casefold() == "utils":
                relative_path = file_path.relative_to(PROJECT_ROOT)
                violations.append(f"{relative_path}:{line_number}: {module_name}")

    assert not violations, "Presentation 不得依赖 legacy utils package：\n" + "\n".join(
        violations
    )


def test_qt_file_and_message_dialogs_are_confined_to_presentation() -> None:
    violations: list[str] = []
    for file_path in sorted(GIMAP_ROOT.rglob("*.py")):
        relative_parts = file_path.relative_to(GIMAP_ROOT).parts
        if "presentation" in relative_parts:
            continue
        for module_name, line_number in _imported_names(
            file_path.read_text(encoding="utf-8")
        ):
            if module_name in {"QFileDialog", "QMessageBox"}:
                relative_path = file_path.relative_to(PROJECT_ROOT)
                violations.append(f"{relative_path}:{line_number}: {module_name}")

    assert not violations, "QFileDialog/QMessageBox 只能位于 presentation：\n" + "\n".join(
        violations
    )


def test_application_cannot_depend_on_presentation() -> None:
    assert not _layer_dependency_is_allowed("application", "presentation")

    violations: list[str] = []
    for file_path in _python_files_in_layer("application"):
        source = file_path.read_text(encoding="utf-8")
        for module_name, line_number in _imported_names(source):
            if "presentation" in _module_segments(module_name):
                relative_path = file_path.relative_to(PROJECT_ROOT)
                violations.append(f"{relative_path}:{line_number}: {module_name}")

    assert not violations, "Application 不得依赖 presentation：\n" + "\n".join(violations)


def test_application_files_do_not_import_gui_runtimes_or_concrete_adapters() -> None:
    violations: list[str] = []
    for file_path in _python_files_in_layer("application"):
        source = file_path.read_text(encoding="utf-8")
        for module_name, line_number in _imported_names(source):
            forbidden = _module_segments(module_name) & APPLICATION_FORBIDDEN_SEGMENTS
            if forbidden:
                relative_path = file_path.relative_to(PROJECT_ROOT)
                violations.append(f"{relative_path}:{line_number}: {module_name}")

    assert not violations, "Application 包含禁止依赖：\n" + "\n".join(violations)


def test_new_source_does_not_depend_on_legacy_compatibility_packages() -> None:
    violations: list[str] = []
    for file_path in sorted(GIMAP_ROOT.rglob("*.py")):
        source = file_path.read_text(encoding="utf-8")
        for module_name, line_number in _absolute_imported_names(source):
            root = module_name.split(".", maxsplit=1)[0].casefold()
            if root in {"calibration", "controllers", "trainset", "ui", "utils", "waxs"}:
                relative_path = file_path.relative_to(PROJECT_ROOT)
                violations.append(f"{relative_path}:{line_number}: {module_name}")

    assert not violations, "新架构源码不得反向依赖 legacy compatibility package：\n" + "\n".join(violations)


def test_deleted_compatibility_aliases_do_not_regrow() -> None:
    """The top-level alias packages and internal legacy bridges were removed."""
    regrown = [
        str(path.relative_to(PROJECT_ROOT))
        for root in ("calibration", "controllers", "trainset", "ui", "WAXS")
        for path in (PROJECT_ROOT / root).rglob("*.py")
    ]
    regrown += [
        str(path.relative_to(PROJECT_ROOT))
        for path in (PROJECT_ROOT / "utils").glob("*.py")
        if path.name != "__init__.py"
    ]
    regrown += [
        str(path.relative_to(PROJECT_ROOT))
        for path in GIMAP_ROOT.rglob("*.py")
        if path.name in {"legacy_bridge.py", "legacy_controller.py"}
    ]
    assert not regrown, "兼容别名已删除，调用方应直接导入 owner 模块：\n" + "\n".join(regrown)


def test_production_source_does_not_use_internal_legacy_bridges() -> None:
    violations: list[str] = []
    for file_path in sorted(GIMAP_ROOT.rglob("*.py")):
        for module_name, line_number in _imported_names(
            file_path.read_text(encoding="utf-8")
        ):
            if module_name.endswith(
                ("legacy_bridge", "legacy_controller")
            ):
                relative_path = file_path.relative_to(PROJECT_ROOT)
                violations.append(f"{relative_path}:{line_number}: {module_name}")

    assert not violations, "生产源码不得通过内部 legacy bridge 装配：\n" + "\n".join(
        violations
    )


def test_features_do_not_import_other_feature_internals() -> None:
    violations: list[str] = []
    features_root = GIMAP_ROOT / "features"
    for file_path in sorted(features_root.rglob("*.py")):
        relative = file_path.relative_to(features_root)
        owner = relative.parts[0]
        for module_name, line_number in _imported_names(file_path.read_text(encoding="utf-8")):
            prefix = "src.gimap.features."
            if not module_name.startswith(prefix):
                continue
            target = module_name.removeprefix(prefix).split(".", maxsplit=1)[0]
            if target != owner:
                relative_path = file_path.relative_to(PROJECT_ROOT)
                violations.append(f"{relative_path}:{line_number}: {module_name}")

    assert not violations, "Feature 不得导入其他 feature 内部实现：\n" + "\n".join(violations)


def test_shared_does_not_import_feature_implementations() -> None:
    violations: list[str] = []
    shared_root = GIMAP_ROOT / "shared"
    for file_path in sorted(shared_root.rglob("*.py")):
        for module_name, line_number in _imported_names(file_path.read_text(encoding="utf-8")):
            if module_name.startswith("src.gimap.features"):
                relative_path = file_path.relative_to(PROJECT_ROOT)
                violations.append(f"{relative_path}:{line_number}: {module_name}")

    assert not violations, "Shared 不得反向依赖 feature 实现：\n" + "\n".join(violations)


def test_settings_live_in_the_user_store_only() -> None:
    """The legacy ``core`` settings singletons and ``config`` modules are gone."""
    assert not list((PROJECT_ROOT / "core").glob("*.py"))
    assert not list((PROJECT_ROOT / "config").glob("*.py"))
    violations: list[str] = []
    for file_path in sorted(GIMAP_ROOT.rglob("*.py")):
        for module_name, line_number in _absolute_imported_names(
            file_path.read_text(encoding="utf-8")
        ):
            if module_name.split(".", maxsplit=1)[0] in {"core", "config"}:
                relative_path = file_path.relative_to(PROJECT_ROOT)
                violations.append(f"{relative_path}:{line_number}: {module_name}")
    assert not violations, "设置只能经由 AppContext 的 user store：\n" + "\n".join(violations)


MODULE_LIMIT = 1500
"""Lines a module may have: the failure it prevents is a module nobody can read and review in one sitting. Long
modules below it are listed by ``tools/check.py`` (over 800 lines) as candidates to split by responsibility."""
DATA_TABLES = ("src/gimap/app/presentation/i18n/",)
"""Tables of data (the translations) have no limit: they are read entry by entry, not as code."""
PHASE_NAMED_TESTS = re.compile(r"^test_(release2?|review|wave\d+[a-z]*|round\d+|usability|fix\d*)_")
"""Test files named after a development round (``test_review_…``) say when they were written, not what they check.
The ones from before 2026-12-15 are listed in ``tests/data/round_named_tests.txt``; they may be renamed or deleted
without an edit there, and no new one may join them."""


def test_modules_stay_readable() -> None:
    violations: list[str] = []
    for file_path in sorted((PROJECT_ROOT / "src").rglob("*.py")):
        relative_path = file_path.relative_to(PROJECT_ROOT).as_posix()
        if relative_path.startswith(DATA_TABLES):
            continue
        line_count = len(file_path.read_text(encoding="utf-8-sig").splitlines())
        if line_count > MODULE_LIMIT:
            violations.append(f"{relative_path}: {line_count} lines")
    assert not violations, f"Modules over {MODULE_LIMIT} lines; split them by responsibility:\n" + "\n".join(violations)


PHASE_NAMED_TABLES = re.compile(r"^zh_(fix|round\d*|review|usability|wave\d*[a-z]*|release\d*)(_|\.py$)")
OLD_PHASE_NAMED_TABLES = frozenset({
    "zh_fix_1.py",
    "zh_fix_2.py",
    "zh_fix_3.py",
    "zh_fix_4.py",
    "zh_fix_5.py",
    "zh_fix_6.py",
    "zh_fix_7.py",
    "zh_review.py",
    "zh_review_curves.py",
    "zh_review_display.py",
    "zh_review_phases.py",
    "zh_review_records.py",
    "zh_review_solutions.py",
    "zh_round2_analyze.py",
    "zh_round2_joint.py",
    "zh_round2_resume.py",
    "zh_round2_series.py",
    "zh_usability_analyze.py",
    "zh_usability_calibration.py",
    "zh_usability_gisaxs.py",
    "zh_usability_giwaxs.py",
})
"""Translation tables named after a development round (``zh_fix_3.py``) do not say where a sentence belongs. New
sentences go into the table of their area (a new area gets ``zh_<area>.py``); these old ones may only go away."""


def test_new_translations_go_into_the_table_of_their_area() -> None:
    folder = GIMAP_ROOT / "app" / "presentation" / "i18n"
    new = sorted(path.name for path in folder.glob("zh_*.py")
                 if PHASE_NAMED_TABLES.match(path.name) and path.name not in OLD_PHASE_NAMED_TABLES)
    assert not new, f"translation tables named after a development round: {new}; put the sentences into the table of their area"


def test_new_test_files_are_named_for_what_they_test() -> None:
    listed = PROJECT_ROOT / "tests" / "data" / "round_named_tests.txt"
    old = {line.strip() for line in listed.read_text(encoding="utf-8").splitlines()
           if line.strip() and not line.startswith("#")}
    new = sorted(path.name for path in (PROJECT_ROOT / "tests").glob("test_*.py")
                 if PHASE_NAMED_TESTS.match(path.name) and path.name not in old)
    assert not new, f"test files named after a development round: {new}; name them for the feature or behaviour they check"
