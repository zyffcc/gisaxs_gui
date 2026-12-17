"""Composition of the main menus: which workspace, dialog or setting each entry opens."""

from __future__ import annotations

import json

from pathlib import Path

from PyQt5.QtCore import QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QApplication

from .presentation.app_dialogs import (
    JSON_FILTER,
    ask_open_json,
    ask_save_json,
    close_details,
    inform,
    show_details,
    warn,
)
from .presentation.components import show_toast, visible_toasts
from .presentation.document_changes import notify_changed
from .presentation.i18n import current_language, language_changed, tr, trf
from .presentation.menu_bar import MainMenuBar, MenuCommands, ToolWindows
from .presentation.navigation import NAVIGATION_ITEMS
from .presentation.settings_dialog import SettingsDialog
from .presentation.theme import theme_manager
from .presentation.theme.appearance import Appearance
from .help_commands import HelpCommands
from .project import PROJECT_SUFFIX
from .project_notice import NOTE_CHARS, SHOWN_NAMES, SHOWN_NOTES, opened_notice  # noqa: F401 - re-exported
from .workspace_commands import WorkspaceCommands
from src.gimap.shared.file_paths import normalize_path

RECENT_PROJECTS_KEY = "recent_projects"
CLOSE_TITLE = "Close Project"
CLOSE_STOP_FIRST = "Stop {jobs} first, then close the project."


def _geometry_calibration_dialog(parent):
    from src.gimap.features.calibration.presentation.dialog import GeometryCalibrationDialog

    dialog = GeometryCalibrationDialog(parent)
    dialog.setModal(False)
    return dialog


def _format_converter_dialog(parent, *, current_file=""):
    from src.gimap.features.format_converter.presentation.dialog import FormatConverterDialog

    return FormatConverterDialog(parent, current_file=current_file)


def _xrr_series_dialog(parent):
    from src.gimap.features.xrr.presentation import XrrSeriesDialog

    return XrrSeriesDialog(parent)


class ApplicationMenus:
    """Owns the menu bar of the main window and the tool windows it opens."""

    def __init__(self, window):
        self.window = window
        self.tools = ToolWindows(window, window.app_context.preferences)  # each tool window where it was left
        self.appearance = Appearance(window.app_context.preferences)
        components = window.components
        self.help = HelpCommands(self)  # Example Data, Report a Problem, the error log, How to Cite
        commands = MenuCommands(
            reproduce_from_record=self.reproduce_from_record,
            open_files=self.open_files,
            open_files_label=self.open_files_label,
            open_folder=lambda: self._analyze_action("open_folder"),
            recent_paths=self.recent_paths,
            open_recent=self.open_recent,
            clear_recent=lambda: components.analyze_page.clear_recent(),
            save_parameters=self.save_parameters,
            load_parameters=self.load_parameters,
            open_project=self.open_project,
            save_project=self.save_project,
            save_project_as=self.save_project_as,
            close_project=self.close_project,
            quit=window.close,
            show_workspace=self.show_workspace,
            set_theme=self.appearance.set_theme,
            current_theme=lambda: theme_manager().mode,
            set_language=self.set_language,
            current_language=current_language,
            change_font_size=self.appearance.change_font,
            reset_font_size=self.appearance.reset_font,
            set_sidebar_collapsed=components.set_sidebar_collapsed,
            sidebar_collapsed=components.sidebar.is_collapsed,
            toggle_full_screen=self.toggle_full_screen,
            geometry_calibration=self.open_geometry_calibration,
            format_converter=lambda: self.open_format_converter(include_current=False),
            convert_current_file=lambda: self.open_format_converter(include_current=True),
            xrr_extractor=self.open_xrr_extractor,
            sem_analysis=self.open_sem,
            ai_fitting_workspace=self.open_ai_fitting_workspace,
            claude_assistant=components.ask_ai,  # as Analyze's Ask AI: with the notes of the Results step
            settings=self.open_settings,
            open_data_folder=self.open_data_folder,
            examples=self.help.examples(),
            open_example=self.help.open_example,
            report_problem=self.help.report_problem,
            check_updates=self.help.check_updates,  # a source folder: updated from GitHub, then restarted
            open_error_log=self.help.open_error_log,
            citation=self.help.citation,
            current_page=components.current_page_key,  # F1: the manual at the chapter of the workspace shown
            # Edit, Analyze and Fitting: each entry shows its workspace first, then runs the page's command.
            page_entries=WorkspaceCommands(self).entries(),
        )
        self.menu_bar = MainMenuBar(window, commands, NAVIGATION_ITEMS)
        # View ▸ Theme and View ▸ Language show what is applied, however it was chosen (Settings, or the saved
        # one at start). Both signals outlive this window: _sync_menus ignores a window that is gone.
        theme_manager().changed.connect(self._sync_menus)
        language_changed().connect(self._sync_menus)
        components.sidebar.collapsedChanged.connect(lambda _collapsed: self.menu_bar.sync())
        # The title names the project and the frame shown. After Analyze ▸ Clear the data are no
        # longer the project's, so Save Project asks for a file instead of overwriting it.
        page = components.analyze_page
        if hasattr(page, "convert_frame_action"):
            page.canvas_save_button.menu().aboutToShow.connect(self._detector_save_menu)
            page.convert_frame_action.triggered.connect(self._convert_frame)
        cleared = getattr(page, "filesCleared", None)  # the Analyze page's signal (contract)
        if cleared is not None:
            cleared.connect(self._files_cleared)
        page.analysisShown.connect(lambda _analysis: self._sync_title())
        page.analysisShown.connect(lambda analysis: self._offer_current(str(analysis.path)))
        if cleared is not None:
            cleared.connect(lambda: self._offer_current(""))
        failed = getattr(page, "analysisFailed", None)  # a frame that could not be read is still the current one
        if failed is not None:
            failed.connect(lambda _message: self._sync_title())
            failed.connect(self._frame_failed)
            failed.connect(lambda _: self._offer_current(""))
        # What changes the work: looked at at once by the window's DocumentSession (when it has one).
        for signal in (page.analysisShown, cleared, getattr(page, "fileRemoved", None)):
            if signal is not None:
                signal.connect(notify_changed)
        self._sync_title()

    document = None
    """The window's ``DocumentSession`` (unsaved changes, autosave), attached by the launcher; ``None`` in a
    window built by a test or a script, which then neither marks changes nor asks before replacing them."""

    def attach_document(self, document) -> None:
        self.document = document
        document.changed.connect(lambda _dirty: self._sync_title())
        self._sync_title()

    def _frame_failed(self, _message: str) -> None:
        """A frame that could not be read goes off Recent, and the user is told (it would fail again there)."""
        page = self.window.components.analyze_page
        path = getattr(page.view_model, "current_path", None)
        forget = getattr(page, "forget_recent", None)
        if path is None or forget is None:
            return
        if forget(path):  # (a folder on Recent stays: its other frames may be fine)
            show_toast(self.window, trf("{name} could not be opened and was removed from Recent.",
                                        name=Path(str(path)).name), level="warning")

    # -- workspaces ---------------------------------------------------------

    def show_workspace(self, key: str) -> None:
        runtime = getattr(self.window, "runtime", None)
        if runtime is not None:
            runtime.navigate(key)
        else:
            self.window.components.show_page(key)

    def open_sem_photo(self, path):
        """A PNG, JPEG or BMP dropped on Start is no detector format: it opens in SEM without a question, and the
        SEM window says how to analyse scattering data instead."""
        from src.gimap.features.sem.bootstrap import create_sem_window

        if self.sem_running():
            show_toast(self.window, tr("SEM is busy. The image was not replaced."), level="warning")
            return False
        self.tools.show("sem", create_sem_window).open_image(path, independent=True, photo_note=True)
        show_toast(self.window, trf("{name} opened in SEM Particle Analysis.", name=Path(path).name), level="info")
        return True

    def open_sem(self, prediction=None):
        """Open independent SEM analysis, optionally with a copied radius prediction."""
        from src.gimap.features.sem.bootstrap import create_sem_window

        tool = self.tools.show("sem", create_sem_window)
        if prediction is None:
            tool.set_prediction(None)
        else:
            tool.set_prediction(
                prediction["radius_nm"], prediction["probability"],
                source=prediction.get("source", ""), metadata=prediction.get("metadata"),
            )
        return tool

    def sem_running(self) -> bool:
        tool = self.tools.get("sem")
        return bool(tool is not None and tool.running())

    def shutdown_sem(self) -> bool:
        tool = self.tools.get("sem")
        return True if tool is None else tool.shutdown()

    def _analyze_action(self, name: str) -> None:
        self.show_workspace("analyze")
        getattr(self.window.components.analyze_page, name)()

    def _open_command(self):
        """Keep the menu label, hint and shortcut action in sync with the current workspace."""
        c = self.window.components
        page = c.current_page_key()
        if page == "fitting" and c.fitting_workspace.fit_page.isVisible():
            return (c.fitting_workspace.fit_page.open_curve_dialog, tr("&Open Curve…"),
                    tr("Open a 1D curve (q, I, σ) — Analyze ▸ Send to Fitting opens its cut here"))
        if page == "home":
            return c.open_start_files, tr("&Open Data…"), c.home_page.open_button.toolTip()
        return (lambda: self._analyze_action("open_files"), tr("&Open Data…"),
                tr("Open detector frames (CBF, NeXus/HDF5, TIFF, EDF) in Analyze"))

    def open_files(self) -> None:
        self._open_command()[0]()

    def open_files_label(self) -> tuple[str, str]:
        return self._open_command()[1:]

    def open_recent(self, path: str) -> bool:
        """Projects restore directly; detector sources start a cancellable background import."""
        if str(path).lower().endswith(PROJECT_SUFFIX):
            return self.open_project(path)
        accepted = bool(self.window.components.analyze_page.import_paths([path]))
        if accepted:
            self.show_workspace("analyze")
        return accepted

    def recent_paths(self) -> list:
        """Recent projects first, then the recent data of Analyze."""
        projects = [path for path in self._recent_projects() if Path(path).exists()]
        return (projects + list(self.window.components.analyze_page.recent_paths()))[:12]

    # -- projects -------------------------------------------------------------

    project_path = ""

    def _recent_projects(self) -> list:
        """Stored projects, one spelling each (``str(Path)``; ``C:/a.gimap`` and ``C:\\a.gimap`` are one)."""
        stored = self.window.app_context.preferences.get(RECENT_PROJECTS_KEY, [])
        recent, seen = [], set()
        for item in stored if isinstance(stored, list) else []:
            if not item:
                continue
            path = str(Path(str(item)))
            if path.casefold() not in seen:
                seen.add(path.casefold())
                recent.append(path)
        return recent

    def _remember_project(self, path) -> None:
        key = str(Path(path))  # Save gives backslashes, the Open dialog forward slashes: one entry
        self.project_path = key
        recent = [key] + [item for item in self._recent_projects() if item.casefold() != key.casefold()]
        self.window.app_context.preferences.set(RECENT_PROJECTS_KEY, recent[:6])
        self._sync_title()

    def _forget_project(self, path) -> bool:
        """Take a project that could not be opened off Recent; ``True`` when it was there."""
        key = str(Path(path)).casefold()
        recent = self._recent_projects()
        kept = [item for item in recent if item.casefold() != key]
        if len(kept) == len(recent):
            return False
        self.window.app_context.preferences.set(RECENT_PROJECTS_KEY, kept)
        return True

    def _files_cleared(self) -> None:
        """Analyze ▸ Clear: what is open next is not the project any more (Save Project asks where)."""
        self.project_path = ""
        self._sync_title()

    def window_title(self) -> str:
        """``GIMaP — project · frame``, ``GIMaP — frame``, ``GIMaP — project`` or ``GIMaP``; with a
        ``DocumentSession`` Qt's ``[*]`` follows (``*`` while the work has unsaved changes), and a second GIMaP
        says that its settings are read-only."""
        path = getattr(self.window.components.analyze_page.view_model, "current_path", None)
        frame = Path(path).name if path else ""
        project = Path(self.project_path).stem if self.project_path else ""
        shown = " · ".join(part for part in (project, frame) if part)
        title = f"GIMaP — {shown}" if shown else "GIMaP"
        if getattr(self.window.app_context, "read_only", False):
            title += " " + tr("(read-only settings)")
        return title + "[*]" if self.document is not None else title

    def _sync_title(self) -> None:
        self.window.setWindowTitle(self.window_title())
        self.window.setWindowModified(bool(self.document is not None and self.document.dirty))

    def open_project(self, path=None) -> bool:
        from . import project

        if self._jobs_keep_the_project_closed():
            return False
        if not path:
            folder = str(Path(self.project_path).parent) if self.project_path else ""
            path = ask_open_json(self.window, tr("Open Project"), folder, tr(project.PROJECT_FILTER))
            if not path:
                return False
        try:
            data = project.read(path)
        except (OSError, ValueError) as exc:  # "not a GIMaP project" and the like are in the table; others as they are
            # A file that cannot be read: the reason in words, not "[Errno 2] …" with the whole path again.
            reason = (exc.strerror if isinstance(exc, OSError) else "") or str(exc)
            text = trf("{name} could not be opened: {error}", name=Path(path).name, error=tr(reason))
            if isinstance(exc.__cause__, json.JSONDecodeError) and exc.__cause__.doc.lstrip().startswith("{"):
                text = trf("{name} appears incomplete. Try a backup or open the original frames and calibration. "
                           "Save the rebuilt project under a new name.", name=Path(path).name)
            if self._forget_project(path):
                text += "\n\n" + tr("It was removed from Recent.")
            warn(self.window, tr("Open Project"), text)
            return False
        components = self.window.components
        if self.document is not None and not self.document.may_close():
            return False
        if not self._series_results_may_go():
            return False
        missing = project.missing(data, path)
        notes = project.apply(components, data, path)
        decline = getattr(components.analyze_page, "decline_last_setup", None)
        if decline is not None:  # the project's own set-up wins over the last session's
            decline()
        self._remember_project(path)
        if self.document is not None:
            self.document.mark_clean()
        page = data.get("page") if data.get("page") in components.pages else "analyze"
        self.show_workspace(page)
        self._say_opened(Path(path).name, missing, notes)
        return True

    def close_project(self) -> bool:
        """File ▸ Close Project: every page as it starts (Analyze without frames, Fitting without a curve or a
        series, Compare and Sputter empty), the title without a project. Unsaved work is asked about first, as
        before a project opens; a running job keeps it open."""
        from . import project

        if self._jobs_keep_the_project_closed(CLOSE_TITLE, CLOSE_STOP_FIRST):
            return False
        if self.document is not None and not self.document.may_close():
            return False
        if not self._series_results_may_go():
            return False
        project.apply(self.window.components, {}, None)  # every page is told: none of its work stays
        self.project_path = ""
        if self.document is not None:
            self.document.mark_clean()
        self._sync_title()
        self.show_workspace("home")
        show_toast(self.window, tr("Closed the project. Open frames, a curve or a project to start again."), level="ok")
        return True

    _project_notice = None

    def _say_opened(self, name: str, missing: list, notes: list) -> None:
        """One short notice. When the project's data moved it counts the files that are gone and names the
        first; every path and what each page could not restore are behind Details…, never in the toast.
        With files gone the notice stays until it is closed (Details… is the only place that lists them);
        the notice and the Details window of the project opened before go: they are about other data."""
        for toast in visible_toasts(self.window):
            if toast is self._project_notice:
                toast.close()
        self._project_notice = None
        close_details(self.window)
        if not missing and not notes:
            show_toast(self.window, trf("Opened the project {name}.", name=name), level="ok")
            return
        text, summary, details = opened_notice(name, missing, notes)
        self._project_notice = show_toast(
            self.window, text, level="warning", timeout_ms=0 if missing else None,
            action=(tr("Details…"), lambda: show_details(self.window, tr("Open Project"), summary, details)))

    def _jobs_keep_the_project_closed(self, title: str = "Open Project",
                                      template: str = "Stop {jobs} first, then open the project.") -> bool:
        """A project replaces what Analyze, Fitting and Compare hold, so it opens only when no job runs: a
        running In-situ series would otherwise go on under the new project and Save would write its frames
        there. Refused before anything is asked or applied (the project, the title and Recent stay). A job
        cannot be stopped and waited for here: Stop lets the frame in progress finish."""
        jobs = self.window.components.running_jobs()
        if jobs:
            warn(self.window, tr(title), trf(template, jobs=self.window.components.jobs_text(jobs)))
        return bool(jobs)

    def _series_results_may_go(self) -> bool:
        """A project replaces the In-situ series: frames fitted there and not saved (as a table or in a project)
        are asked about first, with the series page's own question (Save, Discard, Cancel). ``False``: they
        stay — asked once the project could be read and before anything of it is applied, so a Cancel leaves
        the window, the title and Recent as they were."""
        series = getattr(self.window.components.fitting_workspace, "series_page", None)
        ask = getattr(series, "_may_drop_results", None)  # the series page's contract
        return True if ask is None else bool(ask())

    def _project_folder(self) -> Path:
        """Where Save Project As… suggests a project with no frame listed: the folder Analyze opened last, else
        the home folder (never a bare name, which would land in the working folder)."""
        last = getattr(self.window.components.analyze_page, "last_folder", "")  # Analyze's contract
        folder = Path(last) if isinstance(last, str) and last else Path.home()
        return folder if folder.is_dir() else Path.home()

    def save_project(self) -> bool:
        if not self.project_path:
            return self.save_project_as()
        return self._write_project(self.project_path)

    def save_project_as(self) -> bool:
        from . import project

        components = self.window.components
        files = components.analyze_page.view_model.state.files
        if self.project_path:
            suggested = Path(self.project_path)
        elif files:
            suggested = Path(files[0]).parent / f"{Path(files[0]).stem}.gimap"
        else:  # nothing listed (after Clear): a real folder, not a bare name in the working folder
            suggested = self._project_folder() / "sample.gimap"
        path = ask_save_json(self.window, tr("Save Project"), str(suggested), tr(project.PROJECT_FILTER))
        return bool(path) and self._write_project(path)

    def _write_project(self, path) -> bool:
        from . import project

        try:
            written = project.save(self.window.components, path, self.window.components.current_page_key() or "")
        except (OSError, TypeError, ValueError) as exc:
            warn(self.window, tr("Save Project"), trf("The project could not be saved: {error}", error=exc))
            return False
        self._remember_project(written)
        series = getattr(getattr(self.window.components, "fitting_workspace", None), "series_page", None)
        if series is not None and hasattr(series, "results_kept"):
            series.results_kept()  # the project holds the series' fits: Fitting asks no longer to save them
        if self.document is not None:
            self.document.mark_clean(settle=0)
        show_toast(self.window, trf("Saved the project {name}", name=written.name), level="ok",
                   action=(tr("Open Folder"), lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(written.parent)))))
        return True

    def set_language(self, language: str) -> None:
        """View ▸ Language: as Settings ▸ Appearance ▸ Language, saved and applied to every open window."""
        self.appearance.set_language(language, QApplication.topLevelWidgets())

    def _sync_menus(self, *_args) -> None:
        try:
            self.menu_bar.sync()
        except RuntimeError:  # the window is gone
            pass

    def toggle_full_screen(self) -> None:
        if self.window.isFullScreen():
            self.window.showNormal()
        else:
            self.window.showFullScreen()

    # -- parameters ---------------------------------------------------------

    def _runtime_or_warn(self, title: str):
        runtime = getattr(self.window, "runtime", None)
        if runtime is None:
            inform(self.window, tr(title), tr("GIMaP is still starting; try again in a moment."))
        return runtime

    def save_parameters(self) -> None:
        runtime = self._runtime_or_warn("Save Fitting Parameters")
        if runtime is None:
            return
        path = ask_save_json(self.window, tr("Save Fitting Parameters"), "gimap_parameters.json", tr(JSON_FILTER))
        if not path:
            return
        if runtime.save_parameters_to_file(normalize_path(path)):
            written = Path(normalize_path(path))
            show_toast(self.window, trf("Saved {name}", name=written.name), level="ok",
                       action=(tr("Open Folder"), lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(written.parent)))))
        else:
            warn(self.window, tr("Save Fitting Parameters"), tr("The parameters could not be saved."))

    def load_parameters(self) -> None:
        runtime = self._runtime_or_warn("Load Fitting Parameters")
        if runtime is None:
            return
        path = ask_open_json(self.window, tr("Load Fitting Parameters"), "", tr(JSON_FILTER))
        if not path:
            return
        if runtime.load_parameters_from_file(normalize_path(path)):
            show_toast(self.window, trf("Loaded {name}", name=Path(normalize_path(path)).name), level="ok")
        else:
            warn(self.window, tr("Load Fitting Parameters"), tr("The parameters could not be loaded."))

    # -- tools --------------------------------------------------------------

    def reproduce_from_record(self, parent=None, path=None):
        from .presentation.reproduction import offer_record
        from .reproduce import reproduce_record

        return offer_record(parent or self.window, reproduce_record, path)

    def open_geometry_calibration(self):
        return self.tools.show("calibration", _geometry_calibration_dialog)

    def current_detector_file(self) -> str:
        """File shown in the active workspace, if it shows one."""
        components = self.window.components
        key = components.current_page_key()
        if key == "analyze":
            path = components.analyze_page.view_model.current_path
            return str(path) if path else ""
        return ""

    def open_xrr_extractor(self):
        current = self.current_detector_file()

        def create(parent):
            dialog = _xrr_series_dialog(parent)
            if current:
                dialog.offer_analyze_series(current)
            return dialog

        return self.tools.show("xrr", create)

    def _detector_save_menu(self):
        page = self.window.components.analyze_page
        detector = page.view_combo.currentIndex() == 0
        page.canvas_save_data_action.setVisible(not detector)
        analysis = page.view_model.state.analysis
        page.convert_frame_action.setVisible(detector and not (analysis and analysis.summed_frames))
        page.convert_frame_action.setEnabled(analysis is not None and not analysis.summed_frames
                                             and analysis.path == page.view_model.current_path)

    def _convert_frame(self):
        page = self.window.components.analyze_page
        frame = page.view_model.state.analysis
        if not frame or frame.summed_frames or frame.path != page.view_model.current_path:
            return

        def create(parent):
            dialog = _format_converter_dialog(parent, current_file=str(frame.path))
            dialog.open_converted = self.open_recent
            if not dialog.select_single_frame(frame.frame_index + 1):
                show_toast(dialog, tr("Could not select this frame. Check the input and frame number."), level="warning")
            return dialog

        def existing(dialog):
            show_toast(dialog, tr("Converter already open. Its inputs and frame selection were kept."), level="warning")

        self.tools.show("converter", create, reuse=existing)

    def _offer_current(self, path):
        offer = getattr(self.tools.get("converter"), "offer_current_file", None)
        if offer:
            offer(path)

    def open_format_converter(self, *, include_current: bool):
        current = self.current_detector_file() if include_current else ""

        def reuse(dialog) -> None:
            if not current:
                return
            use = getattr(dialog, "use_current_file", None)  # the converter's own way: it says why it cannot
            if use is not None:  # read a frame (EDF) instead of enabling a button that does nothing
                use(current)
                return
            dialog.current_file = current
            dialog.current_button.setEnabled(True)
            dialog.add_paths([current])

        dialog = self.tools.show(
            "converter",
            lambda parent: _format_converter_dialog(parent, current_file=current),
            reuse=reuse,
        )
        dialog.open_converted = self.open_recent
        if not include_current:
            self._offer_current(self.current_detector_file())
        return dialog

    def open_ai_fitting_workspace(self) -> None:
        runtime = self._runtime_or_warn("1D Predict")
        if runtime is not None:
            runtime.fitting.open_ai_fitting_workspace()

    def open_settings(self) -> None:
        context = self.window.app_context
        store = getattr(context.settings, "store", None)
        dialog = SettingsDialog(
            self.window,
            preferences=context.preferences,
            settings=context.settings,
            data_dir=context.data_dir,
            migrated_from=getattr(store, "migrated_from", None),
            extra_pages=(
                (  # no description: the page's own first line says what each run sends
                    "Assistant",
                    "",
                    lambda parent: self.window.components.assistant().settings_page(parent),
                ),
            ),
        )
        dialog.exec_()
        dialog.deleteLater()  # not kept as a hidden child of the window (walked at every language switch)
        self.menu_bar.sync()

    def open_data_folder(self) -> None:
        folder = self.window.app_context.data_dir
        if folder is None:
            inform(self.window, tr("User Data"), tr("This session keeps its data in memory."))
            return
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


__all__ = ["ApplicationMenus", "NOTE_CHARS", "SHOWN_NAMES", "SHOWN_NOTES", "opened_notice"]
