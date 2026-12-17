"""Save a complete profile as a separate folder. Never replace a previous run."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PyQt5.QtWidgets import QFileDialog

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.figures import publication_figure, save_figure

from ...application.profile_record import grid_csv, profile_record


def _plot(record, path):
    profile = record["profile"]
    name, unit = profile["parameter"], profile["unit"]
    figure = publication_figure(16, 10)
    ax = figure.subplots()
    rows = profile["grid"]
    x, y = [row["value"] for row in rows], [row["delta"] for row in rows]
    low, high = profile["interval"]
    if low is not None and high is not None:
        ax.axvspan(low, high, color="#e1f3ef", zorder=0)
    ax.axhline(1, color="#35716a", lw=1, ls="--", label="Δχ² = 1")
    ax.axvline(profile["best_value"], color="#738195", lw=1, ls=":", label="Original fit")
    ax.plot(x, y, color="#174e83", marker="o", markersize=3, linewidth=1.2)
    flagged = [row for row in rows if row["status"] != "converged" or row["at_bounds"]]
    if flagged:
        ax.scatter([row["value"] for row in flagged], [row["delta"] for row in flagged],
                   facecolors="none", edgecolors="#b45a18", s=32, label="Check fit or bound")
    ax.set_xlabel(f"{name} ({unit})" if unit else name)
    ax.set_ylabel("Scaled Δχ²")
    ax.set_title(f"Profile of {name}   ·   {len(rows)} points", loc="left")
    ax.ticklabel_format(useOffset=False, axis="x")
    ax.legend(fontsize=8, loc="best")
    ax.spines[["top", "right"]].set_visible(False)
    digest = (record["curve"].get("source") or {}).get("sha256")
    note = f"Δχ² = (Σr² − {profile['best_total']:.7g}) / {profile['scale']:.7g}"
    if digest:
        note += "     ·     SHA-256 " + digest[:10]
    figure.supxlabel(note, fontsize=8)
    save_figure(figure, path, dpi=300)


def _save_set(parent, stem, record):
    with TemporaryDirectory(dir=parent, prefix=".gimap-profile-") as work:
        folder = Path(work)
        (folder / "profile.json").write_text(json.dumps(record, indent=2, allow_nan=False, ensure_ascii=False),
                                             encoding="utf-8")
        (folder / "profile.csv").write_text(grid_csv(record), encoding="utf-8")
        _plot(record, folder / "profile.png")
        target = parent / stem
        number = 1
        while target.exists() or target.is_symlink():
            number += 1
            target = parent / f"{stem}_{number}"
        folder.rename(target)
    return target


class ProfileExportMixin:
    def _render_profile_save(self):
        folder = self._profile_folder
        if folder is None and not self._profile_error:
            self.profile_delivery.hide()
            return
        if folder is not None:
            message = trf("Saved plot (PNG), grid (CSV) and record (JSON) in {folder}.", folder=folder.name)
        else:
            message = trf("Could not save: {error}", error=self._profile_error)
        self.profile_saved.setText(message)
        self.profile_saved.setToolTip(str(folder) if folder else message)
        self.profile_open_folder.setEnabled(folder is not None)
        self.profile_delivery.show()

    def _open_profile_folder(self):
        from .results import folder_action

        if self._profile_folder:
            _, show = folder_action(self._profile_folder / "profile.csv")
            show()

    def save_profile_dialog(self, folder=None):
        from .results import folder_action, start_folder

        self._check_profile()
        profile = self._profile_result
        if profile is None or self.tasks.is_busy():
            return None
        if folder is None:
            start = start_folder(self._remembered("save_folder"), self._remembered("folder"))
            folder = QFileDialog.getExistingDirectory(self.uncertainty_dialog, tr("Save χ² Profile"), str(start))
        self._check_profile()
        if not folder or self._profile_result is not profile or self.tasks.is_busy():
            return None
        try:
            curve, result, _ = self._profile_context
            record = profile_record(profile, result, self._data(), curve, self.session.selection())
            stem = f"{self._stem()}_{record['profile']['parameter']}_profile"
            saved = _save_set(Path(folder), stem, record)
        except (OSError, ValueError, RuntimeError) as exc:
            self._profile_folder, self._profile_error = None, str(exc)
            self._render_profile_save()
            self._save_failed(exc)
            return None
        self._remember(save_folder=str(folder))
        self._profile_folder, self._profile_error = saved, None
        self._render_profile_save()
        self._status(self.profile_saved.text(), "ok", action=folder_action(saved / "profile.csv"))
        return saved
