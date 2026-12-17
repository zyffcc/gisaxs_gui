"""Review calibration and incidence for each folder in Batch Export."""
import re
from collections import Counter

from src.gimap.app.presentation.i18n import tr


class FolderSettingsMixin:
    def _folder_settings(self, folder_sources):
        labels = {}
        names = Counter(folder.name for folder in folder_sources)
        options = {}
        for folder, source in folder_sources.items():
            name = str(folder) if names[folder.name] > 1 else folder.name
            if source.choices:
                labels[folder] = name
                options[folder] = [(tr("Choose a PONI file…"), None)]
                for item in source.choices:
                    if item.digest:
                        summary = f"{item.distance_mm:g} mm · SHA-256 {item.digest[:10]}"
                    else:
                        summary = tr("Cannot verify this calibration")
                    options[folder].append((f"{item.path.name} · {summary}", item if item.digest else None))
            else:
                file = (f"{source.path.name} · SHA-256 {source.digest[:10]}" if source.path
                        else tr("Check the profile for each frame"))
                labels[folder] = f"{name}  ·  {file}"
        title = tr("Calibration and αi (°) for each folder") if options else tr("Incidence αi (°) for each folder")
        hint = (tr("Choose one calibration for all frames in each folder. Check the log and enter each angle. "
                   "If the calibration changes within a folder, export separate groups.") if options else
                tr("Enter each angle from your notes. Different calibrations or angles give no combined live map. "
                   "Sums stop at folder boundaries."))
        self.setup_folder_angles(title, labels, tr("Use frame headers or profiles instead (0° if missing)"), hint, options)
        for field in self.angle_fields.values():
            field.textChanged.connect(self._sync)
        for box in self.calibration_fields.values():
            box.currentIndexChanged.connect(self._sync)
        self.angle_defaults.toggled.connect(self._sync)
        self.load_settings_button.hide()
        self.save_settings_button.hide()

    def prefill_folder_angles(self, degrees):
        """Each folder's αi starts at the one set by hand, to be checked and confirmed for every folder."""
        for field in self.angle_fields.values():
            if not field.text():
                field.setText(format(round(float(degrees), 3), "g"))

    def folder_choices(self):
        return {folder: box.currentData() for folder, box in self.calibration_fields.items()}

    def _folder_settings_ready(self):
        return bool(self.folder_angles()) and all(self.folder_choices().values())

    def folder_angles(self):
        if not self.angle_fields:
            return {}
        if self.angle_defaults.isChecked():
            return dict.fromkeys(self.angle_fields)
        angles = {}
        for folder, field in self.angle_fields.items():
            value = field.text().strip().replace(",", ".")
            if not re.fullmatch(r"(?:[0-9]{1,2}|[0-9]{0,2}[.][0-9]{1,3})", value) or float(value) > 10:
                return {}
            angles[folder] = float(value)
        return angles
