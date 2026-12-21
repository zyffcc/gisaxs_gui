"""Layout of Rank Phases (Phases ▸ Rank Phases…): a CIF folder, what to rank, the ranking table."""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialogButtonBox, QHBoxLayout, QHeaderView, QLabel, QPushButton, QTableWidget,
    QVBoxLayout,
)

from src.gimap.app.presentation.components import FilePicker
from src.gimap.app.presentation.components.table_copy import enable_table_copy

RANK_COLUMNS = ("Phase", "Explains", "Its strong rings", "By chance", "Δd/d", "Note", "File")


class PhaseRankingView:
    def setup_ranking_view(self, dialog) -> None:
        dialog.setWindowTitle("Rank Phases")
        dialog.resize(980, 560)
        layout = QVBoxLayout(dialog)
        intro = QLabel(
            "Ranks phases by how well their powder rings explain the peaks of this frame's I(q): the share of the "
            "peak area at a ring of the phase, times the share of the phase's strong rings seen. A pointer to the "
            "phases to check (Unit Cell, pole figures), not an identification: texture, strain or a wrong geometry "
            "change which rings are seen and where.", dialog)
        intro.setWordWrap(True)
        intro.setProperty("gimapRole", "muted")
        layout.addWidget(intro)
        self.folder_picker = FilePicker(dialog, placeholder="A folder of CIF files (its subfolders too)",
                                        browse_text="Choose Folder…")
        self.folder_picker.setToolTip("Every .cif in the folder and its subfolders is read and ranked")
        layout.addWidget(self.folder_picker)
        options = QHBoxLayout()
        self.library_check = QCheckBox("Include the common phases", dialog)
        self.library_check.setChecked(True)
        self.library_check.setToolTip("The twelve phases of Add Common Phase: substrates, electrodes and perovskites")
        self.rest_check = QCheckBox("Only the peaks the listed phases leave unexplained", dialog)
        self.rest_check.setToolTip(
            "Rank against the peaks that no reflection of the phases already shown explains: which phase is missing")
        options.addWidget(self.library_check)
        options.addWidget(self.rest_check)
        options.addStretch(1)
        self.rank_button = QPushButton("Rank", dialog)
        self.rank_button.setObjectName("analyzeRankPhases")
        options.addWidget(self.rank_button)
        layout.addLayout(options)
        self.ranking_status = QLabel(dialog)
        self.ranking_status.setWordWrap(True)
        layout.addWidget(self.ranking_status)
        self.ranking_table = QTableWidget(0, len(RANK_COLUMNS), dialog)
        self.ranking_table.setObjectName("analyzePhaseRanking")
        self.ranking_table.setHorizontalHeaderLabels(RANK_COLUMNS)
        self.ranking_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.ranking_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.ranking_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.ranking_table.verticalHeader().setDefaultAlignment(Qt.AlignCenter)
        self.ranking_table.setWordWrap(False)
        header = self.ranking_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.Stretch)  # the note: whole in its tooltip
        enable_table_copy(self.ranking_table)
        layout.addWidget(self.ranking_table, 1)
        self.ranking_peaks_label = QLabel(dialog)  # which peaks the selected phases explain, which none of them
        self.ranking_peaks_label.setWordWrap(True)
        self.ranking_peaks_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.ranking_peaks_label)
        legend = QLabel(
            "Explains: the measured peaks within the assignment tolerance of a ring of the phase, and their share of "
            "the peak area. Its strong rings: the share of the phase's powder intensity in the measured q range that "
            "lies at a measured peak, then strong rings with no peak. By chance: the peaks rings as dense as the "
            "phase's explain at random, and the probability of explaining as many (p, and among all the phases "
            "ranked). Δd/d: the median spacing "
            "difference of the explained peaks (strain, or a distance error).", dialog)
        legend.setWordWrap(True)
        legend.setProperty("gimapRole", "muted")
        layout.addWidget(legend)
        buttons = QHBoxLayout()
        self.add_ranked_button = QPushButton("Add Selected", dialog)
        self.add_ranked_button.setToolTip("Add the selected phases to the list of phases, as Add from CIF does")
        self.add_ranked_button.setEnabled(False)
        buttons.addWidget(self.add_ranked_button)
        self.save_ranking_button = QPushButton("Save…", dialog)
        self.save_ranking_button.setToolTip("Save the ranking as a table, with a record of the peaks and of what was "
                                            "ranked beside it")
        self.save_ranking_button.setEnabled(False)
        buttons.addWidget(self.save_ranking_button)
        buttons.addStretch(1)
        self.ranking_buttons = QDialogButtonBox(QDialogButtonBox.Close, dialog)
        buttons.addWidget(self.ranking_buttons)
        layout.addLayout(buttons)


__all__ = ["PhaseRankingView", "RANK_COLUMNS"]
