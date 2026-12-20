"""The results of Batch Export fits, below the map and its two vertically stacked curves."""

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView, QComboBox, QDoubleSpinBox, QGroupBox, QHBoxLayout, QLabel, QTableWidget, QTabWidget,
    QVBoxLayout, QWidget,
)

from src.gimap.app.presentation.components import AdvancedSection, CurvePlot
from src.gimap.app.presentation.components.table_copy import enable_table_copy
from src.gimap.app.presentation.i18n import DATA_HEADERS


class SeriesFitView:
    def setup_series_fit_results(self, parent: QWidget, host: QVBoxLayout) -> None:
        self.series_fit_results = QGroupBox("Results: batch fitting", parent)
        self.series_fit_results.setObjectName("analyzeSeriesFitResults")
        box = QVBoxLayout(self.series_fit_results)
        box.setContentsMargins(8, 8, 8, 8)
        self.series_fit_summary = QLabel("", self.series_fit_results)
        self.series_fit_summary.setWordWrap(True)
        self.series_fit_summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        box.addWidget(self.series_fit_summary)
        self.series_fit_table = QTableWidget(self.series_fit_results)
        self.series_fit_table.setObjectName("analyzeSeriesFitTable")
        self.series_fit_table.setProperty(DATA_HEADERS, True)
        self.series_fit_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.series_fit_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.series_fit_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.series_fit_table.verticalHeader().hide()
        self.series_fit_table.setTextElideMode(Qt.ElideMiddle)  # frame names differ at their end
        self.series_fit_table.setMinimumHeight(140)
        self.series_fit_table.setMaximumHeight(220)
        enable_table_copy(self.series_fit_table)
        box.addWidget(self.series_fit_table)
        self.series_fit_note = QLabel("", self.series_fit_results)
        self.series_fit_note.setWordWrap(True)
        self.series_fit_note.setTextInteractionFlags(Qt.TextSelectableByMouse)
        box.addWidget(self.series_fit_note)
        self.series_fit_tabs = QTabWidget(self.series_fit_results)
        self.series_fit_plot = CurvePlot("", self.series_fit_tabs, log_x=False, sides=False)
        self.series_fit_plot.setObjectName("analyzeSeriesFitCurve")
        self.series_fit_plot.setMinimumHeight(230)
        self.series_fit_tabs.addTab(self.series_fit_plot, "Fit curve")
        trend = QWidget(self.series_fit_tabs)
        layout = QVBoxLayout(trend)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("Parameter", trend))
        self.series_fit_parameter = QComboBox(trend)
        self.series_fit_parameter.setObjectName("analyzeSeriesFitParameter")
        self.series_fit_parameter.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.series_fit_parameter.setMinimumContentsLength(12)
        row.addWidget(self.series_fit_parameter, 1)
        layout.addLayout(row)
        self.series_fit_trend_plot = CurvePlot("", trend, log_y=False, sides=False)
        self.series_fit_trend_plot.setObjectName("analyzeSeriesFitTrend")
        self.series_fit_trend_plot.setMinimumHeight(210)
        self.series_fit_trend_plot.add_save_menu()  # the trend as a figure, or its values as a table
        layout.addWidget(self.series_fit_trend_plot)
        self.series_fit_trend_note = QLabel("", trend)  # the bars, the reference of a change, what else moves a peak
        self.series_fit_trend_note.setObjectName("analyzeSeriesFitTrendNote")
        self.series_fit_trend_note.setWordWrap(True)
        self.series_fit_trend_note.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.series_fit_trend_note.hide()
        layout.addWidget(self.series_fit_trend_note)
        self._setup_trend_fit(trend, layout)
        self.series_fit_tabs.addTab(trend, "Parameter trend")
        box.addWidget(self.series_fit_tabs)
        self.series_fit_results.hide()
        host.addWidget(self.series_fit_results)


    def _setup_trend_fit(self, parent: QWidget, layout: QVBoxLayout) -> None:
        """Fit trend (folded): a model through the points shown, between Fit from and Fit to."""
        self.trend_fit_section = AdvancedSection(
            "Fit trend", "Fit a straight line, an exponential approach, Avrami (JMAK) or a power law to the trend "
            "shown, between Fit from and Fit to; the fitted curve is drawn over the points.", parent)
        self.trend_fit_section.setObjectName("analyzeTrendFit")
        row = QHBoxLayout()
        row.addWidget(QLabel("Model", self.trend_fit_section))
        self.trend_fit_model = QComboBox(self.trend_fit_section)
        self.trend_fit_model.setObjectName("analyzeTrendFitModel")
        for text, model in (("Straight line", "line"), ("Exponential approach", "exponential"),
                            ("Avrami (JMAK)", "avrami"), ("Power law", "power law")):
            self.trend_fit_model.addItem(text, model)
        row.addWidget(self.trend_fit_model, 1)
        self.trend_fit_section.add_layout(row)
        limits = QHBoxLayout()
        self.trend_fit_from, self.trend_fit_to, self.trend_fit_origin = (_trend_spin(self.trend_fit_section)
                                                                         for _ in range(3))
        self.trend_fit_from.setToolTip("The first x fitted.")
        self.trend_fit_to.setToolTip("The last x fitted.")
        self.trend_fit_origin_label = QLabel("t₀", self.trend_fit_section)
        for widget in (QLabel("Fit from", self.trend_fit_section), self.trend_fit_from,
                       QLabel("Fit to", self.trend_fit_section), self.trend_fit_to, self.trend_fit_origin_label,
                       self.trend_fit_origin):
            limits.addWidget(widget)
        limits.addStretch(1)
        self.trend_fit_section.add_layout(limits)
        self.trend_fit_result = QLabel("", self.trend_fit_section)  # the answer first
        self.trend_fit_result.setObjectName("analyzeTrendFitResult")
        self.trend_fit_result.setWordWrap(True)
        self.trend_fit_result.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.trend_fit_section.add_widget(self.trend_fit_result)
        self.trend_fit_note = QLabel("", self.trend_fit_section)  # what may mislead, and what to do
        self.trend_fit_note.setObjectName("analyzeTrendFitNote")
        self.trend_fit_note.setWordWrap(True)
        self.trend_fit_note.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.LinksAccessibleByMouse)
        self.trend_fit_note.setTextFormat(Qt.RichText)  # (the notes escaped; a link sets the t₀ the data give)
        self.trend_fit_note.hide()
        self.trend_fit_section.add_widget(self.trend_fit_note)
        layout.addWidget(self.trend_fit_section)


def _trend_spin(parent) -> QDoubleSpinBox:
    spin = QDoubleSpinBox(parent)
    spin.setRange(-1e12, 1e12)
    spin.setDecimals(4)
    spin.setKeyboardTracking(False)
    spin.setMinimumWidth(80)
    return spin


__all__ = ["SeriesFitView"]
