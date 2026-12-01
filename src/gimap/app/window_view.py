"""Application shell View composition for feature-owned pages."""

from PyQt5 import QtCore

from src.gimap.app.presentation.views import MainWindowView
from src.gimap.features.fitting.presentation import build_fitting_controls


class ApplicationWindowView(MainWindowView):
    """Install the feature-owned Fitting controls into their shell host."""

    def setupUi(self, MainWindow):
        super().setupUi(MainWindow)
        self._remove_legacy_feature_host("gisaxsFittingPageHost")
        build_fitting_controls(self)
        self._move_page(self.gisaxsFittingPage, 1)
        self.mainWindowWidget.setCurrentIndex(1)
        QtCore.QMetaObject.connectSlotsByName(MainWindow)

    def _remove_legacy_feature_host(self, attribute_name: str) -> None:
        host = getattr(self, attribute_name)
        self.mainWindowWidget.removeWidget(host)
        host.setParent(None)
        host.deleteLater()
        delattr(self, attribute_name)

    def _move_page(self, page, index: int) -> None:
        self.mainWindowWidget.removeWidget(page)
        self.mainWindowWidget.insertWidget(index, page)


__all__ = ["ApplicationWindowView"]
