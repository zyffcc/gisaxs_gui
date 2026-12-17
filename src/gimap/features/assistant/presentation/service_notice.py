"""Remember the user's first confirmation for each model service."""

import hashlib
import os
from dataclasses import dataclass

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QLabel, QMessageBox, QVBoxLayout

from src.gimap.app.presentation.i18n import tr, trf
from ..application.providers import provider, provider_url, service_name
from . import preferences

DATA_NOTE = (
    "AI analysis shares notes and standing instructions, file names and full paths, frame headers, "
    "geometry, settings and tool results such as curves and fits. The detector file stays local. "
    "A small q-map image requires separate approval."
)
CONNECTION = "Allow model listing and connection checks for {service}? This does not authorize analysis of your data."
ANALYSIS = "Allow analysis with {service}?"
IMAGES = "Allow analysis including small q-map images with {service}?"
REMEMBER = "GIMaP remembers this choice for this service. You can clear approvals in AI settings."


@dataclass(frozen=True)
class Destination:
    label: str
    address: str

    def approval(self, purpose: str) -> str:
        # Distinguish endpoints under the same host without storing path tokens in the permission list.
        target = self.label + "\n" + self.address
        return purpose + ":" + hashlib.sha256(target.encode()).hexdigest()


def provider_destination(key: str, url: str) -> Destination:
    preset = provider(key)
    return Destination(preset.name, provider_url(preset, url))


def claude_destination(*, code=False) -> Destination:
    address = os.environ.get("ANTHROPIC_BASE_URL", "").strip()
    if code:
        return Destination("Claude Code", address)
    return Destination("Anthropic", address or "https://api.anthropic.com")


class ServiceNotice(QDialog):
    def __init__(self, parent, service: str, purpose: str):
        super().__init__(parent)
        self.setWindowTitle(tr("Share data with the AI service?"))
        question = {"connection": CONNECTION, "analysis": ANALYSIS, "images": IMAGES}[purpose]
        lines = [trf(question, service=service)]
        if purpose != "connection":
            lines.append(tr(DATA_NOTE))
        lines.append(tr(REMEMBER))
        self.message = QLabel("\n\n".join(lines), self)
        self.message.setTextFormat(Qt.PlainText)
        self.message.setWordWrap(True)
        buttons = QDialogButtonBox(self)
        allow = buttons.addButton(tr("Allow requests"), QDialogButtonBox.AcceptRole)
        cancel = buttons.addButton(tr("Cancel"), QDialogButtonBox.RejectRole)
        allow.setAutoDefault(False)
        cancel.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.message)
        layout.addWidget(buttons)
        self.setMinimumWidth(400)


def save_approvals(settings, approvals):
    """Report whether a restart will see the change. A revocation always takes effect in memory."""
    if settings is None:
        return False
    settings.set(preferences.SECTION, "approved_services", approvals)
    if getattr(settings, "read_only", False):
        return False
    try:
        settings.save()
    except (OSError, ValueError, TypeError):
        return False
    return True


def allow_requests(parent, settings, target: Destination, *, purpose: str) -> bool:
    accepted = preferences.read(settings, "approved_services")
    key = target.approval(purpose)
    if not isinstance(accepted, list):
        accepted = []
    if key in accepted:
        return True
    label = service_name(target.label, target.address)
    if ServiceNotice(parent, label, purpose).exec_() != QDialog.Accepted:
        return False
    if not save_approvals(settings, [*accepted, key]):
        # A later unrelated save must not silently persist this one-time approval.
        if settings is not None:
            settings.set(preferences.SECTION, "approved_services", accepted)
        QMessageBox.warning(parent, tr("AI service approval"),
                            tr("Could not save your approval. It applies only to this request."))

    return True
