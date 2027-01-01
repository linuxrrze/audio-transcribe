"""Dialogs: naming a speaker (with consent), options for transcribing a file.

Settings: ``settings_dialog``; stored voiceprints: ``voiceprints_dialog``; first-run setup
and model download: ``setup_wizard``.
"""

from __future__ import annotations

import html

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
)

from transcribe.gui import theme
from transcribe.gui.widgets import inset, path_text
from transcribe.i18n import _, display_label


class TranscribeFileDialog(QDialog):
    """How to transcribe the chosen file: the number of speakers, if known."""

    def __init__(self, file_name: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(_("Transcribe file"))
        self.speakers = inset(QSpinBox())
        self.speakers.setRange(0, 20)
        self.speakers.setSpecialValueText(_("auto"))
        self.speakers.setMinimumWidth(130)
        info = QLabel(_("If you know how many people speak, enter the number: it gives the "
                        "most reliable speaker labels. Model and languages are taken from the "
                        "settings."))
        info.setWordWrap(True)
        info.setMinimumWidth(400)
        theme.set_role(info, "muted")
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.start_btn = buttons.addButton(_("Transcribe"),
                                           QDialogButtonBox.ButtonRole.AcceptRole)
        self.start_btn.setDefault(True)
        theme.set_role(self.start_btn, "primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        row = QHBoxLayout()
        row.addWidget(QLabel(_("Speakers:")))
        row.addWidget(self.speakers)
        row.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.addWidget(path_text(file_name))
        layout.addLayout(row)
        layout.addWidget(info)
        layout.addWidget(buttons)

    def num_speakers(self) -> int | None:
        return self.speakers.value() or None


class NameSpeakerDialog(QDialog):
    """Name + optional voiceprint enrollment, which requires explicit consent."""

    def __init__(self, current: str, suggestion: str | None = None, can_learn: bool = True,
                 store_allowed: bool = True, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(_("Name speaker"))
        self.name = QLineEdit(suggestion or ("" if current.startswith("Speaker ") else current))
        self.name.setPlaceholderText(_("Name"))
        self.learn = QCheckBox(_("Remember this voice for future sessions"))
        self.consent = QCheckBox(_("The person agreed to storing their voiceprint"))
        self.learn.setEnabled(can_learn and store_allowed)
        self.learn.setChecked(can_learn and store_allowed)
        self.learn.toggled.connect(self._update)
        self.consent.toggled.connect(self._update)
        info = QLabel(_("Voiceprints are biometric data. They stay on this computer and "
                        "can be deleted at any time (File → Voiceprints)."))
        info.setWordWrap(True)
        if not store_allowed:
            info.setText(_("Voiceprint storage is disabled in the settings."))
        info.setStyleSheet("color: palette(placeholder-text);")
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                        | QDialogButtonBox.StandardButton.Cancel)
        theme.set_role(self.buttons.button(QDialogButtonBox.StandardButton.Ok), "primary")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        who = _("Who is {speaker}?").format(speaker=display_label(current))
        heading = QLabel(f"<b>{html.escape(who)}</b>")
        name_row = QFormLayout()
        name_row.addRow(_("Name:"), self.name)
        # A vertical layout, not a form: word-wrapped labels in a QFormLayout get too little
        # height on some platforms and overlap the checkbox above them.
        layout = QVBoxLayout(self)
        layout.setSizeConstraint(QVBoxLayout.SizeConstraint.SetMinimumSize)
        layout.addWidget(heading)
        layout.addLayout(name_row)
        layout.addWidget(self.learn)
        layout.addWidget(self.consent)
        layout.addSpacing(6)
        layout.addWidget(info)
        layout.addSpacing(6)
        layout.addWidget(self.buttons)
        info.setMinimumWidth(440)  # room for the title and the consent text
        self.name.textChanged.connect(self._update)
        self._update()

    def _update(self, *_args) -> None:
        self.consent.setEnabled(self.learn.isChecked())
        ok = bool(self.name.text().strip()) and (not self.learn.isChecked()
                                                 or self.consent.isChecked())
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(ok)

    def result_values(self) -> tuple[str, bool]:
        """(name, enroll) - enroll implies consent was given."""
        return self.name.text().strip(), self.learn.isChecked() and self.consent.isChecked()

