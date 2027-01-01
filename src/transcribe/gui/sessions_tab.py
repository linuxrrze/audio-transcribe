"""Sessions tab: browse past sessions, play back synced to the text, fix speakers, export."""

from __future__ import annotations

import copy
import threading
from pathlib import Path

from PySide6.QtCore import QObject, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QFont, QFontMetrics, QPainter, QPalette
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from transcribe import sessions
from transcribe.core import registry
from transcribe.core.config import Config
from transcribe.export.base import fmt_clock
from transcribe.gui.bridge import run_job
from transcribe.gui.dialogs import NameSpeakerDialog, TranscribeFileDialog
from transcribe.gui.live_tab import STAGES
from transcribe.gui.speaker_panel import SpeakerPanel
from transcribe.gui.transcript_view import TranscriptView
from transcribe.gui.widgets import heading, inset
from transcribe.i18n import _, ngettext
from transcribe.storage.transcript_model import Transcript

# Formats people usually have; "All files" covers the rest (the decoder is FFmpeg)
MEDIA = ("*.wav *.mp3 *.m4a *.aac *.flac *.ogg *.opus *.wma *.amr *.aiff "
         "*.mp4 *.m4v *.mov *.mkv *.webm *.avi *.3gp")


class _Progress(QObject):
    changed = Signal(str)
    fraction = Signal(float)  # below 0: unknown


class _Cancelled(Exception):
    pass


class _SessionDelegate(QStyledItemDelegate):
    """Two lines: the title, below it date, length and speakers, smaller and grey."""

    MARGIN = 8

    def _small(self, font: QFont) -> QFont:
        small = QFont(font)
        small.setPointSizeF(max(7.0, font.pointSizeF() * 0.88))
        return small

    def sizeHint(self, option, index) -> QSize:  # noqa: N802 - Qt API
        lines = (QFontMetrics(option.font).height()
                 + QFontMetrics(self._small(option.font)).height())
        return QSize(120, lines + 2 * self.MARGIN + 2)

    def paint(self, painter: QPainter, option, index) -> None:
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        title, _sep, details = str(index.data()).partition("\n")
        opt.text = ""  # the style draws the background only
        style = opt.widget.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)
        box = option.rect.adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        painter.save()
        for text, font, role in ((title, option.font, QPalette.ColorRole.Text),
                                 (details, self._small(option.font),
                                  QPalette.ColorRole.PlaceholderText)):
            metrics = QFontMetrics(font)
            painter.setFont(font)
            painter.setPen(option.palette.color(role))
            painter.drawText(box, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
                             metrics.elidedText(text, Qt.TextElideMode.ElideRight, box.width()))
            box.setTop(box.top() + metrics.height() + 2)
        painter.restore()


class SessionsTab(QWidget):
    status_message = Signal(str)

    def __init__(self, config: Config, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self.current: Path | None = None
        self.transcript: Transcript | None = None
        self.list = QListWidget()
        self.list.setItemDelegate(_SessionDelegate(self.list))
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.currentItemChanged.connect(self._selected)
        refresh = QPushButton(_("Refresh"))
        refresh.clicked.connect(self.reload)
        self.file_btn = QPushButton(_("Transcribe file…"))
        self.file_btn.setToolTip(_("Transcribe an audio or video file into a new session"))
        self.file_btn.clicked.connect(self._pick_file)
        self.file_bar = QProgressBar()
        self.file_bar.setTextVisible(False)
        self.file_bar.setFixedHeight(6)
        self.cancel_btn = QPushButton(_("Cancel"))
        self.cancel_btn.clicked.connect(self.cancel_file)
        self._cancel: threading.Event | None = None  # set while a file is transcribed
        self._folder = str(Path.home())  # where the file dialog starts
        self.view = TranscriptView()
        self.view.editable = True
        self.view.setToolTip(_("Right-click a line (or selected lines) to change the "
                               "speaker; double-click to edit the text."))
        self.view.assign_requested.connect(self._assign)
        self.view.edit_requested.connect(self._edit_text)
        self.panel = SpeakerPanel()
        self.panel.rename_requested.connect(self._rename)
        self.panel.merge_requested.connect(self._merge)
        self.panel.accept_requested.connect(self._accept)
        self.panel.decline_requested.connect(self._decline)

        self.player, self.audio_out = self._make_player()
        self.play_btn = QPushButton(_("Play"))
        self.play_btn.clicked.connect(self._toggle_play)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.sliderMoved.connect(lambda ms: self.player and self.player.setPosition(ms))
        self.time = QLabel("--:--:--")
        self.view.seek_requested.connect(self._seek)

        self.format = QComboBox()
        self.format.addItems(registry.available("transcribe.exporters"))
        self.format.setCurrentText("txt")
        export = QPushButton(_("Export…"))
        export.clicked.connect(self._export)
        self.refine_speakers = inset(QSpinBox())
        self.refine_speakers.setRange(0, 20)
        self.refine_speakers.setSpecialValueText(_("auto"))
        self.refine_btn = QPushButton(_("Refine"))
        self.refine_btn.setToolTip(_("Re-run speaker detection and transcription on the "
                                     "recording"))
        self.refine_btn.clicked.connect(self._refine)

        left = QVBoxLayout()
        left.addWidget(heading(_("Sessions")))
        left.addWidget(self.list, 1)
        left.addWidget(self.file_bar)
        left.addWidget(self.file_btn)
        left.addWidget(self.cancel_btn)
        left.addWidget(refresh)
        left_w = QWidget()
        left_w.setLayout(left)
        transport = QHBoxLayout()
        transport.addWidget(self.play_btn)
        transport.addWidget(self.slider, 1)
        transport.addWidget(self.time)
        # refine and export on rows of their own: in one row they set the window's
        # minimum width (more so in German)
        refine_row = QHBoxLayout()
        refine_row.addWidget(QLabel(_("Speakers:")))
        refine_row.addWidget(self.refine_speakers)
        refine_row.addWidget(self.refine_btn)
        refine_row.addStretch(1)
        export_row = QHBoxLayout()
        export_row.addWidget(self.format)
        export_row.addWidget(export)
        export_row.addStretch(1)
        center = QVBoxLayout()
        center.addWidget(self.view, 1)
        center.addLayout(transport)
        center.addLayout(refine_row)
        center.addLayout(export_row)
        center_w = QWidget()
        center_w.setLayout(center)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_w)
        splitter.addWidget(center_w)
        splitter.addWidget(self.panel)
        # all three grow and shrink with the window, the transcript most
        for index, stretch in enumerate((1, 3, 1)):
            splitter.setStretchFactor(index, stretch)
        for part in (left, center):
            part.setContentsMargins(0, 0, 0, 0)
        splitter.setHandleWidth(10)
        splitter.setSizes([270, 600, 230])  # date, length and speakers fit in the list
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 4)
        layout.addWidget(splitter)
        self._show_file_job(False)
        self.reload()

    # --- list ---------------------------------------------------------------------------
    def reload(self, select: Path | None = None) -> None:
        keep = select or self.current
        self.list.blockSignals(True)
        self.list.clear()
        for info in sessions.list_sessions(self.config.resolved_sessions_dir()):
            flags = (" ✓" if info.refined else "") + (" ●" if info.live else "")
            n_speakers = ngettext("{n} speaker", "{n} speakers", info.speakers).format(
                n=info.speakers)
            item = QListWidgetItem(f"{info.title}{flags}\n{info.created:%Y-%m-%d %H:%M}  "
                                   f"{fmt_clock(info.duration_s)}  {n_speakers}")
            item.setData(Qt.ItemDataRole.UserRole, str(info.path))
            item.setToolTip(item.text())  # the list may cut it
            self.list.addItem(item)
            if keep and info.path == keep:
                self.list.setCurrentItem(item)
        self.list.blockSignals(False)
        if keep:
            self.open(keep)

    def _selected(self, item: QListWidgetItem | None, _prev=None) -> None:
        if item is not None:
            self.open(Path(item.data(Qt.ItemDataRole.UserRole)))

    def open(self, path: Path, keep_position: bool = False) -> None:
        self.current = path
        self.transcript = sessions.load_numbered(path)
        self.view.set_transcript(self.transcript, keep_position)
        self.panel.set_speakers(self.transcript.speakers)
        audio = sessions.playback_audio(path)
        self.play_btn.setEnabled(audio is not None and self.player is not None)
        if self.player is not None:
            self.player.stop()
            self.player.setSource(QUrl.fromLocalFile(str(audio)) if audio else QUrl())

    # --- transcribe a file ---------------------------------------------------------------
    @property
    def transcribing(self) -> bool:
        return self._cancel is not None

    def _pick_file(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self, _("Transcribe file"), self._folder,
            _("Audio and video files ({patterns})").format(patterns=MEDIA) + ";;"
            + _("All files (*)"))
        if not path:
            return
        self._folder = str(Path(path).parent)
        dlg = TranscribeFileDialog(path, self)
        if dlg.exec():
            self.transcribe_file(Path(path), dlg.num_speakers())

    def transcribe_file(self, file: Path, num_speakers: int | None = None) -> None:
        if self.transcribing:
            return
        cancel = self._cancel = threading.Event()
        config = copy.deepcopy(self.config)  # the settings may change meanwhile
        shown = self.current
        progress = _Progress(self)
        progress.changed.connect(self._file_status)
        progress.fraction.connect(self._file_fraction)
        self._show_file_job(True)
        self._file_fraction(-1)
        self.status_message.emit(_("Loading models (first run downloads them)..."))

        def report(stage: str, frac: float) -> None:
            if cancel.is_set():
                raise _Cancelled
            if stage not in STAGES:
                return
            # speaker detection reports nothing while it looks for speech
            known = frac > 0 or stage == "transcribe"
            progress.fraction.emit(frac if known else -1)
            progress.changed.emit(f"{file.name}: {_(STAGES[stage])}"
                                  + (f" {frac:.0%}" if known else "…"))

        def work() -> Path | None:
            try:
                return sessions.transcribe_file(file, config, num_speakers, report)
            except _Cancelled:
                return None

        def done(path: Path | None) -> None:
            self._show_file_job(False)
            if path is None:
                self.status_message.emit(_("Transcription cancelled"))
                return
            self.status_message.emit(_("Transcribed {file}").format(file=file.name))
            # open it, unless the user went to another session meanwhile
            self.reload(path if self.current == shown else None)

        def failed(msg: str) -> None:
            self._show_file_job(False)
            self.status_message.emit("")
            QMessageBox.critical(self, _("Transcription failed"), msg)

        run_job(work, done, failed, self)

    def cancel_file(self) -> None:
        """Stops at the next progress report; nothing is stored."""
        if self._cancel is not None:
            self._cancel.set()
            self.cancel_btn.setEnabled(False)
            self.status_message.emit(_("Cancelling…"))

    def _show_file_job(self, running: bool) -> None:
        if not running:
            self._cancel = None
        self.file_btn.setVisible(not running)
        self.file_bar.setVisible(running)
        self.cancel_btn.setVisible(running)
        self.cancel_btn.setEnabled(running)
        self.refine_btn.setEnabled(not running)  # one big job at a time

    def _file_status(self, text: str) -> None:
        if self._cancel is not None and not self._cancel.is_set():
            self.status_message.emit(text)

    def _file_fraction(self, fraction: float) -> None:
        self.file_bar.setRange(0, 0 if fraction < 0 else 1000)
        self.file_bar.setValue(int(max(0.0, fraction) * 1000))

    # --- playback -----------------------------------------------------------------------
    def _make_player(self):
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
        except ImportError:
            return None, None
        player, out = QMediaPlayer(self), QAudioOutput(self)
        player.setAudioOutput(out)
        player.positionChanged.connect(self._position)
        player.durationChanged.connect(lambda ms: self.slider.setRange(0, ms))
        return player, out

    def _toggle_play(self) -> None:
        from PySide6.QtMultimedia import QMediaPlayer

        if self.player is None:
            return
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
            self.play_btn.setText(_("Play"))
        else:
            self.player.play()
            self.play_btn.setText(_("Pause"))

    def _seek(self, seconds: float) -> None:
        if self.player is not None:
            self.player.setPosition(int(seconds * 1000))
            if self.play_btn.text() == _("Play"):
                self._toggle_play()

    def _position(self, ms: int) -> None:
        self.slider.setValue(ms)
        self.time.setText(fmt_clock(ms / 1000))
        self.view.highlight_at(ms / 1000)

    # --- speakers -----------------------------------------------------------------------
    def _after_edit(self) -> None:
        if self.current:
            self.open(self.current, keep_position=True)

    def _assign(self, seg_ids: list[str], sid: str) -> None:
        if self.current is None:
            return
        name = None
        if not sid:
            name, ok = QInputDialog.getText(self, _("New speaker"),
                                            _("Name of the new speaker:"))
            if not ok or not name.strip():
                return
            name = name.strip()
        self._apply(lambda: sessions.assign_segments(self.current, seg_ids, sid, name,
                                                     self.config))

    def _edit_text(self, seg_id: str) -> None:
        if self.current is None:
            return
        text, ok = QInputDialog.getMultiLineText(
            self, _("Edit line"),
            _("Each line becomes a line of its own (split where the speaker changes);\n"
              "delete all text to remove the line."), self.view.segment_text(seg_id))
        if ok and text != self.view.segment_text(seg_id):
            self._apply(lambda: sessions.edit_text(self.current, seg_id, text, self.config))

    def _apply(self, edit) -> None:
        try:
            edit()
        except (KeyError, ValueError, RuntimeError) as e:
            QMessageBox.warning(self, _("Edit failed"), str(e))
            return
        self._after_edit()

    def _rename(self, sid: str) -> None:
        if self.current is None or self.transcript is None:
            return
        from transcribe.speakers.identity import EXEMPLARS, EXEMPLARS_ENC

        spk = self.transcript.speakers[sid]
        has_exemplars = any((self.current / n).exists() for n in (EXEMPLARS, EXEMPLARS_ENC))
        dlg = NameSpeakerDialog(spk.label, spk.suggestion, can_learn=has_exemplars,
                                store_allowed=self.config.speakers.store_voiceprints,
                                parent=self)
        if dlg.exec():
            name, enroll = dlg.result_values()
            self._name(sid, name, enroll, consent=enroll)

    def _accept(self, sid: str) -> None:
        if self.transcript and (name := self.transcript.speakers[sid].suggestion):
            self._name(sid, name, self.config.speakers.store_voiceprints, consent=False)

    def _name(self, sid: str, name: str, enroll: bool, consent: bool) -> None:
        from transcribe.speakers.identity import name_speaker

        session = self.current
        assert session is not None
        path = sessions.transcript_path(session)
        try:
            if enroll:
                added = name_speaker(session, path, sid, name, self.config, consent=consent)
                self.status_message.emit(ngettext(
                    "{name}: {n} voiceprint stored", "{name}: {n} voiceprints stored",
                    added).format(name=name, n=added))
            else:
                sessions.rename_speaker(session, sid, name)
        except (ValueError, PermissionError, FileNotFoundError, KeyError) as e:
            QMessageBox.warning(self, _("Voiceprint not stored"),
                                f"{e}\n\n" + _("The speaker is renamed without learning the "
                                                 "voice."))
            sessions.rename_speaker(session, sid, name)
        self._after_edit()

    def _decline(self, sid: str) -> None:
        if self.current:
            sessions.decline_suggestion(self.current, sid)
            self._after_edit()

    def _merge(self, keep: str, drop: str) -> None:
        if self.current:
            self._apply(lambda: sessions.merge_speakers(self.current, keep, drop, self.config))

    # --- export / refine ----------------------------------------------------------------
    def _export(self) -> None:
        if self.transcript is None or self.current is None:
            return
        exporter = registry.load("transcribe.exporters", self.format.currentText())()
        default = str(Path.home() / f"{self.current.name}.{exporter.extension}")
        path, _filter = QFileDialog.getSaveFileName(self, _("Export transcript"), default)
        if path:
            Path(path).write_text(exporter.render(self.transcript), encoding="utf-8")
            self.status_message.emit(_("Exported to {path}").format(path=path))

    def _refine(self) -> None:
        if self.current is None:
            return
        session, num = self.current, self.refine_speakers.value() or None
        progress = _Progress(self)
        progress.changed.connect(self.status_message.emit)
        self.refine_btn.setEnabled(False)
        self.file_btn.setEnabled(False)

        def work():
            return sessions.refine_session(
                session, self.config, num,
                lambda stage, frac: progress.changed.emit(
                    _("Refining: {stage} {percent}").format(
                        stage=_(STAGES[stage]) if stage in STAGES else stage,
                        percent=f"{frac:.0%}")))

        def done(_result):
            self.refine_btn.setEnabled(True)
            self.file_btn.setEnabled(True)
            self.status_message.emit(_("Refined"))
            self.reload(session)

        def failed(msg: str):
            self.refine_btn.setEnabled(True)
            self.file_btn.setEnabled(True)
            QMessageBox.critical(self, _("Refine failed"), msg)

        run_job(work, done, failed, self)
