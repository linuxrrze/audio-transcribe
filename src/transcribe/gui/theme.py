"""Look of the desktop app: one style sheet for all platforms, light or dark as the system.

Qt's Fusion style draws the widgets; the palette and style sheet here add colours, spacing
and rounded corners. Widgets opt into special looks with a dynamic property (``role``):
"primary" and "stop" buttons, "card" frames, "heading" and "muted" labels.
"""

from __future__ import annotations

import atexit
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPalette, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QWidget


@dataclass(frozen=True)
class Colors:
    window: str  # behind everything
    surface: str  # cards, lists, text, fields
    hover: str
    border: str
    text: str
    muted: str  # secondary text (still readable: contrast >= 4.5 on surface and window)
    disabled: str
    accent: str
    accent_hover: str
    on_accent: str
    selection: str  # selected rows
    danger: str
    danger_hover: str


LIGHT = Colors(window="#f3f5f6", surface="#ffffff", hover="#e9edee", border="#d5dcde",
               text="#1b2326", muted="#5b686d", disabled="#a3adb0", accent="#0f766e",
               accent_hover="#0c5f59", on_accent="#ffffff", selection="#d5ebe8",
               danger="#c0302b", danger_hover="#9f2521")
DARK = Colors(window="#171b1d", surface="#1f2527", hover="#2a3235", border="#364044",
              text="#e4eaeb", muted="#9aa7ab", disabled="#5d696d", accent="#3cb8ab",
              accent_hover="#5fcabf", on_accent="#0c1f1d", selection="#1f4a46",
              danger="#ef6f68", danger_hover="#f58f89")


def is_dark() -> bool:
    return QApplication.palette().color(QPalette.ColorRole.Base).lightness() < 128


def colors() -> Colors:
    return DARK if is_dark() else LIGHT


def set_role(widget: QWidget, role: str) -> None:
    """Give ``widget`` a special look (see module docstring), also after it was shown."""
    if widget.property("role") != role:
        widget.setProperty("role", role)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


def apply(app: QCoreApplication) -> None:
    """Style the application and follow the system when it switches light/dark."""
    assert isinstance(app, QApplication)
    app.setStyle("Fusion")
    _restyle(app)
    app.styleHints().colorSchemeChanged.connect(lambda _scheme: _restyle(app))


def _restyle(app: QApplication, dark: bool | None = None) -> None:
    if dark is None:
        dark = app.styleHints().colorScheme() == Qt.ColorScheme.Dark
    c = DARK if dark else LIGHT
    app.setPalette(palette(c))
    app.setStyleSheet(style_sheet(c, _icons(c, "dark" if dark else "light")))


def palette(c: Colors) -> QPalette:
    p = QPalette()
    role = QPalette.ColorRole
    for r, color in ((role.Window, c.window), (role.WindowText, c.text), (role.Base, c.surface),
                     (role.AlternateBase, c.window), (role.Text, c.text),
                     (role.Button, c.surface), (role.ButtonText, c.text),
                     (role.ToolTipBase, c.surface), (role.ToolTipText, c.text),
                     (role.PlaceholderText, c.muted), (role.Link, c.accent),
                     (role.LinkVisited, c.accent), (role.Highlight, c.accent),
                     (role.HighlightedText, c.on_accent), (role.Accent, c.accent),
                     (role.Light, c.surface), (role.Midlight, c.hover), (role.Mid, c.border),
                     (role.Dark, c.muted), (role.Shadow, c.border)):
        p.setColor(r, QColor(color))
    for r in (role.WindowText, role.Text, role.ButtonText):
        p.setColor(QPalette.ColorGroup.Disabled, r, QColor(c.disabled))
    p.setColor(QPalette.ColorGroup.Disabled, role.Highlight, QColor(c.border))
    return p


_icon_dir: Path | None = None


def _icons(c: Colors, name: str) -> dict[str, str]:
    """Arrows for combo and spin boxes and the tick for check boxes: a style sheet that
    gives these a border must also bring their images. Drawn here to match the colours."""
    global _icon_dir
    if _icon_dir is None:
        _icon_dir = Path(tempfile.mkdtemp(prefix="transcribe-icons-"))
        atexit.register(shutil.rmtree, _icon_dir, ignore_errors=True)
    out = {}
    arrow = (("", c.muted), ("-off", c.disabled))
    for shape, points, states in (
            ("down", ((3, 4.5), (6, 7.5), (9, 4.5)), arrow),
            ("up", ((3, 7.5), (6, 4.5), (9, 7.5)), arrow),
            ("check", ((2.5, 6.5), (5, 9), (9.5, 3.5)), (("", c.on_accent),))):
        for state, color in states:
            path = _icon_dir / f"{shape}{state}-{name}.png"
            out[shape + state] = path.as_posix()
            for scale in (1, 2, 3):  # Qt picks NAME@2x.png on high-resolution screens
                pix = QPixmap(12 * scale, 12 * scale)
                pix.fill(Qt.GlobalColor.transparent)
                painter = QPainter(pix)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                painter.scale(scale, scale)
                painter.setPen(QPen(QColor(color), 1.5, Qt.PenStyle.SolidLine,
                                    Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                painter.drawPolyline([QPointF(x, y) for x, y in points])
                painter.end()
                suffix = f"@{scale}x" if scale > 1 else ""
                pix.save(str(path.with_stem(path.stem + suffix)))
    return out


def style_sheet(c: Colors, icons: dict[str, str]) -> str:
    return f"""
QToolTip {{ background: {c.surface}; color: {c.text}; border: 1px solid {c.border};
    padding: 4px; }}

QMenuBar {{ background: {c.window}; padding: 2px 6px; }}
QMenuBar::item {{ padding: 4px 9px; border-radius: 5px; background: transparent; }}
QMenuBar::item:selected {{ background: {c.hover}; }}
QMenu {{ background: {c.surface}; border: 1px solid {c.border}; padding: 4px; }}
QMenu::item {{ padding: 6px 22px 6px 12px; border-radius: 4px; }}
QMenu::item:checked {{ font-weight: bold; }}
QMenu::item:selected {{ background: {c.selection}; color: {c.text}; }}
QMenu::item:disabled {{ color: {c.disabled}; background: transparent; }}
QMenu::separator {{ height: 1px; background: {c.border}; margin: 4px 6px; }}
QStatusBar {{ color: {c.muted}; }}
QStatusBar::item {{ border: none; }}

QTabWidget::pane {{ border: none; border-top: 1px solid {c.border}; }}
QTabWidget::tab-bar {{ left: 8px; }}
QTabBar {{ qproperty-drawBase: 0; }}
QTabBar::tab {{ background: transparent; color: {c.muted}; padding: 8px 14px;
    border: none; border-bottom: 2px solid transparent; }}
QTabBar::tab:hover {{ color: {c.text}; }}
QTabBar::tab:selected {{ color: {c.accent}; border-bottom-color: {c.accent}; }}
QTabBar::tab:focus {{ color: {c.text}; }}

QPushButton {{ background: {c.surface}; border: 1px solid {c.border}; border-radius: 6px;
    padding: 6px 12px; }}
QPushButton:hover {{ background: {c.hover}; }}
QPushButton:pressed {{ background: {c.border}; }}
QPushButton:focus {{ border-color: {c.accent}; }}
QPushButton:disabled {{ color: {c.disabled}; background: transparent; }}
QPushButton[role="primary"], QPushButton[role="stop"] {{ font-weight: bold;
    padding: 6px 22px; }}
QPushButton[role="primary"] {{ background: {c.accent}; border-color: {c.accent};
    color: {c.on_accent}; }}
QPushButton[role="primary"]:hover {{ background: {c.accent_hover}; }}
QPushButton[role="primary"]:focus {{ border-color: {c.text}; }}
QPushButton[role="stop"] {{ background: {c.danger}; border-color: {c.danger};
    color: {c.on_accent}; }}
QPushButton[role="stop"]:hover {{ background: {c.danger_hover}; }}
QPushButton[role="stop"]:focus {{ border-color: {c.text}; }}
QPushButton[role="primary"]:disabled, QPushButton[role="stop"]:disabled {{
    background: {c.border}; border-color: {c.border}; color: {c.muted}; }}

QComboBox, QLineEdit, QAbstractSpinBox {{ background: {c.surface}; min-height: 18px;
    border: 1px solid {c.border}; border-radius: 6px; padding: 5px 8px;
    selection-background-color: {c.accent}; selection-color: {c.on_accent}; }}
QComboBox:hover, QLineEdit:hover, QAbstractSpinBox:hover {{ border-color: {c.muted}; }}
QComboBox:focus, QLineEdit:focus, QAbstractSpinBox:focus {{ border-color: {c.accent}; }}
QComboBox:disabled, QLineEdit:disabled, QAbstractSpinBox:disabled {{
    background: transparent; color: {c.disabled}; border-color: {c.border}; }}
QLineEdit[frame="false"] {{ border: none; background: transparent; padding: 0; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox::down-arrow {{ image: url("{icons["down"]}"); width: 12px; height: 12px; }}
QComboBox::down-arrow:disabled {{ image: url("{icons["down-off"]}"); }}
QComboBox QAbstractItemView {{ background: {c.surface}; border: 1px solid {c.border};
    border-radius: 0; padding: 2px; selection-background-color: {c.selection};
    selection-color: {c.text}; }}
QAbstractSpinBox {{ padding-right: 24px; }}
QAbstractSpinBox QLineEdit, QComboBox QLineEdit {{ border: none; border-radius: 0;
    background: transparent; min-height: 0; padding: 0; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ border: none;
    background: transparent; width: 22px; }}
QAbstractSpinBox::up-button {{ subcontrol-position: top right; }}
QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; }}
QAbstractSpinBox::up-arrow {{ image: url("{icons["up"]}"); width: 12px; height: 12px; }}
QAbstractSpinBox::down-arrow {{ image: url("{icons["down"]}"); width: 12px; height: 12px; }}
QAbstractSpinBox::up-arrow:disabled, QAbstractSpinBox::up-arrow:off {{
    image: url("{icons["up-off"]}"); }}
QAbstractSpinBox::down-arrow:disabled, QAbstractSpinBox::down-arrow:off {{
    image: url("{icons["down-off"]}"); }}

QCheckBox, QRadioButton {{ spacing: 8px; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 14px; height: 14px;
    border: 1px solid {c.muted}; background: {c.surface}; }}
QCheckBox::indicator {{ border-radius: 4px; }}
QRadioButton::indicator {{ border-radius: 8px; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover,
QCheckBox:focus::indicator, QRadioButton:focus::indicator {{ border-color: {c.accent}; }}
QCheckBox::indicator:checked {{ background: {c.accent}; border-color: {c.accent};
    image: url("{icons["check"]}"); }}
QRadioButton::indicator:checked {{ width: 6px; height: 6px; border: 5px solid {c.accent}; }}
QCheckBox:focus::indicator:checked, QRadioButton:focus::indicator:checked {{
    border-color: {c.text}; }}
QCheckBox:disabled, QRadioButton:disabled {{ color: {c.disabled}; }}
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{
    border-color: {c.disabled}; }}
QCheckBox::indicator:checked:disabled {{ background: {c.disabled}; }}

QListWidget, QTableWidget, QTextEdit, QPlainTextEdit {{ background: {c.surface};
    border: 1px solid {c.border}; border-radius: 8px; }}
QListWidget {{ padding: 4px; outline: none; }}
QListWidget::item {{ padding: 6px 8px; border-radius: 6px; color: {c.text}; }}
QListWidget::item:hover {{ background: {c.hover}; }}
QListWidget::item:selected {{ background: {c.selection}; color: {c.text}; }}
QListWidget:focus, QTextEdit:focus, QPlainTextEdit:focus, QTableWidget:focus {{
    border-color: {c.accent}; }}
QTableWidget {{ gridline-color: {c.border}; selection-background-color: {c.selection};
    selection-color: {c.text}; }}
QHeaderView::section {{ background: {c.surface}; color: {c.muted}; border: none;
    border-bottom: 1px solid {c.border}; padding: 6px 8px; }}

QFrame[role="card"] {{ background: {c.surface}; border: 1px solid {c.border};
    border-radius: 8px; }}
QLabel[role="heading"] {{ font-weight: bold; }}
QLabel[role="muted"] {{ color: {c.muted}; }}
QScrollArea {{ border: none; }}

QSplitter::handle {{ background: transparent; }}
QSplitter::handle:hover {{ background: {c.border}; }}
QSlider::groove:horizontal {{ height: 4px; border-radius: 2px; background: {c.border}; }}
QSlider::sub-page:horizontal {{ border-radius: 2px; background: {c.accent}; }}
QSlider::handle:horizontal {{ width: 14px; height: 14px; margin: -5px 0; border-radius: 7px;
    background: {c.accent}; }}
QSlider::handle:horizontal:hover {{ background: {c.accent_hover}; }}
QSlider::sub-page:horizontal:disabled, QSlider::handle:horizontal:disabled {{
    background: {c.disabled}; }}
QProgressBar {{ border: none; border-radius: 4px; background: {c.border}; color: {c.text};
    text-align: center; }}
QProgressBar::chunk {{ border-radius: 4px; background: {c.accent}; }}

QScrollBar {{ background: transparent; border: none; }}
QScrollBar:vertical {{ width: 12px; }}
QScrollBar:horizontal {{ height: 12px; }}
QScrollBar::handle {{ background: {c.disabled}; border-radius: 4px; margin: 2px; }}
QScrollBar::handle:hover {{ background: {c.muted}; }}
QScrollBar::handle:vertical {{ min-height: 28px; }}
QScrollBar::handle:horizontal {{ min-width: 28px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
"""
