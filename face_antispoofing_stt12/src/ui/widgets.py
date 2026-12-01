"""
Reusable Custom Widgets for the Face Anti-Spoofing Desktop Application.
"""

from typing import Optional
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from .theme import get_palette


class StatCard(QFrame):
    """Dashboard / Analytics metric card with title, prominent value, and subtitle."""

    def __init__(self, title: str, value: str = "0", subtitle: str = "", accent_color: Optional[str] = None, parent=None):
        super().__init__(parent)
        self.setObjectName("StatCard")
        self.setMinimumHeight(104)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(6)

        self.title_label = QLabel(title)
        self.title_label.setObjectName("MutedLabel")

        self.value_label = QLabel(value)
        self.value_label.setStyleSheet(
            f"font-size: 24px; font-weight: 700; color: {accent_color};"
            if accent_color
            else "font-size: 24px; font-weight: 700;"
        )

        self.subtitle_label = QLabel(subtitle)
        self.subtitle_label.setObjectName("MutedLabel")
        self.subtitle_label.setWordWrap(True)

        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)
        layout.addWidget(self.subtitle_label)
        layout.addStretch()

    def set_data(self, value: str, subtitle: Optional[str] = None, accent_color: Optional[str] = None) -> None:
        self.value_label.setText(value)
        if accent_color:
            self.value_label.setStyleSheet(f"font-size: 24px; font-weight: 700; color: {accent_color};")
        if subtitle is not None:
            self.subtitle_label.setText(subtitle)


class StatusBadge(QLabel):
    """Semantic status badge pill supporting LIVE, SPOOF, UNCERTAIN, PROCESSING, NO FACE."""

    def __init__(self, text: str = "NO FACE", level: str = "neutral", theme_name: str = "dark", parent=None):
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(34)
        self.set_status(text, level, theme_name)

    def set_status(self, text: str, level: str = "neutral", theme_name: str = "dark") -> None:
        p = get_palette(theme_name)
        mapping = {
            "live": (p["live"], p["live_bg"]),
            "success": (p["live"], p["live_bg"]),
            "spoof": (p["spoof"], p["spoof_bg"]),
            "danger": (p["spoof"], p["spoof_bg"]),
            "uncertain": (p["uncertain"], p["uncertain_bg"]),
            "warning": (p["uncertain"], p["uncertain_bg"]),
            "processing": (p["processing"], p["processing_bg"]),
            "neutral": (p["neutral"], p["neutral_bg"]),
        }
        fg, bg = mapping.get(level, (p["neutral"], p["neutral_bg"]))
        self.setText(text)
        self.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border: 1px solid {fg}; "
            "border-radius: 8px; padding: 6px 12px; font-weight: 700; font-size: 13px;"
        )


class CameraViewport(QLabel):
    """Responsive video display widget that keeps aspect ratio without expanding the window."""

    def __init__(self, placeholder: str = "Camera is stopped.\nClick 'Start Camera' to begin real-time detection.", parent=None):
        super().__init__(placeholder, parent)
        self.setObjectName("CameraViewport")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(520, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._last_pixmap: Optional[QPixmap] = None
        self._placeholder = placeholder

    def set_frame(self, qimage: QImage) -> None:
        self._last_pixmap = QPixmap.fromImage(qimage)
        self._render_pixmap()

    def clear_frame(self, message: Optional[str] = None) -> None:
        self._last_pixmap = None
        self.setPixmap(QPixmap())
        self.setText(message or self._placeholder)

    def _render_pixmap(self) -> None:
        if self._last_pixmap is None or self._last_pixmap.isNull():
            return
        scaled = self._last_pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._last_pixmap is not None:
            self._render_pixmap()


class MplChartCanvas(FigureCanvasQTAgg):
    """Embedded Matplotlib canvas styled to match the active Dark/Light theme."""

    def __init__(self, width: float = 5.5, height: float = 3.4, dpi: int = 100, parent=None):
        self.figure = Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.figure)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def apply_theme(self, theme_name: str = "dark") -> dict:
        p = get_palette(theme_name)
        self.figure.patch.set_facecolor(p["bg_card"])
        return p


def make_page_header(title: str, subtitle: str) -> QFrame:
    """Helper creating a uniform header block for each page."""
    frame = QFrame()
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(0, 0, 0, 4)
    layout.setSpacing(2)

    lbl_title = QLabel(title)
    lbl_title.setObjectName("PageTitle")
    lbl_sub = QLabel(subtitle)
    lbl_sub.setObjectName("PageSubtitle")
    lbl_sub.setWordWrap(True)

    layout.addWidget(lbl_title)
    layout.addWidget(lbl_sub)
    return frame


def make_key_value_row(label: str, value_widget: QLabel) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(10)
    lbl = QLabel(label)
    lbl.setObjectName("MutedLabel")
    value_widget.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    row.addWidget(lbl)
    row.addStretch()
    row.addWidget(value_widget)
    return row
