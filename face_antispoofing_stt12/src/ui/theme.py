"""
Modern AI Dashboard Theme (Dark & Light QSS)
Consistent typography, hover/active/disabled states, and semantic liveness colors.
"""

from typing import Dict


DARK_PALETTE: Dict[str, str] = {
    "bg_window": "#0b1120",
    "bg_sidebar": "#111827",
    "bg_card": "#162032",
    "bg_card_alt": "#1e293b",
    "bg_input": "#0f172a",
    "border": "#263348",
    "border_strong": "#384b68",
    "text_primary": "#f1f5f9",
    "text_secondary": "#94a3b8",
    "text_muted": "#64748b",
    "accent": "#3b82f6",
    "accent_hover": "#2563eb",
    "accent_pressed": "#1d4ed8",
    "live": "#10b981",
    "live_bg": "rgba(16, 185, 129, 0.16)",
    "spoof": "#ef4444",
    "spoof_bg": "rgba(239, 68, 68, 0.16)",
    "uncertain": "#f59e0b",
    "uncertain_bg": "rgba(245, 158, 11, 0.16)",
    "processing": "#38bdf8",
    "processing_bg": "rgba(56, 189, 248, 0.16)",
    "neutral": "#94a3b8",
    "neutral_bg": "rgba(148, 163, 184, 0.14)",
    "danger_btn": "#dc2626",
    "danger_hover": "#b91c1c",
    "success_btn": "#059669",
    "success_hover": "#047857",
}

LIGHT_PALETTE: Dict[str, str] = {
    "bg_window": "#f1f5f9",
    "bg_sidebar": "#ffffff",
    "bg_card": "#ffffff",
    "bg_card_alt": "#f8fafc",
    "bg_input": "#f8fafc",
    "border": "#e2e8f0",
    "border_strong": "#cbd5e1",
    "text_primary": "#0f172a",
    "text_secondary": "#475569",
    "text_muted": "#64748b",
    "accent": "#2563eb",
    "accent_hover": "#1d4ed8",
    "accent_pressed": "#1e40af",
    "live": "#059669",
    "live_bg": "rgba(5, 150, 105, 0.12)",
    "spoof": "#dc2626",
    "spoof_bg": "rgba(220, 38, 38, 0.12)",
    "uncertain": "#d97706",
    "uncertain_bg": "rgba(217, 119, 6, 0.14)",
    "processing": "#0284c7",
    "processing_bg": "rgba(2, 132, 199, 0.12)",
    "neutral": "#64748b",
    "neutral_bg": "rgba(100, 116, 139, 0.12)",
    "danger_btn": "#dc2626",
    "danger_hover": "#b91c1c",
    "success_btn": "#059669",
    "success_hover": "#047857",
}


def get_palette(theme_name: str) -> Dict[str, str]:
    return LIGHT_PALETTE if str(theme_name).lower() == "light" else DARK_PALETTE


def build_stylesheet(theme_name: str = "dark") -> str:
    p = get_palette(theme_name)
    return f"""
    QMainWindow, QWidget#CentralRoot {{
        background-color: {p['bg_window']};
        color: {p['text_primary']};
        font-family: "Segoe UI", "Inter", Arial, sans-serif;
        font-size: 13px;
    }}

    QWidget {{
        color: {p['text_primary']};
        font-family: "Segoe UI", "Inter", Arial, sans-serif;
    }}

    QScrollArea {{
        border: none;
        background-color: transparent;
    }}

    QScrollArea > QWidget > QWidget {{
        background-color: transparent;
    }}

    QFrame#Sidebar {{
        background-color: {p['bg_sidebar']};
        border-right: 1px solid {p['border']};
    }}

    QLabel#AppBrandTitle {{
        font-size: 15px;
        font-weight: 700;
        color: {p['text_primary']};
        letter-spacing: 0.5px;
    }}

    QLabel#AppBrandSubtitle {{
        font-size: 11px;
        color: {p['text_muted']};
    }}

    QLabel#PageTitle {{
        font-size: 22px;
        font-weight: 700;
        color: {p['text_primary']};
    }}

    QLabel#PageSubtitle {{
        font-size: 13px;
        color: {p['text_secondary']};
    }}

    QLabel#SectionTitle {{
        font-size: 15px;
        font-weight: 600;
        color: {p['text_primary']};
    }}

    QLabel#MutedLabel {{
        font-size: 12px;
        color: {p['text_secondary']};
    }}

    QFrame#Card, QFrame#StatCard {{
        background-color: {p['bg_card']};
        border: 1px solid {p['border']};
        border-radius: 12px;
    }}

    QFrame#SubCard {{
        background-color: {p['bg_card_alt']};
        border: 1px solid {p['border']};
        border-radius: 10px;
    }}

    QFrame#DisclaimerBanner {{
        background-color: {p['uncertain_bg']};
        border: 1px solid {p['uncertain']};
        border-radius: 10px;
    }}

    QPushButton#NavButton {{
        text-align: left;
        padding: 10px 14px;
        border-radius: 8px;
        border: 1px solid transparent;
        background-color: transparent;
        color: {p['text_secondary']};
        font-size: 13px;
        font-weight: 600;
    }}

    QPushButton#NavButton:hover {{
        background-color: {p['bg_card_alt']};
        color: {p['text_primary']};
    }}

    QPushButton#NavButton:checked {{
        background-color: {p['accent']};
        color: #ffffff;
    }}

    QPushButton {{
        background-color: {p['bg_card_alt']};
        color: {p['text_primary']};
        border: 1px solid {p['border_strong']};
        border-radius: 8px;
        padding: 8px 14px;
        font-weight: 600;
    }}

    QPushButton:hover {{
        border-color: {p['accent']};
        background-color: {p['bg_card']};
    }}

    QPushButton:pressed {{
        background-color: {p['border']};
    }}

    QPushButton:disabled {{
        color: {p['text_muted']};
        border-color: {p['border']};
        background-color: {p['bg_input']};
    }}

    QPushButton#PrimaryButton {{
        background-color: {p['accent']};
        color: #ffffff;
        border: 1px solid {p['accent']};
    }}

    QPushButton#PrimaryButton:hover {{
        background-color: {p['accent_hover']};
        border-color: {p['accent_hover']};
    }}

    QPushButton#PrimaryButton:pressed {{
        background-color: {p['accent_pressed']};
    }}

    QPushButton#PrimaryButton:disabled {{
        background-color: {p['border']};
        border-color: {p['border']};
        color: {p['text_muted']};
    }}

    QPushButton#SuccessButton {{
        background-color: {p['success_btn']};
        color: #ffffff;
        border: 1px solid {p['success_btn']};
    }}

    QPushButton#SuccessButton:hover {{
        background-color: {p['success_hover']};
    }}

    QPushButton#SuccessButton:disabled {{
        background-color: {p['border']};
        border-color: {p['border']};
        color: {p['text_muted']};
    }}

    QPushButton#DangerButton {{
        background-color: {p['danger_btn']};
        color: #ffffff;
        border: 1px solid {p['danger_btn']};
    }}

    QPushButton#DangerButton:hover {{
        background-color: {p['danger_hover']};
    }}

    QPushButton#DangerButton:disabled {{
        background-color: {p['border']};
        border-color: {p['border']};
        color: {p['text_muted']};
    }}

    QComboBox, QLineEdit, QSpinBox, QDateEdit {{
        background-color: {p['bg_input']};
        color: {p['text_primary']};
        border: 1px solid {p['border_strong']};
        border-radius: 8px;
        padding: 6px 10px;
        min-height: 22px;
    }}

    QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDateEdit:focus {{
        border-color: {p['accent']};
    }}

    QComboBox:disabled, QLineEdit:disabled, QSpinBox:disabled {{
        color: {p['text_muted']};
        border-color: {p['border']};
    }}

    QComboBox QAbstractItemView {{
        background-color: {p['bg_card']};
        color: {p['text_primary']};
        border: 1px solid {p['border_strong']};
        selection-background-color: {p['accent']};
        selection-color: #ffffff;
    }}

    QProgressBar {{
        background-color: {p['bg_input']};
        border: 1px solid {p['border']};
        border-radius: 6px;
        text-align: center;
        color: {p['text_primary']};
        font-size: 11px;
        font-weight: 600;
        min-height: 16px;
    }}

    QProgressBar#LiveBar::chunk {{
        background-color: {p['live']};
        border-radius: 5px;
    }}

    QProgressBar#SpoofBar::chunk {{
        background-color: {p['spoof']};
        border-radius: 5px;
    }}

    QProgressBar#StabilityBar::chunk {{
        background-color: {p['accent']};
        border-radius: 5px;
    }}

    QTableWidget {{
        background-color: {p['bg_card']};
        alternate-background-color: {p['bg_card_alt']};
        border: 1px solid {p['border']};
        border-radius: 10px;
        gridline-color: {p['border']};
        selection-background-color: {p['accent']};
        selection-color: #ffffff;
    }}

    QHeaderView::section {{
        background-color: {p['bg_card_alt']};
        color: {p['text_secondary']};
        border: none;
        border-bottom: 1px solid {p['border']};
        padding: 8px 10px;
        font-weight: 600;
        font-size: 12px;
    }}

    QStatusBar {{
        background-color: {p['bg_sidebar']};
        border-top: 1px solid {p['border']};
        color: {p['text_secondary']};
    }}

    QLabel#CameraViewport {{
        background-color: #050811;
        border: 1px solid {p['border_strong']};
        border-radius: 12px;
        color: #94a3b8;
        font-size: 14px;
    }}
    """
