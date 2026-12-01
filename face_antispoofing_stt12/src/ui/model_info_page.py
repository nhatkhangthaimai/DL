"""
Page 5: Model Information
Displays verified model specifications, checkpoint status, preprocessing,
class mapping, calibrated thresholds, and safe model switching.
"""

from typing import Any, Dict, Optional
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .theme import get_palette
from .widgets import StatusBadge, make_key_value_row, make_page_header


class ModelInfoPage(QWidget):
    """Technical inspection and safe switching page for Deep Learning models."""

    load_model_requested = Signal(str)
    refresh_specs_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._theme = "dark"
        self._specs: Dict[str, Any] = {}
        self._active_type: Optional[str] = None
        self._is_loaded: bool = False
        self._load_error: Optional[str] = None
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(16)

        hdr_row = QHBoxLayout()
        hdr_row.addWidget(
            make_page_header(
                "Model Information",
                "Inspect verified architectures, checkpoint integrity, preprocessing contracts, and switch active model.",
            )
        )
        hdr_row.addStretch()
        self.btn_refresh = QPushButton("Rescan Checkpoints")
        self.btn_refresh.clicked.connect(self.refresh_specs_requested.emit)
        hdr_row.addWidget(self.btn_refresh)
        root.addLayout(hdr_row)

        # Active Loading Status Card
        status_card = QFrame()
        status_card.setObjectName("Card")
        sl = QHBoxLayout(status_card)
        sl.setContentsMargins(16, 12, 16, 12)
        sl.setSpacing(12)
        self.badge_load = StatusBadge("NOT LOADED", "neutral")
        self.badge_load.setMinimumWidth(200)
        self.lbl_load_detail = QLabel("Inspecting checkpoints...")
        self.lbl_load_detail.setWordWrap(True)
        sl.addWidget(self.badge_load)
        sl.addWidget(self.lbl_load_detail, 1)
        root.addWidget(status_card)

        # Model Cards Container (side-by-side)
        self.cards_row = QHBoxLayout()
        self.cards_row.setSpacing(16)
        root.addLayout(self.cards_row)
        root.addStretch()

        scroll.setWidget(content)
        outer.addWidget(scroll)

    def update_state(
        self,
        specs: Dict[str, Any],
        active_model_type: Optional[str],
        is_loaded: bool,
        load_error: Optional[str],
    ) -> None:
        self._specs = specs
        self._active_type = active_model_type
        self._is_loaded = is_loaded
        self._load_error = load_error

        if is_loaded and active_model_type in specs:
            spec = specs[active_model_type]
            self.badge_load.set_status("MODEL LOADED", "live", self._theme)
            self.lbl_load_detail.setText(
                f"Active model: <b>{spec.display_name}</b> | Checkpoint: {spec.checkpoint_path.name} | "
                f"Architecture, preprocessing, and class mapping verified."
            )
        else:
            self.badge_load.set_status("LOAD FAILED / NOT LOADED", "danger", self._theme)
            self.lbl_load_detail.setText(load_error or "No valid checkpoint loaded. Inference is blocked.")

        # Clear existing model cards
        while self.cards_row.count():
            item = self.cards_row.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        p = get_palette(self._theme)
        for m_type, spec in specs.items():
            card = QFrame()
            card.setObjectName("Card")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(18, 16, 18, 16)
            cl.setSpacing(10)

            top = QHBoxLayout()
            title = QLabel(spec.display_name)
            title.setObjectName("SectionTitle")
            top.addWidget(title)
            top.addStretch()

            is_active = is_loaded and active_model_type == m_type
            if is_active:
                pill = StatusBadge("ACTIVE", "live", self._theme)
            elif spec.checkpoint_valid:
                pill = StatusBadge("AVAILABLE", "processing", self._theme)
            else:
                pill = StatusBadge("CHECKPOINT MISSING", "danger", self._theme)
            pill.setMinimumHeight(26)
            top.addWidget(pill)
            cl.addLayout(top)

            rows = [
                ("Architecture:", spec.architecture),
                ("Dataset:", spec.dataset),
                ("Checkpoint Path:", str(spec.checkpoint_path)),
                ("Checkpoint Status:", spec.status_message),
                ("Input Size / Stream:", spec.input_spec),
                ("Number of Classes:", str(spec.num_classes)),
                ("Class Mapping:", ", ".join(f"{k}: {v}" for k, v in spec.class_mapping.items())),
                (
                    "Calibrated Thresholds:",
                    f"Live <= {spec.thresholds['threshold_live']:.3f} | "
                    f"Spoof >= {spec.thresholds['threshold_spoof']:.3f} "
                    f"(Nominal: {spec.thresholds['threshold_nominal']:.2f})",
                ),
                ("Preprocessing:", spec.preprocessing_spec),
            ]
            if spec.checkpoint_meta:
                meta_txt = ", ".join(f"{k}={v}" for k, v in spec.checkpoint_meta.items())
                rows.append(("Checkpoint Metadata:", meta_txt))

            for label, val in rows:
                val_lbl = QLabel(val)
                val_lbl.setWordWrap(True)
                val_lbl.setStyleSheet(f"color: {p['text_primary']}; font-weight: 500;")
                cl.addLayout(make_key_value_row(label, val_lbl))

            cl.addStretch()

            btn = QPushButton(
                "Currently Active" if is_active else ("Activate Model" if spec.checkpoint_valid else "Checkpoint Unavailable")
            )
            btn.setObjectName("PrimaryButton" if spec.checkpoint_valid and not is_active else "")
            btn.setEnabled(spec.checkpoint_valid and not is_active)
            btn.clicked.connect(lambda _=False, mt=m_type: self.load_model_requested.emit(mt))
            cl.addWidget(btn)

            self.cards_row.addWidget(card, 1)

    def set_theme(self, theme_name: str) -> None:
        self._theme = theme_name
        if self._specs:
            self.update_state(self._specs, self._active_type, self._is_loaded, self._load_error)
