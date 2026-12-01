"""
Page 5: Model Information
Displays verified model specifications, checkpoint status, preprocessing,
class mapping, calibrated thresholds, and safe model switching.
"""

from typing import Any, Dict, Optional
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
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
        self._benchmark: Optional[Dict[str, Any]] = None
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

        # ISO/IEC 30107-3 Benchmark Evaluation & Model Comparison Card
        self.bench_card = QFrame()
        self.bench_card.setObjectName("Card")
        bl = QVBoxLayout(self.bench_card)
        bl.setContentsMargins(18, 16, 18, 16)
        bl.setSpacing(10)

        bench_title = QLabel("ISO/IEC 30107-3 Benchmark Evaluation & Model Comparison")
        bench_title.setStyleSheet("font-size: 16px; font-weight: 700;")
        bl.addWidget(bench_title)

        self.lbl_bench_subtitle = QLabel(
            "Verified evaluation results loaded from results/. Run evaluate/compare to populate."
        )
        self.lbl_bench_subtitle.setObjectName("MutedLabel")
        self.lbl_bench_subtitle.setWordWrap(True)
        bl.addWidget(self.lbl_bench_subtitle)

        self.bench_table = QTableWidget(0, 3)
        self.bench_table.setHorizontalHeaderLabels(
            ["Evaluation Metric", "ResNet34 Baseline (RGB)", "ResNet34 + LBP Texture Fusion"]
        )
        self.bench_table.verticalHeader().setVisible(False)
        self.bench_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.bench_table.setSelectionMode(QTableWidget.NoSelection)
        self.bench_table.setAlternatingRowColors(True)
        self.bench_table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.bench_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.bench_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.bench_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        bl.addWidget(self.bench_table)

        root.addWidget(self.bench_card)
        root.addStretch()

        scroll.setWidget(content)
        outer.addWidget(scroll)

    def update_state(
        self,
        specs: Dict[str, Any],
        active_model_type: Optional[str],
        is_loaded: bool,
        load_error: Optional[str],
        benchmark: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._specs = specs
        self._active_type = active_model_type
        self._is_loaded = is_loaded
        self._load_error = load_error
        if benchmark is not None:
            self._benchmark = benchmark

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
                    f"Live >= {1.0 - spec.thresholds['threshold_live']:.3f} "
                    f"(Spoof <= {spec.thresholds['threshold_live']:.3f}) | "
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

        self._populate_benchmark_table(self._benchmark)

    def _populate_benchmark_table(self, benchmark: Optional[Dict[str, Any]]) -> None:
        p = get_palette(self._theme)
        self.bench_table.setRowCount(0)

        if not benchmark or not benchmark.get("has_benchmark"):
            self.lbl_bench_subtitle.setText(
                "No benchmark files found yet in results/. Run `python main.py compare` to compute "
                "ISO/IEC 30107-3 test metrics."
            )
            self.bench_table.setRowCount(1)
            for col, txt in enumerate(["Benchmark Status", "Not evaluated yet", "Not evaluated yet"]):
                self.bench_table.setItem(0, col, QTableWidgetItem(txt))
            self.bench_table.setFixedHeight(74)
            return

        models = benchmark.get("models", {})
        base = models.get("baseline", {})
        fus = models.get("fusion", {})
        dataset_summary = benchmark.get("dataset_summary", "")
        test_n = fus.get("total_samples") or base.get("total_samples") or 0
        test_v = fus.get("total_videos") or base.get("total_videos") or 0
        sub_parts = [f"Dataset: {dataset_summary}"] if dataset_summary else []
        if test_n:
            sub_parts.append(f"Held-out Test: {test_n:,} frames" + (f" / {test_v} videos" if test_v else ""))
        self.lbl_bench_subtitle.setText(" | ".join(sub_parts))

        rows = [
            ("Frame Accuracy (Test Split)", "accuracy", "pct", True),
            ("Video-Level Accuracy", "video_accuracy", "pct", True),
            ("F1-Score", "f1_score", "pct", True),
            ("APCER (Spoof Accepted Rate)", "apcer", "pct", False),
            ("BPCER (Live Rejected Rate)", "bpcer", "pct", False),
            ("ACER ((APCER + BPCER) / 2)", "acer", "pct", False),
            ("Video-Level ACER", "video_acer", "pct", False),
            ("ROC-AUC", "auc", "float", True),
            ("EER (Test Split)", "eer", "pct", False),
            ("7-Scenario Real-World Accuracy", "realworld_accuracy_pct", "pct_raw", True),
        ]

        self.bench_table.setRowCount(len(rows))
        row_h = 32
        bold_font = QFont()
        bold_font.setBold(True)

        for r_idx, (label, key, fmt, higher_is_better) in enumerate(rows):
            self.bench_table.setRowHeight(r_idx, row_h)
            b_val = base.get(key)
            f_val = fus.get(key)

            def _fmt(v: Any) -> str:
                if v is None:
                    return "—"
                num = float(v)
                if fmt == "pct":
                    return f"{num * 100.0:.2f}%"
                if fmt == "pct_raw":
                    return f"{num:.2f}%"
                return f"{num:.4f}"

            lbl_item = QTableWidgetItem(label)
            b_item = QTableWidgetItem(_fmt(b_val))
            f_item = QTableWidgetItem(_fmt(f_val))
            b_item.setTextAlignment(Qt.AlignCenter)
            f_item.setTextAlignment(Qt.AlignCenter)

            if isinstance(b_val, (int, float)) and isinstance(f_val, (int, float)):
                f_wins = (f_val > b_val) if higher_is_better else (f_val < b_val)
                b_wins = (b_val > f_val) if higher_is_better else (b_val < f_val)
                if f_wins:
                    f_item.setFont(bold_font)
                    f_item.setForeground(QColor(p["live"]))
                elif b_wins:
                    b_item.setFont(bold_font)
                    b_item.setForeground(QColor(p["live"]))

            self.bench_table.setItem(r_idx, 0, lbl_item)
            self.bench_table.setItem(r_idx, 1, b_item)
            self.bench_table.setItem(r_idx, 2, f_item)

        header_h = max(38, self.bench_table.horizontalHeader().sizeHint().height())
        self.bench_table.setFixedHeight(header_h + len(rows) * row_h + 6)

    def set_theme(self, theme_name: str) -> None:
        self._theme = theme_name
        if self._specs:
            self.update_state(
                self._specs,
                self._active_type,
                self._is_loaded,
                self._load_error,
                self._benchmark,
            )
