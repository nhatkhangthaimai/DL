"""
Page 3: Authentication History
SQLite-backed audit table with sorting, date search, LIVE/SPOOF/UNCERTAIN filters,
record detail inspection, CSV export, and confirmed clearing.
"""

import json
from typing import Any, Dict, List
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .widgets import make_page_header


class RecordDetailDialog(QDialog):
    """Modal inspector showing full metadata of a single SQLite record."""

    def __init__(self, record: Dict[str, Any], parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Authentication Record #{record.get('id', '')}")
        self.resize(520, 420)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        summary = QLabel(
            f"<b>ID:</b> {record.get('id')}<br>"
            f"<b>Timestamp:</b> {record.get('timestamp')}<br>"
            f"<b>Predicted Result:</b> {record.get('predicted_result')}<br>"
            f"<b>Confidence (Model Output):</b> {float(record.get('confidence', 0.0))*100:.2f}%<br>"
            f"<b>Smoothed Live / Spoof Prob:</b> {float(record.get('live_prob', 0.0))*100:.2f}% / "
            f"{float(record.get('spoof_prob', 0.0))*100:.2f}%<br>"
            f"<b>Model:</b> {record.get('model_name')} ({record.get('checkpoint_name')})<br>"
            f"<b>Authentication Status:</b> {record.get('authentication_status')}<br>"
            f"<b>Processing Time:</b> {float(record.get('processing_time_ms', 0.0)):.2f} ms"
        )
        summary.setWordWrap(True)
        layout.addWidget(summary)

        layout.addWidget(QLabel("Technical Telemetry (Privacy-safe, no raw face images stored):"))
        details_box = QTextEdit()
        details_box.setReadOnly(True)
        details_box.setPlainText(json.dumps(record.get("details", {}), indent=2, ensure_ascii=False))
        layout.addWidget(details_box, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)


class HistoryPage(QWidget):
    """SQLite Authentication History management page."""

    refresh_requested = Signal()
    clear_confirmed = Signal()
    export_requested = Signal(str, list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._records: List[Dict[str, Any]] = []
        self._sort_desc = True
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        root.addWidget(
            make_page_header(
                "Authentication History",
                "Local SQLite audit log of liveness checks. No raw webcam video or face images are stored by default.",
            )
        )

        # Filter & Action Toolbar (2-row responsive layout)
        filter_card = QFrame()
        filter_card.setObjectName("Card")
        fl = QVBoxLayout(filter_card)
        fl.setContentsMargins(14, 10, 14, 10)
        fl.setSpacing(8)

        row1 = QHBoxLayout()
        row1.setSpacing(10)
        row1.addWidget(QLabel("Date (YYYY-MM-DD):"))
        self.input_date = QLineEdit()
        self.input_date.setPlaceholderText("e.g. 2026-12-01")
        self.input_date.setMaximumWidth(160)
        self.input_date.textChanged.connect(lambda _: self.refresh_requested.emit())
        row1.addWidget(self.input_date)

        row1.addWidget(QLabel("Filter Result:"))
        self.combo_filter = QComboBox()
        self.combo_filter.addItems(["ALL", "LIVE", "SPOOF", "UNCERTAIN"])
        self.combo_filter.currentIndexChanged.connect(lambda _: self.refresh_requested.emit())
        row1.addWidget(self.combo_filter)

        self.btn_sort = QPushButton("Sort: Newest First")
        self.btn_sort.clicked.connect(self._toggle_sort)
        row1.addWidget(self.btn_sort)

        self.btn_refresh = QPushButton("Refresh")
        self.btn_refresh.clicked.connect(self.refresh_requested.emit)
        row1.addWidget(self.btn_refresh)
        row1.addStretch()

        row2 = QHBoxLayout()
        row2.setSpacing(10)
        self.btn_details = QPushButton("View Details")
        self.btn_details.setEnabled(False)
        self.btn_details.clicked.connect(self._open_selected_detail)
        row2.addWidget(self.btn_details)

        self.btn_export = QPushButton("Export CSV")
        self.btn_export.setObjectName("PrimaryButton")
        self.btn_export.clicked.connect(self._on_export_clicked)
        row2.addWidget(self.btn_export)

        self.btn_clear = QPushButton("Clear History")
        self.btn_clear.setObjectName("DangerButton")
        self.btn_clear.clicked.connect(self._on_clear_clicked)
        row2.addWidget(self.btn_clear)
        row2.addStretch()

        fl.addLayout(row1)
        fl.addLayout(row2)

        root.addWidget(filter_card)

        # Table Card
        table_card = QFrame()
        table_card.setObjectName("Card")
        tl = QVBoxLayout(table_card)
        tl.setContentsMargins(14, 14, 14, 14)
        tl.setSpacing(8)

        self.lbl_count = QLabel("Showing 0 records")
        self.lbl_count.setObjectName("MutedLabel")
        tl.addWidget(self.lbl_count)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            [
                "ID",
                "Timestamp",
                "Predicted Result",
                "Confidence",
                "Model Name",
                "Authentication Status",
                "Processing Time",
            ]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        self.table.doubleClicked.connect(self._open_selected_detail)

        tl.addWidget(self.table, 1)
        root.addWidget(table_card, 1)

    def get_query_filters(self) -> Dict[str, Any]:
        return {
            "result_filter": self.combo_filter.currentText(),
            "date_prefix": self.input_date.text().strip(),
            "sort_desc": self._sort_desc,
        }

    def set_records(self, records: List[Dict[str, Any]]) -> None:
        self._records = records
        self.table.setRowCount(len(records))
        self.lbl_count.setText(f"Showing {len(records)} local SQLite record(s)")

        for r_idx, rec in enumerate(records):
            vals = [
                str(rec.get("id", "")),
                rec.get("timestamp", ""),
                rec.get("predicted_result", ""),
                f"{float(rec.get('confidence', 0.0)) * 100:.1f}%",
                rec.get("model_name", ""),
                rec.get("authentication_status", ""),
                f"{float(rec.get('processing_time_ms', 0.0)):.2f} ms",
            ]
            for c_idx, val in enumerate(vals):
                item = QTableWidgetItem(val)
                if c_idx == 2:
                    if val == "LIVE":
                        item.setForeground(Qt.GlobalColor.green)
                    elif val == "SPOOF":
                        item.setForeground(Qt.GlobalColor.red)
                    else:
                        item.setForeground(Qt.GlobalColor.yellow)
                self.table.setItem(r_idx, c_idx, item)

        self.btn_details.setEnabled(False)
        self.btn_export.setEnabled(len(records) > 0)

    def _toggle_sort(self) -> None:
        self._sort_desc = not self._sort_desc
        self.btn_sort.setText("Sort: Newest First" if self._sort_desc else "Sort: Oldest First")
        self.refresh_requested.emit()

    def _on_selection_changed(self) -> None:
        has_sel = len(self.table.selectedItems()) > 0
        self.btn_details.setEnabled(has_sel)

    def _open_selected_detail(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self._records):
            dlg = RecordDetailDialog(self._records[row], self)
            dlg.exec()

    def _on_export_clicked(self) -> None:
        if not self._records:
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Authentication History to CSV",
            "authentication_history.csv",
            "CSV Files (*.csv)",
        )
        if file_path:
            self.export_requested.emit(file_path, list(self._records))

    def _on_clear_clicked(self) -> None:
        reply = QMessageBox.question(
            self,
            "Confirm Clear History",
            "Are you sure you want to permanently delete all local SQLite authentication records?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.clear_confirmed.emit()
