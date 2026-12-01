"""
Page 1: Dashboard
Provides system health overview, prediction summary cards, quick navigation actions,
mini distribution chart, and recent authentication activity from SQLite.
"""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .theme import get_palette
from .widgets import MplChartCanvas, StatCard, make_key_value_row, make_page_header


class DashboardPage(QWidget):
    """Overview dashboard connected to real model status and SQLite history."""

    navigate_requested = Signal(str)  # "live", "history", "statistics", "model_info"
    start_camera_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._theme = "dark"
        self._last_summary = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(16)

        # Header + Quick CTA
        header_row = QHBoxLayout()
        header_row.addWidget(
            make_page_header(
                "Dashboard",
                "Real-time system overview, active model readiness, and recorded liveness checks.",
            )
        )
        header_row.addStretch()

        self.btn_go_live = QPushButton("Open Live Detection")
        self.btn_go_live.setObjectName("PrimaryButton")
        self.btn_go_live.clicked.connect(lambda: self.navigate_requested.emit("live"))

        self.btn_quick_start = QPushButton("Start Camera Now")
        self.btn_quick_start.setObjectName("SuccessButton")
        self.btn_quick_start.clicked.connect(self.start_camera_requested.emit)

        header_row.addWidget(self.btn_go_live)
        header_row.addWidget(self.btn_quick_start)
        root.addLayout(header_row)

        # KPI Cards Row
        kpi_grid = QGridLayout()
        kpi_grid.setSpacing(14)
        self.card_total = StatCard("Total Liveness Checks", "0", "Recorded in local SQLite")
        self.card_live = StatCard("LIVE Detections", "0", "0.0% of recorded checks")
        self.card_spoof = StatCard("SPOOF Detections", "0", "0.0% of recorded checks")
        self.card_auth = StatCard("Auth Success / Avg Latency", "0 / 0.0 ms", "Prediction history only")

        kpi_grid.addWidget(self.card_total, 0, 0)
        kpi_grid.addWidget(self.card_live, 0, 1)
        kpi_grid.addWidget(self.card_spoof, 0, 2)
        kpi_grid.addWidget(self.card_auth, 0, 3)
        root.addLayout(kpi_grid)

        # Middle split: System Status Card + Distribution Chart
        mid_row = QHBoxLayout()
        mid_row.setSpacing(16)

        status_card = QFrame()
        status_card.setObjectName("Card")
        status_layout = QVBoxLayout(status_card)
        status_layout.setContentsMargins(18, 16, 18, 16)
        status_layout.setSpacing(10)

        sec_lbl = QLabel("System & Model Readiness")
        sec_lbl.setObjectName("SectionTitle")
        status_layout.addWidget(sec_lbl)

        self.lbl_active_model = QLabel("Loading...")
        self.lbl_checkpoint = QLabel("-")
        self.lbl_device = QLabel("-")
        self.lbl_camera_state = QLabel("Stopped")
        self.lbl_thresholds = QLabel("-")
        self.lbl_scope_note = QLabel(
            "Scope: Liveness Authentication (verifies live presence vs print/replay spoof; "
            "does not perform personal identity recognition)."
        )
        self.lbl_scope_note.setObjectName("MutedLabel")
        self.lbl_scope_note.setWordWrap(True)

        status_layout.addLayout(make_key_value_row("Active Model:", self.lbl_active_model))
        status_layout.addLayout(make_key_value_row("Checkpoint:", self.lbl_checkpoint))
        status_layout.addLayout(make_key_value_row("Compute Device:", self.lbl_device))
        status_layout.addLayout(make_key_value_row("Camera Status:", self.lbl_camera_state))
        status_layout.addLayout(make_key_value_row("Calibrated Thresholds:", self.lbl_thresholds))
        status_layout.addSpacing(4)
        status_layout.addWidget(self.lbl_scope_note)
        status_layout.addStretch()

        btn_row = QHBoxLayout()
        btn_model = QPushButton("Model Information")
        btn_model.clicked.connect(lambda: self.navigate_requested.emit("model_info"))
        btn_stats = QPushButton("Full Analytics")
        btn_stats.clicked.connect(lambda: self.navigate_requested.emit("statistics"))
        btn_row.addWidget(btn_model)
        btn_row.addWidget(btn_stats)
        status_layout.addLayout(btn_row)

        chart_card = QFrame()
        chart_card.setObjectName("Card")
        chart_layout = QVBoxLayout(chart_card)
        chart_layout.setContentsMargins(16, 14, 16, 14)
        chart_title = QLabel("Prediction Result Distribution (All Recorded History)")
        chart_title.setObjectName("SectionTitle")
        chart_layout.addWidget(chart_title)

        self.chart_canvas = MplChartCanvas(width=4.6, height=2.6)
        chart_layout.addWidget(self.chart_canvas)

        mid_row.addWidget(status_card, 1)
        mid_row.addWidget(chart_card, 1)
        root.addLayout(mid_row)

        # Recent History Card
        recent_card = QFrame()
        recent_card.setObjectName("Card")
        recent_layout = QVBoxLayout(recent_card)
        recent_layout.setContentsMargins(18, 14, 18, 14)
        recent_layout.setSpacing(10)

        rec_header = QHBoxLayout()
        rec_title = QLabel("Recent Authentication Activity")
        rec_title.setObjectName("SectionTitle")
        btn_all_hist = QPushButton("View All History")
        btn_all_hist.clicked.connect(lambda: self.navigate_requested.emit("history"))
        rec_header.addWidget(rec_title)
        rec_header.addStretch()
        rec_header.addWidget(btn_all_hist)
        recent_layout.addLayout(rec_header)

        self.recent_table = QTableWidget(0, 6)
        self.recent_table.setHorizontalHeaderLabels(
            ["Timestamp", "Result", "Confidence", "Model", "Authentication Status", "Latency"]
        )
        self.recent_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.recent_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.recent_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.recent_table.verticalHeader().setVisible(False)
        self.recent_table.setAlternatingRowColors(True)
        self.recent_table.setMinimumHeight(180)
        recent_layout.addWidget(self.recent_table)

        root.addWidget(recent_card, 1)

    def update_system_status(
        self,
        model_name: str,
        checkpoint_name: str,
        device: str,
        camera_status: str,
        thresholds_text: str,
        is_loaded: bool,
    ) -> None:
        p = get_palette(self._theme)
        self.lbl_active_model.setText(model_name if is_loaded else "NOT LOADED")
        self.lbl_active_model.setStyleSheet(
            f"font-weight: 700; color: {p['live'] if is_loaded else p['spoof']};"
        )
        self.lbl_checkpoint.setText(checkpoint_name or "Unavailable")
        self.lbl_device.setText(device)
        self.lbl_camera_state.setText(camera_status)
        self.lbl_thresholds.setText(thresholds_text)

    def refresh_data(self, summary: dict, recent_records: list) -> None:
        self._last_summary = summary
        p = get_palette(self._theme)

        total = summary.get("total_checks", 0)
        live = summary.get("live_count", 0)
        spoof = summary.get("spoof_count", 0)
        uncertain = summary.get("uncertain_count", 0)
        auth_ok = summary.get("auth_success_count", 0)
        avg_lat = summary.get("avg_latency_ms", 0.0)

        self.card_total.set_data(str(total), "Stored locally (no raw images)")
        self.card_live.set_data(
            str(live),
            f"{summary.get('live_rate_pct', 0.0):.1f}% of predictions",
            accent_color=p["live"],
        )
        self.card_spoof.set_data(
            str(spoof),
            f"{summary.get('spoof_rate_pct', 0.0):.1f}% of predictions",
            accent_color=p["spoof"],
        )
        self.card_auth.set_data(
            f"{auth_ok} / {avg_lat:.1f} ms",
            f"Successes / Mean inference latency",
            accent_color=p["accent"],
        )

        # Populate recent table
        self.recent_table.setRowCount(len(recent_records))
        for r_idx, rec in enumerate(recent_records):
            vals = [
                rec.get("timestamp", ""),
                rec.get("predicted_result", ""),
                f"{float(rec.get('confidence', 0.0)) * 100:.1f}%",
                rec.get("model_name", ""),
                rec.get("authentication_status", ""),
                f"{float(rec.get('processing_time_ms', 0.0)):.1f} ms",
            ]
            for c_idx, val in enumerate(vals):
                item = QTableWidgetItem(str(val))
                if c_idx == 1:
                    if val == "LIVE":
                        item.setForeground(Qt.GlobalColor.green)
                    elif val == "SPOOF":
                        item.setForeground(Qt.GlobalColor.red)
                    else:
                        item.setForeground(Qt.GlobalColor.yellow)
                self.recent_table.setItem(r_idx, c_idx, item)

        self._render_chart(live, spoof, uncertain)

    def _render_chart(self, live: int, spoof: int, uncertain: int) -> None:
        p = self.chart_canvas.apply_theme(self._theme)
        fig = self.chart_canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        ax.set_facecolor(p["bg_card"])

        total = live + spoof + uncertain
        if total == 0:
            ax.text(
                0.5,
                0.5,
                "No authentication records yet.\nRun Live Detection to collect records.",
                ha="center",
                va="center",
                color=p["text_secondary"],
                fontsize=10,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        else:
            categories = ["LIVE", "SPOOF", "UNCERTAIN"]
            counts = [live, spoof, uncertain]
            colors = [p["live"], p["spoof"], p["uncertain"]]
            bars = ax.bar(categories, counts, color=colors, width=0.52)
            ax.set_ylabel("Count", color=p["text_secondary"], fontsize=9)
            ax.tick_params(colors=p["text_secondary"], labelsize=9)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color(p["border"])
            ax.spines["bottom"].set_color(p["border"])
            ax.set_ylim(0, max(counts) * 1.2 + 1)
            for bar, cnt in zip(bars, counts):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.15,
                    str(cnt),
                    ha="center",
                    va="bottom",
                    color=p["text_primary"],
                    fontsize=9,
                    fontweight="bold",
                )

        fig.tight_layout()
        self.chart_canvas.draw_idle()

    def set_theme(self, theme_name: str) -> None:
        self._theme = theme_name
        if self._last_summary is not None:
            self._render_chart(
                self._last_summary.get("live_count", 0),
                self._last_summary.get("spoof_count", 0),
                self._last_summary.get("uncertain_count", 0),
            )
