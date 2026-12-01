"""
Page 4: Statistics & Analytics
Displays SQLite prediction history counts, ratios, daily breakdown chart, and distribution chart
with period filters (Today, 7 Days, 30 Days, All Time) and Ground Truth disclaimer.
"""

from typing import Any, Dict
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .theme import get_palette
from .widgets import MplChartCanvas, StatCard, make_page_header


PERIOD_OPTIONS = [
    ("Today", "today"),
    ("Last 7 Days", "7d"),
    ("Last 30 Days", "30d"),
    ("All Time", "all"),
]


class StatisticsPage(QWidget):
    """Analytics dashboard reading strictly from SQLite prediction history."""

    period_changed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._theme = "dark"
        self._last_summary: Dict[str, Any] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        top_row = QHBoxLayout()
        top_row.addWidget(
            make_page_header(
                "Statistics & Analytics",
                "Aggregated prediction history trends and outcome distributions from local SQLite storage.",
            )
        )
        top_row.addStretch()

        top_row.addWidget(QLabel("Time Range:"))
        self.combo_period = QComboBox()
        for label, key in PERIOD_OPTIONS:
            self.combo_period.addItem(label, key)
        self.combo_period.setCurrentIndex(3)  # Default All Time
        self.combo_period.currentIndexChanged.connect(self._on_period_changed)
        top_row.addWidget(self.combo_period)

        btn_refresh = QPushButton("Refresh")
        btn_refresh.clicked.connect(self._on_period_changed)
        top_row.addWidget(btn_refresh)
        root.addLayout(top_row)

        # Scientific Ground Truth Disclaimer Banner
        disclaimer = QFrame()
        disclaimer.setObjectName("DisclaimerBanner")
        dl = QHBoxLayout(disclaimer)
        dl.setContentsMargins(14, 10, 14, 10)
        lbl_disc = QLabel(
            "<b>Scientific Notice:</b> The metrics below reflect recorded prediction history only. "
            "LIVE/SPOOF ratios are NOT system Accuracy without Ground Truth labels. "
            "Standard biometric metrics (Accuracy, Precision, Recall, F1, APCER, BPCER, ACER) "
            "apply strictly to labeled benchmark evaluations (e.g., MSU-MFSD + LCC-FASD test splits — see Model Information)."
        )
        lbl_disc.setWordWrap(True)
        dl.addWidget(lbl_disc)
        root.addWidget(disclaimer)

        # KPI Grid (8 metrics)
        grid = QGridLayout()
        grid.setSpacing(12)
        self.card_total = StatCard("Total Checks", "0", "All predictions in range")
        self.card_live = StatCard("LIVE Predictions", "0", "0.0% LIVE rate")
        self.card_spoof = StatCard("SPOOF Predictions", "0", "0.0% SPOOF rate")
        self.card_uncertain = StatCard("UNCERTAIN Predictions", "0", "Ambiguous zone")
        self.card_auth_ok = StatCard("Auth Success", "0", "Multi-frame LIVE verified")
        self.card_auth_fail = StatCard("Auth Failed (Spoof)", "0", "Blocked spoof attempts")
        self.card_ratios = StatCard("LIVE / SPOOF Ratio", "0.0% / 0.0%", "Prediction share")
        self.card_latency = StatCard("Avg Inference Time", "0.0 ms", "Per recorded check")

        cards = [
            self.card_total,
            self.card_live,
            self.card_spoof,
            self.card_uncertain,
            self.card_auth_ok,
            self.card_auth_fail,
            self.card_ratios,
            self.card_latency,
        ]
        for idx, card in enumerate(cards):
            grid.addWidget(card, idx // 4, idx % 4)
        root.addLayout(grid)

        # Charts Row
        charts_row = QHBoxLayout()
        charts_row.setSpacing(16)

        daily_card = QFrame()
        daily_card.setObjectName("Card")
        daily_l = QVBoxLayout(daily_card)
        daily_l.setContentsMargins(16, 14, 16, 14)
        t1 = QLabel("Daily Prediction Breakdown")
        t1.setObjectName("SectionTitle")
        daily_l.addWidget(t1)
        self.daily_canvas = MplChartCanvas(width=5.8, height=3.3)
        daily_l.addWidget(self.daily_canvas)

        dist_card = QFrame()
        dist_card.setObjectName("Card")
        dist_l = QVBoxLayout(dist_card)
        dist_l.setContentsMargins(16, 14, 16, 14)
        t2 = QLabel("Outcome Distribution")
        t2.setObjectName("SectionTitle")
        dist_l.addWidget(t2)
        self.dist_canvas = MplChartCanvas(width=4.4, height=3.3)
        dist_l.addWidget(self.dist_canvas)

        charts_row.addWidget(daily_card, 3)
        charts_row.addWidget(dist_card, 2)
        root.addLayout(charts_row, 1)

    def _on_period_changed(self) -> None:
        key = self.combo_period.currentData() or "all"
        self.period_changed.emit(str(key))

    def get_selected_period(self) -> str:
        return str(self.combo_period.currentData() or "all")

    def update_summary(self, summary: Dict[str, Any]) -> None:
        self._last_summary = summary
        p = get_palette(self._theme)

        total = summary.get("total_checks", 0)
        live = summary.get("live_count", 0)
        spoof = summary.get("spoof_count", 0)
        uncertain = summary.get("uncertain_count", 0)
        auth_ok = summary.get("auth_success_count", 0)
        auth_fail = summary.get("auth_failed_count", 0)
        live_pct = summary.get("live_rate_pct", 0.0)
        spoof_pct = summary.get("spoof_rate_pct", 0.0)
        avg_lat = summary.get("avg_latency_ms", 0.0)

        self.card_total.set_data(str(total), f"Period: {summary.get('period', 'all').upper()}")
        self.card_live.set_data(str(live), f"{live_pct:.1f}% of checks", accent_color=p["live"])
        self.card_spoof.set_data(str(spoof), f"{spoof_pct:.1f}% of checks", accent_color=p["spoof"])
        self.card_uncertain.set_data(str(uncertain), "Indeterminate outputs", accent_color=p["uncertain"])
        self.card_auth_ok.set_data(str(auth_ok), "Liveness granted", accent_color=p["live"])
        self.card_auth_fail.set_data(str(auth_fail), "Spoof blocked", accent_color=p["spoof"])
        self.card_ratios.set_data(f"{live_pct:.1f}% / {spoof_pct:.1f}%", "Not ground-truth accuracy", accent_color=p["accent"])
        self.card_latency.set_data(f"{avg_lat:.2f} ms", "Mean model forward pass")

        self._render_daily_chart(summary.get("daily_series", {}))
        self._render_dist_chart(live, spoof, uncertain)

    def _render_daily_chart(self, daily_series: Dict[str, Any]) -> None:
        p = self.daily_canvas.apply_theme(self._theme)
        fig = self.daily_canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        ax.set_facecolor(p["bg_card"])

        dates = daily_series.get("dates", [])
        if not dates:
            ax.text(
                0.5,
                0.5,
                "No daily records in selected period",
                ha="center",
                va="center",
                color=p["text_secondary"],
                fontsize=10,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        else:
            live_vals = daily_series.get("live", [])
            spoof_vals = daily_series.get("spoof", [])
            unc_vals = daily_series.get("uncertain", [])
            x = list(range(len(dates)))
            short_dates = [d[5:] if len(d) >= 10 else d for d in dates]

            ax.bar(x, live_vals, label="LIVE", color=p["live"], width=0.55)
            ax.bar(x, spoof_vals, bottom=live_vals, label="SPOOF", color=p["spoof"], width=0.55)
            bottom2 = [a + b for a, b in zip(live_vals, spoof_vals)]
            ax.bar(x, unc_vals, bottom=bottom2, label="UNCERTAIN", color=p["uncertain"], width=0.55)

            ax.set_xticks(x)
            ax.set_xticklabels(short_dates, rotation=25 if len(dates) > 6 else 0, fontsize=8, color=p["text_secondary"])
            ax.tick_params(axis="y", colors=p["text_secondary"], labelsize=8)
            ax.set_ylabel("Checks", color=p["text_secondary"], fontsize=9)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color(p["border"])
            ax.spines["bottom"].set_color(p["border"])
            legend = ax.legend(frameon=False, fontsize=8)
            for txt in legend.get_texts():
                txt.set_color(p["text_primary"])

        fig.tight_layout()
        self.daily_canvas.draw_idle()

    def _render_dist_chart(self, live: int, spoof: int, uncertain: int) -> None:
        p = self.dist_canvas.apply_theme(self._theme)
        fig = self.dist_canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        ax.set_facecolor(p["bg_card"])

        total = live + spoof + uncertain
        if total == 0:
            ax.text(
                0.5,
                0.5,
                "No prediction distribution yet",
                ha="center",
                va="center",
                color=p["text_secondary"],
                fontsize=10,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        else:
            values = []
            labels = []
            colors = []
            for lbl, val, col in [
                ("LIVE", live, p["live"]),
                ("SPOOF", spoof, p["spoof"]),
                ("UNCERTAIN", uncertain, p["uncertain"]),
            ]:
                if val > 0:
                    labels.append(f"{lbl} ({val})")
                    values.append(val)
                    colors.append(col)

            wedges, texts, autotexts = ax.pie(
                values,
                labels=labels,
                colors=colors,
                autopct="%1.1f%%",
                startangle=90,
                wedgeprops={"width": 0.48, "edgecolor": p["bg_card"]},
                textprops={"color": p["text_primary"], "fontsize": 8},
            )
            for at in autotexts:
                at.set_color("#ffffff")
                at.set_fontweight("bold")

        fig.tight_layout()
        self.dist_canvas.draw_idle()

    def set_theme(self, theme_name: str) -> None:
        self._theme = theme_name
        if self._last_summary:
            self.update_summary(self._last_summary)
