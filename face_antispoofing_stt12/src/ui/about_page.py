"""
Page 7: About Project
Structured project overview suitable for graduation thesis presentation.
Contains only verified technical information without fabricated metadata.
"""

from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .widgets import make_page_header


class AboutPage(QWidget):
    """About Project page for Face Anti-Spoofing Authentication System."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        root = QVBoxLayout(container)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(16)

        root.addWidget(
            make_page_header(
                "About Project",
                "Technical overview, architecture pipeline, and scientific scope.",
            )
        )

        hero = QFrame()
        hero.setObjectName("Card")
        hl = QVBoxLayout(hero)
        hl.setContentsMargins(20, 18, 20, 18)
        hl.setSpacing(8)

        lbl_name = QLabel("Face Anti-Spoofing Authentication System")
        lbl_name.setStyleSheet("font-size: 20px; font-weight: 700;")
        lbl_desc = QLabel(
            "A Deep Learning-based Face Liveness Detection System using ResNet34 and LBP Texture Fusion."
        )
        lbl_desc.setObjectName("PageSubtitle")
        lbl_desc.setWordWrap(True)

        lbl_pipe = QLabel(
            "<b>Authentication Pipeline:</b><br>"
            "Webcam Capture &rarr; Face Detection &amp; Landmark Sanity Check &rarr; "
            "Image Quality Gate (Size, Blur, Brightness) &rarr; "
            "Deep Learning Anti-Spoofing Model (ResNet34 Baseline / ResNet34 + LBP Fusion) &rarr; "
            "Multi-Frame Temporal Validation &amp; Hysteresis &rarr; Liveness Authentication Decision &rarr; Local SQLite Audit Log"
        )
        lbl_pipe.setWordWrap(True)

        hl.addWidget(lbl_name)
        hl.addWidget(lbl_desc)
        hl.addSpacing(6)
        hl.addWidget(lbl_pipe)
        root.addWidget(hero)

        # Info Cards Grid
        grid = QGridLayout()
        grid.setSpacing(14)

        cards_data = [
            (
                "Technology Stack",
                "• Python\n"
                "• PyTorch (Deep Learning Inference)\n"
                "• OpenCV (Camera Capture & Image Processing)\n"
                "• PySide6 (Desktop GUI & QThread Concurrency)\n"
                "• SQLite (Local Privacy-First History Storage)",
            ),
            (
                "Dataset & Evaluation Standard",
                "• Combined Dataset: MSU-MFSD + LCC-FASD Multi-Domain Training & Evaluation (9,822 aligned face crops)\n"
                "• Attack Types Covered: Printed Photo Attack, Modern Phone/Laptop Screen Replay, Tablet HD Replay Video\n"
                "• Evaluation Protocol: Subject-disjoint train/val/test split (zero identity leakage) with ISO/IEC 30107-3 PAD metrics (APCER, BPCER, ACER, AUC, EER)",
            ),
            (
                "Supported Deep Learning Models",
                "• ResNet34 Baseline: Transfer learning CNN extracting 512-dim visual features.\n"
                "• ResNet34 + LBP Texture Fusion: Dual-stream architecture combining 512-dim ResNet34 features with 944-dim 4x4 Spatial Uniform LBP micro-texture histograms.",
            ),
            (
                "System Scope & Privacy Guarantees",
                "• Liveness Authentication only: Detects whether the presented face is a live person or a spoof artifact; does not perform personal identity recognition.\n"
                "• Local-only processing: No facial data is transmitted to external servers.\n"
                "• No raw video or face crops are stored in SQLite by default.",
            ),
        ]

        for idx, (title, body) in enumerate(cards_data):
            card = QFrame()
            card.setObjectName("Card")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(18, 16, 18, 16)
            cl.setSpacing(8)
            t = QLabel(title)
            t.setObjectName("SectionTitle")
            b = QLabel(body)
            b.setWordWrap(True)
            b.setObjectName("MutedLabel")
            cl.addWidget(t)
            cl.addWidget(b)
            cl.addStretch()
            grid.addWidget(card, idx // 2, idx % 2)

        root.addLayout(grid)
        root.addStretch()

        scroll.setWidget(container)
        outer.addWidget(scroll)
