#!/usr/bin/env python3
"""
Desktop Application Entrypoint for Face Anti-Spoofing Authentication System (STT 12)
Launches the PySide6 Modern AI Dashboard.
"""

import sys
from pathlib import Path
from PySide6.QtWidgets import QApplication


# Ensure project root is on sys.path regardless of launch working directory
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ui.main_window import MainWindow


def launch_desktop_app() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("FACE ANTI-SPOOFING SYSTEM")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(launch_desktop_app())
