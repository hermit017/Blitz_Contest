"""Main PySide6 application window and CLI launcher for Blitz Contest Research Workbench."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QMainWindow, QTabWidget

from blitz_contest.workbench.match_tab import MatchViewerTab
from blitz_contest.workbench.metrics_tab import MetricsDashboardTab


def apply_dark_theme(app: QApplication) -> None:
    """Apply a clean dark Fusion palette for long research sessions."""
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#0e111b"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#e2e8f0"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#141829"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#1a2036"))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor("#1e293b"))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor("#f8fafc"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#e2e8f0"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#1c233b"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#f1f5f9"))
    palette.setColor(QPalette.ColorRole.BrightText, QColor("#38bdf8"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#0284c7"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    app.setPalette(palette)
    app.setStyleSheet(
        """
        QGroupBox {
            border: 1px solid #2b3354;
            border-radius: 6px;
            margin-top: 10px;
            padding-top: 8px;
            font-weight: bold;
            color: #cbd5e1;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 4px;
        }
        QPushButton {
            background-color: #1e2742;
            border: 1px solid #33416b;
            border-radius: 4px;
            padding: 5px 10px;
            color: #f1f5f9;
        }
        QPushButton:hover {
            background-color: #283559;
            border-color: #38bdf8;
        }
        QPushButton:pressed {
            background-color: #172038;
        }
        QTabWidget::pane {
            border: 1px solid #2b3354;
        }
        QTabBar::tab {
            background: #141829;
            color: #94a3b8;
            padding: 8px 18px;
            border: 1px solid #2b3354;
            border-bottom: none;
            margin-right: 2px;
        }
        QTabBar::tab:selected {
            background: #1e2742;
            color: #f8fafc;
            font-weight: bold;
        }
        """
    )


class WorkbenchWindow(QMainWindow):
    """Top-level Blitz Contest Research Workbench window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Blitz Contest — Native Research Workbench")
        self.resize(1280, 820)

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        self.match_tab = MatchViewerTab()
        self.metrics_tab = MetricsDashboardTab()

        self.tabs.addTab(self.match_tab, "Match & Replay Viewer")
        self.tabs.addTab(self.metrics_tab, "Metrics & Evolution Dashboard")

        self.metrics_tab.replay_requested.connect(self._on_replay_requested)

    def _on_replay_requested(self, replay_path: str) -> None:
        self.match_tab.load_replay_file(replay_path, autoplay=False)
        self.tabs.setCurrentWidget(self.match_tab)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="blitz-workbench",
        description="Launch the browser-free Blitz Contest Native Research Workbench.",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        default=None,
        help="Optional JSONL replay file to open immediately in the Match Viewer.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional headless run directory (containing metrics.jsonl) to open in the Metrics Dashboard.",
    )
    parser.add_argument(
        "--autoplay",
        action="store_true",
        help="Start auto-playing the loaded/initial match immediately.",
    )
    return parser


def launch_workbench(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    app = QApplication.instance()
    created_app = app is None
    if app is None:
        app = QApplication(sys.argv[:1])
    assert isinstance(app, QApplication)
    apply_dark_theme(app)

    window = WorkbenchWindow()

    if args.replay is not None:
        window.match_tab.load_replay_file(args.replay, autoplay=args.autoplay)
        window.tabs.setCurrentWidget(window.match_tab)
    elif args.autoplay:
        window.match_tab.play()

    if args.run_dir is not None:
        window.metrics_tab.load_run_dir(args.run_dir)
        if args.replay is None:
            window.tabs.setCurrentWidget(window.metrics_tab)

    window.show()
    if created_app:
        return int(app.exec())
    return 0
