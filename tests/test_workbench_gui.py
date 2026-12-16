"""Offscreen Qt smoke tests for the PySide6 + pyqtgraph Native Desktop Research Workbench."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PySide6 = pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication

from blitz_contest.runner import run_headless_sweep
from blitz_contest.workbench.app import WorkbenchWindow, apply_dark_theme


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    apply_dark_theme(app)
    return app


def test_workbench_match_viewer_and_metrics_dashboard_offscreen(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    window = WorkbenchWindow()
    match_tab = window.match_tab
    metrics_tab = window.metrics_tab

    # Initial live match (4x HeuristicBotV0) is loaded and ready to scrub
    assert match_tab.session is not None
    assert match_tab.session.num_turns > 0
    assert match_tab.turn_index == 0

    # Stepping forward & backward works and populates inspector score table
    match_tab.step_forward()
    assert match_tab.turn_index == 1
    match_tab.step_backward()
    assert match_tab.turn_index == 0
    assert match_tab.score_table.rowCount() > 0

    # Render board widget to an offscreen pixmap to exercise full paintEvent pipeline
    match_tab.seek_turn(min(5, match_tab.session.num_turns))
    match_tab.board_widget.resize(520, 520)
    pixmap = QPixmap(match_tab.board_widget.size())
    match_tab.board_widget.render(pixmap)
    assert not pixmap.isNull()

    # Run a tiny headless sweep and load it into the Metrics Dashboard
    run_dir = tmp_path / "gui_sweep"
    run_headless_sweep(
        ["heuristic_v0", "random", "random", "random"],
        output_dir=run_dir,
        steps=2,
        games_per_step=4,
        master_seed=99,
        save_replays_per_step=1,
    )
    metrics_tab.load_run_dir(run_dir)
    assert len(metrics_tab.records) == 2
    assert metrics_tab.ckpt_table.rowCount() == 2

    # Switch to Metrics tab, then trigger click-to-replay -> jumps back to Match Viewer
    window.tabs.setCurrentWidget(metrics_tab)
    assert window.tabs.currentWidget() is metrics_tab
    metrics_tab._emit_replay_for_row(0)
    assert window.tabs.currentWidget() is match_tab
    assert match_tab.session is not None
    assert match_tab.session.source_path is not None
    assert match_tab.session.source_path.exists()

    window.close()
    qapp.processEvents()
