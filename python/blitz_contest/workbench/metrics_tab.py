"""Evolution & Learning Metrics Dashboard tab built with pyqtgraph + live tailing."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from blitz_contest.logging_io import (
    MetricsRecord,
    MetricsTailer,
    ReplaySession,
    extract_board_heatmaps,
)
from blitz_contest.runner import run_headless_sweep

SERIES_PALETTE: tuple[str, ...] = (
    "#00d2ff",
    "#ff2a6d",
    "#05ffa1",
    "#ffcc00",
    "#c084fc",
    "#fb923c",
    "#38bdf8",
    "#f472b6",
)


class _SweepWorker(QThread):
    """Background thread running a headless sweep while the GUI live-tails metrics.jsonl."""

    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        agent_specs: Sequence[str],
        output_dir: Path,
        *,
        steps: int = 10,
        games_per_step: int = 20,
        master_seed: int = 42,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._agent_specs = list(agent_specs)
        self._output_dir = output_dir
        self._steps = steps
        self._games_per_step = games_per_step
        self._master_seed = master_seed

    def run(self) -> None:
        try:
            run_headless_sweep(
                self._agent_specs,
                output_dir=self._output_dir,
                steps=self._steps,
                games_per_step=self._games_per_step,
                master_seed=self._master_seed,
                rotate_seats=True,
                save_replays_per_step=1,
            )
            self.finished_ok.emit(str(self._output_dir))
        except Exception as exc:
            self.failed.emit(str(exc))


def _make_plot(title: str, y_label: str) -> pg.PlotWidget:
    plot = pg.PlotWidget(title=title)
    plot.setBackground("#0f1220")
    plot.showGrid(x=True, y=True, alpha=0.22)
    plot.setLabel("bottom", "Step / Generation")
    plot.setLabel("left", y_label)
    plot.addLegend(offset=(8, 8), labelTextSize="8pt")
    return plot


def _build_heatmap_lut() -> np.ndarray:
    """256x4 RGBA lookup table (dark navy -> cyan -> amber -> bright coral)."""
    stops = np.array([0.0, 0.35, 0.7, 1.0])
    colors = np.array(
        [
            [15, 18, 32, 255],
            [14, 116, 144, 255],
            [245, 158, 11, 255],
            [244, 63, 94, 255],
        ],
        dtype=np.float64,
    )
    xs = np.linspace(0.0, 1.0, 256)
    lut = np.zeros((256, 4), dtype=np.uint8)
    for ch in range(4):
        lut[:, ch] = np.clip(np.interp(xs, stops, colors[:, ch]), 0, 255).astype(np.uint8)
    return lut


class MetricsDashboardTab(QWidget):
    """Interactive pyqtgraph dashboard for headless training & tournament metrics."""

    replay_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._run_dir: Path | None = None
        self._tailer: MetricsTailer | None = None
        self._heatmaps: dict[str, np.ndarray] = {}
        self._loaded_replay_count: int = 0
        self._sweep_worker: _SweepWorker | None = None
        self._lut = _build_heatmap_lut()

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(1000)
        self._poll_timer.timeout.connect(self.poll_updates)

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # --- Top control bar ---
        top_bar = QHBoxLayout()
        self.btn_open_dir = QPushButton("Open Run Directory...")
        self.btn_open_dir.clicked.connect(self.open_run_dir_dialog)

        self.btn_quick_sweep = QPushButton("Run Quick Headless Sweep (200 games)")
        self.btn_quick_sweep.setToolTip(
            "Runs a 10-step x 20-game headless sweep (HeuristicBotV0 vs 3x Random) in the background and live-tails it"
        )
        self.btn_quick_sweep.clicked.connect(self.start_quick_sweep)

        self.chk_live_tail = QCheckBox("Live Tail (1s)")
        self.chk_live_tail.setChecked(True)
        self.chk_live_tail.toggled.connect(self._on_live_tail_toggled)

        self.btn_refresh = QPushButton("Refresh")
        self.btn_refresh.clicked.connect(self.refresh_all)

        self.run_info_label = QLabel("No run loaded — open a run directory or click 'Run Quick Headless Sweep'")
        self.run_info_label.setStyleSheet("color: #94a3b8; font-weight: bold;")

        top_bar.addWidget(self.btn_open_dir)
        top_bar.addWidget(self.btn_quick_sweep)
        top_bar.addWidget(self.chk_live_tail)
        top_bar.addWidget(self.btn_refresh)
        top_bar.addSpacing(10)
        top_bar.addWidget(self.run_info_label, stretch=1)
        root.addLayout(top_bar)

        # --- Main splitter: Plots (left) | Heatmap + Checkpoints Table (right) ---
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, stretch=1)

        # Left: 2x2 pyqtgraph plot grid
        plots_container = QWidget()
        plots_layout = QVBoxLayout(plots_container)
        plots_layout.setContentsMargins(0, 0, 0, 0)
        plots_layout.setSpacing(6)

        row1 = QHBoxLayout()
        self.win_rate_plot = _make_plot("Win Rates & Draw Rate", "Rate")
        self.win_rate_plot.setYRange(0.0, 1.02)
        self.rating_plot = _make_plot("Skill Rating (μ ± σ)", "Rating (μ)")
        row1.addWidget(self.win_rate_plot, stretch=1)
        row1.addWidget(self.rating_plot, stretch=1)
        plots_layout.addLayout(row1, stretch=1)

        row2 = QHBoxLayout()
        dyn_wrap = QWidget()
        dyn_v = QVBoxLayout(dyn_wrap)
        dyn_v.setContentsMargins(0, 0, 0, 0)
        dyn_v.setSpacing(2)
        dyn_hdr = QHBoxLayout()
        dyn_hdr.addWidget(QLabel("Dynamics View:"))
        self.dynamics_mode_combo = QComboBox()
        self.dynamics_mode_combo.addItems(["Events / Game (Captures, Collisions, Duels)", "Average Turns / Game"])
        self.dynamics_mode_combo.currentIndexChanged.connect(self._redraw_plots)
        dyn_hdr.addWidget(self.dynamics_mode_combo, stretch=1)
        dyn_v.addLayout(dyn_hdr)
        self.dynamics_plot = _make_plot("Game Mechanics & Dynamics", "Count / Game")
        dyn_v.addWidget(self.dynamics_plot, stretch=1)
        row2.addWidget(dyn_wrap, stretch=1)

        param_wrap = QWidget()
        param_v = QVBoxLayout(param_wrap)
        param_v.setContentsMargins(0, 0, 0, 0)
        param_v.setSpacing(2)
        param_hdr = QHBoxLayout()
        param_hdr.addWidget(QLabel("Parameter:"))
        self.param_combo = QComboBox()
        self.param_combo.addItem("(All Parameters)")
        self.param_combo.currentIndexChanged.connect(self._redraw_plots)
        param_hdr.addWidget(self.param_combo, stretch=1)
        param_v.addLayout(param_hdr)
        self.param_plot = _make_plot("Parameter / Weight Evolution", "Value")
        param_v.addWidget(self.param_plot, stretch=1)
        row2.addWidget(param_wrap, stretch=1)

        plots_layout.addLayout(row2, stretch=1)
        splitter.addWidget(plots_container)

        # Right: 8x8 Spatial Board Heatmap + Checkpoints Table
        right_pane = QWidget()
        right_layout = QVBoxLayout(right_pane)
        right_layout.setContentsMargins(4, 0, 0, 0)
        right_layout.setSpacing(8)

        hm_box = QGroupBox("8×8 Spatial Board Heatmap (Aggregated Replays)")
        hm_layout = QVBoxLayout(hm_box)
        hm_top = QHBoxLayout()
        hm_top.addWidget(QLabel("Layer:"))
        self.heatmap_combo = QComboBox()
        self.heatmap_combo.addItems(["destinations", "captures", "collisions", "duels", "occupancy"])
        self.heatmap_combo.currentTextChanged.connect(self._redraw_heatmap)
        self.heatmap_info = QLabel("0 replays")
        self.heatmap_info.setStyleSheet("color: #94a3b8;")
        hm_top.addWidget(self.heatmap_combo, stretch=1)
        hm_top.addWidget(self.heatmap_info)
        hm_layout.addLayout(hm_top)

        self.heatmap_plot = pg.PlotWidget()
        self.heatmap_plot.setBackground("#0f1220")
        self.heatmap_plot.setAspectLocked(True)
        self.heatmap_plot.invertY(True)
        self.heatmap_plot.setRange(xRange=(0, 8), yRange=(0, 8), padding=0.02)
        self.heatmap_plot.setLabel("bottom", "Board X")
        self.heatmap_plot.setLabel("left", "Board Y")
        self.heatmap_plot.setMinimumHeight(250)
        self.heatmap_image = pg.ImageItem()
        self.heatmap_image.setLookupTable(self._lut)
        self.heatmap_plot.addItem(self.heatmap_image)
        hm_layout.addWidget(self.heatmap_plot)
        right_layout.addWidget(hm_box)

        ckpt_box = QGroupBox("Checkpoints & Click-to-Replay")
        ckpt_layout = QVBoxLayout(ckpt_box)
        self.ckpt_table = QTableWidget(0, 6)
        self.ckpt_table.setHorizontalHeaderLabels(["Step", "Label", "Games", "Draw%", "Avg Turns", "Replay"])
        self.ckpt_table.verticalHeader().setVisible(False)
        self.ckpt_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.ckpt_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.ckpt_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.ckpt_table.cellDoubleClicked.connect(self._on_checkpoint_double_clicked)
        ckpt_layout.addWidget(self.ckpt_table)

        self.btn_open_replay = QPushButton("Open Selected Replay in Match Viewer")
        self.btn_open_replay.clicked.connect(self._open_selected_replay)
        ckpt_layout.addWidget(self.btn_open_replay)
        right_layout.addWidget(ckpt_box, stretch=1)

        splitter.addWidget(right_pane)
        splitter.setSizes([720, 380])

    # --- Public API ---

    @property
    def records(self) -> list[MetricsRecord]:
        return list(self._tailer.records) if self._tailer is not None else []

    def load_run_dir(self, run_dir: str | Path) -> None:
        path = Path(run_dir)
        self._run_dir = path
        self._tailer = MetricsTailer(path / "metrics.jsonl")
        self._loaded_replay_count = 0
        self._heatmaps = {}
        self.refresh_all()
        if self.chk_live_tail.isChecked():
            self._poll_timer.start()

    def open_run_dir_dialog(self) -> None:
        default_dir = str(Path("replays") / "runs")
        if not Path(default_dir).exists():
            default_dir = str(Path("replays"))
        chosen = QFileDialog.getExistingDirectory(self, "Select Headless Run Directory", default_dir)
        if chosen:
            self.load_run_dir(chosen)

    def start_quick_sweep(self) -> None:
        if self._sweep_worker is not None and self._sweep_worker.isRunning():
            return
        out_dir = Path("replays") / "runs" / "quick_heuristic_vs_random"
        out_dir.mkdir(parents=True, exist_ok=True)
        # Prepare tailer before worker runs so live tailing catches every step
        self.load_run_dir(out_dir)
        self.btn_quick_sweep.setEnabled(False)
        self.btn_quick_sweep.setText("Running Sweep...")
        self._sweep_worker = _SweepWorker(
            ["heuristic_v0", "random", "random", "random"],
            out_dir,
            steps=10,
            games_per_step=20,
            master_seed=42,
            parent=self,
        )
        self._sweep_worker.finished_ok.connect(self._on_sweep_finished)
        self._sweep_worker.failed.connect(self._on_sweep_failed)
        self._sweep_worker.start()

    def _on_sweep_finished(self, run_dir: str) -> None:
        self.btn_quick_sweep.setEnabled(True)
        self.btn_quick_sweep.setText("Run Quick Headless Sweep (200 games)")
        self.refresh_all()

    def _on_sweep_failed(self, err: str) -> None:
        self.btn_quick_sweep.setEnabled(True)
        self.btn_quick_sweep.setText("Run Quick Headless Sweep (200 games)")
        QMessageBox.critical(self, "Headless Sweep Failed", err)

    def _on_live_tail_toggled(self, enabled: bool) -> None:
        if enabled and self._tailer is not None:
            self._poll_timer.start()
        else:
            self._poll_timer.stop()

    def refresh_all(self) -> None:
        if self._tailer is None:
            return
        self._tailer.reset()
        self._loaded_replay_count = 0
        self.poll_updates(force_redraw=True)

    def poll_updates(self, *, force_redraw: bool = False) -> None:
        if self._tailer is None:
            return
        new_recs = self._tailer.poll()
        if not new_recs and not force_redraw:
            return

        records = self._tailer.records
        total_games = sum(r.games_played for r in records)
        run_name = str(self._run_dir) if self._run_dir is not None else "-"
        self.run_info_label.setText(
            f"Run: {run_name}  |  Steps: {len(records)}  |  Total Games: {total_games}"
        )

        self._sync_parameter_combo(records)
        self._redraw_plots()
        self._update_checkpoints_table(records)
        self._update_heatmaps(records)

    def _sync_parameter_combo(self, records: Sequence[MetricsRecord]) -> None:
        keys = sorted({k for r in records for k in r.parameters.keys()})
        current = self.param_combo.currentText()
        existing = [self.param_combo.itemText(i) for i in range(1, self.param_combo.count())]
        if keys != existing:
            self.param_combo.blockSignals(True)
            self.param_combo.clear()
            self.param_combo.addItem("(All Parameters)")
            self.param_combo.addItems(keys)
            idx = self.param_combo.findText(current)
            self.param_combo.setCurrentIndex(idx if idx >= 0 else 0)
            self.param_combo.blockSignals(False)

    def _redraw_plots(self) -> None:
        records = self.records
        self.win_rate_plot.clear()
        self.rating_plot.clear()
        self.dynamics_plot.clear()
        self.param_plot.clear()

        if not records:
            return

        xs = np.array([r.step for r in records], dtype=np.float64)

        # 1. Win Rates & Draw Rate
        win_keys = list(dict.fromkeys(k for r in records for k in r.win_rates.keys()))
        for idx, key in enumerate(win_keys):
            color = SERIES_PALETTE[idx % len(SERIES_PALETTE)]
            ys = np.array([r.win_rates.get(key, np.nan) for r in records], dtype=np.float64)
            self.win_rate_plot.plot(
                xs,
                ys,
                pen=pg.mkPen(color, width=2.2),
                symbol="o",
                symbolSize=5,
                symbolBrush=color,
                name=key,
            )
        draw_ys = np.array([r.draw_rate for r in records], dtype=np.float64)
        self.win_rate_plot.plot(
            xs,
            draw_ys,
            pen=pg.mkPen("#94a3b8", width=1.8, style=Qt.PenStyle.DashLine),
            name="draw",
        )

        # 2. Ratings (mu +/- sigma band)
        rating_keys = list(dict.fromkeys(k for r in records for k in r.ratings.keys()))
        for idx, key in enumerate(rating_keys):
            color = SERIES_PALETTE[idx % len(SERIES_PALETTE)]
            mus = np.array(
                [r.ratings.get(key, {}).get("mu", np.nan) for r in records],
                dtype=np.float64,
            )
            sigmas = np.array(
                [r.ratings.get(key, {}).get("sigma", 0.0) for r in records],
                dtype=np.float64,
            )
            self.rating_plot.plot(
                xs,
                mus,
                pen=pg.mkPen(color, width=2.2),
                symbol="o",
                symbolSize=5,
                symbolBrush=color,
                name=key,
            )
            if np.any(sigmas > 0.0):
                upper = pg.PlotDataItem(xs, mus + sigmas)
                lower = pg.PlotDataItem(xs, mus - sigmas)
                c_fill = pg.mkColor(color)
                c_fill.setAlpha(38)
                band = pg.FillBetweenItem(upper, lower, brush=pg.mkBrush(c_fill))
                self.rating_plot.addItem(band)

        # 3. Game Dynamics
        if self.dynamics_mode_combo.currentIndex() == 0:
            self.dynamics_plot.setLabel("left", "Events / Game")
            for name, attr, color in (
                ("captures/g", "capture_rate", "#05ffa1"),
                ("collisions/g", "collision_rate", "#fb923c"),
                ("duels/g", "duel_rate", "#e879f9"),
            ):
                ys = np.array([getattr(r, attr) for r in records], dtype=np.float64)
                self.dynamics_plot.plot(
                    xs,
                    ys,
                    pen=pg.mkPen(color, width=2.0),
                    symbol="o",
                    symbolSize=4,
                    symbolBrush=color,
                    name=name,
                )
        else:
            self.dynamics_plot.setLabel("left", "Turns")
            ys = np.array([r.avg_turns for r in records], dtype=np.float64)
            self.dynamics_plot.plot(
                xs,
                ys,
                pen=pg.mkPen("#38bdf8", width=2.2),
                symbol="o",
                symbolSize=5,
                symbolBrush="#38bdf8",
                name="avg_turns",
            )

        # 4. Parameter / Weight Evolution
        selected_param = self.param_combo.currentText()
        all_param_keys = sorted({k for r in records for k in r.parameters.keys()})
        keys_to_plot = all_param_keys if selected_param == "(All Parameters)" else [selected_param]
        for idx, key in enumerate(keys_to_plot[:8]):
            ys = np.array([r.parameters.get(key, np.nan) for r in records], dtype=np.float64)
            if np.all(np.isnan(ys)):
                continue
            color = SERIES_PALETTE[idx % len(SERIES_PALETTE)]
            self.param_plot.plot(
                xs,
                ys,
                pen=pg.mkPen(color, width=2.0),
                name=key,
            )

    def _update_checkpoints_table(self, records: Sequence[MetricsRecord]) -> None:
        self.ckpt_table.setRowCount(len(records))
        for row, rec in enumerate(records):
            first_replay = rec.replay_paths[0] if rec.replay_paths else ""
            vals = [
                str(rec.step),
                rec.label,
                str(rec.games_played),
                f"{rec.draw_rate * 100:.1f}%",
                f"{rec.avg_turns:.1f}",
                Path(first_replay).name if first_replay else "-",
            ]
            for col, text in enumerate(vals):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col == 5 and first_replay:
                    item.setData(Qt.ItemDataRole.UserRole, first_replay)
                self.ckpt_table.setItem(row, col, item)

    def _resolve_replay_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if not p.is_absolute() and self._run_dir is not None:
            return self._run_dir / p
        return p

    def _update_heatmaps(self, records: Sequence[MetricsRecord]) -> None:
        replay_files: list[Path] = []
        for rec in records:
            for rp in rec.replay_paths:
                resolved = self._resolve_replay_path(rp)
                if resolved.exists():
                    replay_files.append(resolved)

        if len(replay_files) == self._loaded_replay_count and self._heatmaps:
            return

        # Cap replay aggregation to most recent 40 replays to keep GUI snappy
        recent = replay_files[-40:]
        sessions: list[ReplaySession] = []
        for path in recent:
            try:
                sessions.append(ReplaySession.from_file(path))
            except Exception:
                continue

        self._loaded_replay_count = len(replay_files)
        self._heatmaps = extract_board_heatmaps(sessions)
        self.heatmap_info.setText(f"{len(sessions)} replay(s)")
        self._redraw_heatmap()

    def _redraw_heatmap(self) -> None:
        layer = self.heatmap_combo.currentText()
        mat = self._heatmaps.get(layer)
        if mat is None:
            mat = np.zeros((8, 8), dtype=np.float64)
        # pyqtgraph ImageItem maps axis 0 -> X and axis 1 -> Y, so transpose (y, x) -> (x, y)
        self.heatmap_image.setImage(mat.T, autoLevels=True)
        self.heatmap_image.setRect(0, 0, 8, 8)

    def _on_checkpoint_double_clicked(self, row: int, _col: int) -> None:
        self._emit_replay_for_row(row)

    def _open_selected_replay(self) -> None:
        row = self.ckpt_table.currentRow()
        if row < 0 and self.ckpt_table.rowCount() > 0:
            row = self.ckpt_table.rowCount() - 1
        if row >= 0:
            self._emit_replay_for_row(row)

    def _emit_replay_for_row(self, row: int) -> None:
        item = self.ckpt_table.item(row, 5)
        if item is None:
            return
        raw_path = item.data(Qt.ItemDataRole.UserRole)
        if not raw_path:
            QMessageBox.information(self, "No Replay", "No replay file was saved for this checkpoint.")
            return
        resolved = self._resolve_replay_path(str(raw_path))
        if not resolved.exists():
            QMessageBox.warning(self, "Missing Replay", f"Replay file not found:\n{resolved}")
            return
        self.replay_requested.emit(str(resolved))
