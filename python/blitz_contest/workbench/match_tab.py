"""Match & Replay Viewer tab for live on-demand bot matches and replay scrubbing."""

from __future__ import annotations

from pathlib import Path
import random

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from blitz_contest._core import PASS_ACTION, decode_action
from blitz_contest.agents import (
    ActionScore,
    PIECE_NAMES,
    PLAYER_NAMES,
    QUEEN,
    available_agents,
    create_agent,
)
from blitz_contest.logging_io import ReplaySession, TurnSnapshot
from blitz_contest.runner import play_match
from blitz_contest.workbench.board_widget import BoardWidget, PLAYER_COLOR_HEX

MATCH_PRESETS: dict[str, tuple[str, str, str, str]] = {
    "4x HeuristicBotV0 (Original Bots)": (
        "heuristic_v0",
        "heuristic_v0",
        "heuristic_v0",
        "heuristic_v0",
    ),
    "1x HeuristicBotV0 vs 3x Random": (
        "heuristic_v0",
        "random",
        "random",
        "random",
    ),
    "Mixed Heuristics (V0 / Aggr / Def / Rand)": (
        "heuristic_v0",
        "heuristic_aggressive",
        "heuristic_defensive",
        "random",
    ),
    "4x Random": (
        "random",
        "random",
        "random",
        "random",
    ),
}


def _fmt_sq(sq: int) -> str:
    return f"({sq & 7},{sq >> 3})"


def _fmt_action(act: int) -> str:
    if act == PASS_ACTION:
        return "PASS"
    decoded = decode_action(act)
    if decoded is None:
        return "PASS"
    return f"{_fmt_sq(decoded[0])}→{_fmt_sq(decoded[1])}"


def _describe_turn(snap: TurnSnapshot, agent_names: tuple[str, str, str, str]) -> str:
    if snap.turn == 0:
        return "Turn 000 | Initial board layout"

    ap = snap.prev_active_players
    pt = snap.prev_piece_type
    slot_str = (
        f"P{ap[0] + 1} vs P{ap[1] + 1} [{PIECE_NAMES.get(pt, '?')}]"
        if (ap is not None and pt is not None)
        else ""
    )
    move_parts = [f"P{pid + 1}:{_fmt_action(act)}" for pid, act in sorted(snap.submitted_moves.items())]
    event_parts: list[str] = []
    for ev in snap.events:
        etype = ev.get("type")
        if etype == "collision":
            ps = ev["players"]
            event_parts.append(f"COLLISION P{ps[0] + 1}&P{ps[1] + 1}@{_fmt_sq(ev['square'])}")
        elif etype == "duel":
            ps = ev["players"]
            event_parts.append(f"DUEL P{ps[0] + 1}↔P{ps[1] + 1}")
        elif etype == "capture":
            vo = ev["victim_owner"]
            vlabel = "Neutral" if vo < 0 else f"P{vo + 1}"
            vpiece = PIECE_NAMES.get(ev["victim_type"], "?")
            event_parts.append(f"P{ev['attacker'] + 1} x {vlabel} {vpiece}@{_fmt_sq(ev['square'])}")
        elif etype == "elimination":
            event_parts.append(f"ELIMINATED P{ev['player'] + 1}")

    suffix = ""
    if snap.done:
        if snap.winner is not None:
            suffix = f" | WINNER: P{snap.winner + 1} ({agent_names[snap.winner]})"
        else:
            suffix = f" | DRAW ({snap.draw_reason})"

    ev_str = (" | " + ", ".join(event_parts)) if event_parts else ""
    return f"T{snap.turn:03d} | {slot_str} | {' ; '.join(move_parts)}{ev_str}{suffix}"


class MatchViewerTab(QWidget):
    """Interactive Match & Replay Viewer with Live Agent Score Inspector."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._session: ReplaySession | None = None
        self._turn_index: int = 0
        self._seed_rng = random.Random(2026)

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(350)
        self._play_timer.timeout.connect(self._on_timer_tick)

        self._build_ui()
        self.run_live_match(autoplay=False)

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        # --- Left pane: Status banner + 8x8 Board + Playback Controls ---
        left_pane = QWidget()
        left_layout = QVBoxLayout(left_pane)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)

        self.status_banner = QLabel("Ready")
        self.status_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_banner.setStyleSheet(
            "background-color: #141829; border: 1px solid #2b3354; border-radius: 6px; "
            "padding: 8px; font-size: 13px; font-weight: bold; color: #e2e8f0;"
        )
        left_layout.addWidget(self.status_banner)

        self.queens_bar = QLabel("")
        self.queens_bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.queens_bar.setStyleSheet("font-size: 12px; color: #cbd5e1; padding: 2px;")
        left_layout.addWidget(self.queens_bar)

        self.board_widget = BoardWidget()
        left_layout.addWidget(self.board_widget, stretch=1)

        # Timeline scrubber
        scrub_row = QHBoxLayout()
        self.turn_label = QLabel("Turn 0 / 0")
        self.turn_label.setMinimumWidth(95)
        self.timeline_slider = QSlider(Qt.Orientation.Horizontal)
        self.timeline_slider.setMinimum(0)
        self.timeline_slider.setMaximum(0)
        self.timeline_slider.valueChanged.connect(self._on_slider_changed)
        scrub_row.addWidget(self.turn_label)
        scrub_row.addWidget(self.timeline_slider, stretch=1)
        left_layout.addLayout(scrub_row)

        # Transport buttons + speed control
        transport = QHBoxLayout()
        self.btn_start = QPushButton("|<")
        self.btn_prev = QPushButton("< Step")
        self.btn_play = QPushButton("▶ Play")
        self.btn_next = QPushButton("Step >")
        self.btn_end = QPushButton(">|")
        for btn in (self.btn_start, self.btn_prev, self.btn_play, self.btn_next, self.btn_end):
            btn.setMinimumHeight(30)
            transport.addWidget(btn)

        self.btn_start.clicked.connect(lambda: self.seek_turn(0))
        self.btn_prev.clicked.connect(self.step_backward)
        self.btn_play.clicked.connect(self.toggle_play)
        self.btn_next.clicked.connect(self.step_forward)
        self.btn_end.clicked.connect(self.seek_end)

        transport.addSpacing(12)
        transport.addWidget(QLabel("Speed:"))
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(60, 1200)
        self.speed_slider.setValue(350)
        self.speed_slider.setInvertedAppearance(True)
        self.speed_slider.setMaximumWidth(130)
        self.speed_slider.valueChanged.connect(self._on_speed_changed)
        self.speed_label = QLabel("350 ms")
        self.speed_label.setMinimumWidth(54)
        transport.addWidget(self.speed_slider)
        transport.addWidget(self.speed_label)
        left_layout.addLayout(transport)

        splitter.addWidget(left_pane)

        # --- Right pane: Live Match Setup + Agent Inspector + Battle Log ---
        right_pane = QWidget()
        right_layout = QVBoxLayout(right_pane)
        right_layout.setContentsMargins(4, 0, 0, 0)
        right_layout.setSpacing(8)

        # 1. Live Match & Replay Setup
        setup_box = QGroupBox("Live On-Demand Match & Replays")
        setup_form = QFormLayout(setup_box)

        self.preset_combo = QComboBox()
        self.preset_combo.addItems(list(MATCH_PRESETS.keys()))
        self.preset_combo.currentTextChanged.connect(self._apply_preset)
        setup_form.addRow("Preset:", self.preset_combo)

        agents_list = available_agents()
        self.seat_combos: list[QComboBox] = []
        seat_labels = ["P1 (Blue):", "P2 (Red):", "P3 (Green):", "P4 (Yellow):"]
        for i in range(4):
            cb = QComboBox()
            cb.addItems(agents_list)
            idx = cb.findText("heuristic_v0")
            if idx >= 0:
                cb.setCurrentIndex(idx)
            self.seat_combos.append(cb)
            setup_form.addRow(seat_labels[i], cb)

        seed_row = QHBoxLayout()
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2_000_000_000)
        self.seed_spin.setValue(42)
        self.btn_rand_seed = QPushButton("🎲")
        self.btn_rand_seed.setFixedWidth(34)
        self.btn_rand_seed.setToolTip("Pick random seed")
        self.btn_rand_seed.clicked.connect(self._pick_random_seed)
        self.rule_combo = QComboBox()
        self.rule_combo.addItems(["intersection", "union"])
        seed_row.addWidget(self.seed_spin, stretch=1)
        seed_row.addWidget(self.btn_rand_seed)
        seed_row.addWidget(self.rule_combo)
        setup_form.addRow("Seed / Rule:", seed_row)

        action_btns = QHBoxLayout()
        self.btn_run_live = QPushButton("Run Live Match")
        self.btn_run_live.setStyleSheet("font-weight: bold;")
        self.btn_run_live.clicked.connect(lambda: self.run_live_match(autoplay=True))
        self.btn_save_replay = QPushButton("Save Replay")
        self.btn_save_replay.clicked.connect(self.save_replay_dialog)
        self.btn_load_replay = QPushButton("Load Replay")
        self.btn_load_replay.clicked.connect(self.load_replay_dialog)
        action_btns.addWidget(self.btn_run_live)
        action_btns.addWidget(self.btn_save_replay)
        action_btns.addWidget(self.btn_load_replay)
        setup_form.addRow(action_btns)

        right_layout.addWidget(setup_box)

        # 2. Live Agent Inspector
        inspector_box = QGroupBox("Live Agent Inspector (Upcoming Move Scores)")
        inspector_layout = QVBoxLayout(inspector_box)

        insp_controls = QHBoxLayout()
        self.chk_overlay = QCheckBox("Board Score Overlay")
        self.chk_overlay.setChecked(True)
        self.chk_overlay.toggled.connect(self.board_widget.set_show_overlay)
        self.chk_moves = QCheckBox("Move Arrows")
        self.chk_moves.setChecked(True)
        self.chk_moves.toggled.connect(self.board_widget.set_show_moves)
        self.inspector_player_combo = QComboBox()
        self.inspector_player_combo.currentIndexChanged.connect(self._refresh_inspector_only)
        insp_controls.addWidget(self.chk_overlay)
        insp_controls.addWidget(self.chk_moves)
        insp_controls.addWidget(self.inspector_player_combo)
        inspector_layout.addLayout(insp_controls)

        self.score_table = QTableWidget(0, 6)
        self.score_table.setHorizontalHeaderLabels(["Move", "Total", "Capture", "Risk", "Escape", "Center"])
        self.score_table.verticalHeader().setVisible(False)
        self.score_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.score_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        header = self.score_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.score_table.setMaximumHeight(180)
        inspector_layout.addWidget(self.score_table)

        right_layout.addWidget(inspector_box)

        # 3. Battle Log
        log_box = QGroupBox("Battle Log (Click Turn to Jump)")
        log_layout = QVBoxLayout(log_box)
        self.battle_log = QListWidget()
        self.battle_log.currentRowChanged.connect(self._on_log_row_selected)
        log_layout.addWidget(self.battle_log)
        right_layout.addWidget(log_box, stretch=1)

        splitter.addWidget(right_pane)
        splitter.setSizes([640, 440])

    # --- Public control API ---

    @property
    def session(self) -> ReplaySession | None:
        return self._session

    @property
    def turn_index(self) -> int:
        return self._turn_index

    def _apply_preset(self, preset_name: str) -> None:
        specs = MATCH_PRESETS.get(preset_name)
        if specs is None:
            return
        for cb, spec in zip(self.seat_combos, specs):
            idx = cb.findText(spec)
            if idx >= 0:
                cb.setCurrentIndex(idx)

    def _pick_random_seed(self) -> None:
        self.seed_spin.setValue(self._seed_rng.randint(1, 999_999))

    def run_live_match(self, *, autoplay: bool = False) -> None:
        self.pause()
        seed = int(self.seed_spin.value())
        rule = self.rule_combo.currentText()
        agents = [create_agent(cb.currentText(), seed=seed + i) for i, cb in enumerate(self.seat_combos)]
        outcome = play_match(
            agents,
            seed=seed,
            piece_roll_rule=rule,
            record_replay=True,
            capture_snapshots=True,
            capture_scores=True,
        )
        assert outcome.session is not None
        self.load_session(outcome.session, autoplay=autoplay)

    def load_session(self, session: ReplaySession, *, autoplay: bool = False) -> None:
        self.pause()
        self._session = session
        self._turn_index = 0

        self.timeline_slider.blockSignals(True)
        self.timeline_slider.setRange(0, session.num_turns)
        self.timeline_slider.setValue(0)
        self.timeline_slider.blockSignals(False)

        self.battle_log.blockSignals(True)
        self.battle_log.clear()
        for snap in session.snapshots:
            item = QListWidgetItem(_describe_turn(snap, session.agent_names))
            self.battle_log.addItem(item)
        self.battle_log.setCurrentRow(0)
        self.battle_log.blockSignals(False)

        self._render_current_turn()
        if autoplay and session.num_turns > 0:
            self.play()

    def load_replay_file(self, path: str | Path, *, autoplay: bool = False) -> None:
        session = ReplaySession.from_file(path)
        self.load_session(session, autoplay=autoplay)

    def play(self) -> None:
        if self._session is None or self._session.num_turns == 0:
            return
        if self._turn_index >= self._session.num_turns:
            self.seek_turn(0)
        self._play_timer.start()
        self.btn_play.setText("⏸ Pause")

    def pause(self) -> None:
        self._play_timer.stop()
        self.btn_play.setText("▶ Play")

    def toggle_play(self) -> None:
        if self._play_timer.isActive():
            self.pause()
        else:
            self.play()

    def seek_turn(self, index: int) -> None:
        if self._session is None:
            return
        clamped = max(0, min(index, self._session.num_turns))
        if clamped == self._turn_index and self.timeline_slider.value() == clamped:
            return
        self._turn_index = clamped
        self.timeline_slider.blockSignals(True)
        self.timeline_slider.setValue(clamped)
        self.timeline_slider.blockSignals(False)
        self.battle_log.blockSignals(True)
        self.battle_log.setCurrentRow(clamped)
        self.battle_log.blockSignals(False)
        self._render_current_turn()

    def step_forward(self) -> None:
        self.pause()
        self.seek_turn(self._turn_index + 1)

    def step_backward(self) -> None:
        self.pause()
        self.seek_turn(self._turn_index - 1)

    def seek_end(self) -> None:
        self.pause()
        if self._session is not None:
            self.seek_turn(self._session.num_turns)

    # --- Internal UI slots ---

    def _on_timer_tick(self) -> None:
        if self._session is None or self._turn_index >= self._session.num_turns:
            self.pause()
            return
        self.seek_turn(self._turn_index + 1)

    def _on_slider_changed(self, value: int) -> None:
        self.seek_turn(value)

    def _on_log_row_selected(self, row: int) -> None:
        if row >= 0:
            self.seek_turn(row)

    def _on_speed_changed(self, ms: int) -> None:
        self._play_timer.setInterval(ms)
        self.speed_label.setText(f"{ms} ms")

    def _upcoming_scores_map(self) -> dict[int, list[ActionScore]]:
        if self._session is None:
            return {}
        next_idx = self._turn_index + 1
        if next_idx < len(self._session.snapshots):
            return self._session.snapshots[next_idx].agent_scores
        return {}

    def _render_current_turn(self) -> None:
        if self._session is None:
            return
        snap = self._session.snapshot_at(self._turn_index)
        self.turn_label.setText(f"Turn {snap.turn} / {self._session.num_turns}")

        # Status banner
        if snap.done:
            if snap.winner is not None:
                w = snap.winner
                wname = self._session.agent_names[w]
                wcol = PLAYER_COLOR_HEX[w]
                self.status_banner.setText(
                    f"<span style='color:{wcol}'>WINNER: P{w + 1} ({wname})</span> "
                    f"— Seed {self._session.seed} ({self._session.num_turns} turns)"
                )
            else:
                self.status_banner.setText(
                    f"<span style='color:#f59e0b'>DRAW ({snap.draw_reason})</span> "
                    f"— Seed {self._session.seed} ({self._session.num_turns} turns)"
                )
        elif snap.next_active_players is not None and snap.next_piece_type is not None:
            p0, p1 = snap.next_active_players
            pt = PIECE_NAMES.get(snap.next_piece_type, "?").upper()
            c0, c1 = PLAYER_COLOR_HEX[p0], PLAYER_COLOR_HEX[p1]
            self.status_banner.setText(
                f"Next Slot: <span style='color:{c0}'>P{p0 + 1}</span> vs "
                f"<span style='color:{c1}'>P{p1 + 1}</span>  |  "
                f"<span style='color:#f8fafc'>{pt}</span>  (Seed {self._session.seed})"
            )

        # Alive Queens summary bar
        q_parts: list[str] = []
        for pid in range(4):
            q_count = sum(1 for c in snap.cells if c is not None and c[0] == pid and c[1] == QUEEN)
            col = PLAYER_COLOR_HEX[pid] if q_count > 0 else "#475569"
            q_parts.append(
                f"<span style='color:{col}'><b>{PLAYER_NAMES[pid]}</b> ({self._session.agent_names[pid]}): ♕×{q_count}</span>"
            )
        self.queens_bar.setText("  |  ".join(q_parts))

        # Populate inspector player selector for upcoming active players
        scores_map = self._upcoming_scores_map()
        prev_selected = self.inspector_player_combo.currentData()
        self.inspector_player_combo.blockSignals(True)
        self.inspector_player_combo.clear()
        for pid in sorted(scores_map.keys()):
            self.inspector_player_combo.addItem(
                f"P{pid + 1} ({self._session.agent_names[pid]})", userData=pid
            )
        if prev_selected is not None:
            idx = self.inspector_player_combo.findData(prev_selected)
            if idx >= 0:
                self.inspector_player_combo.setCurrentIndex(idx)
        self.inspector_player_combo.blockSignals(False)

        self._refresh_inspector_only()

    def _refresh_inspector_only(self) -> None:
        if self._session is None:
            return
        snap = self._session.snapshot_at(self._turn_index)
        scores_map = self._upcoming_scores_map()
        inspected_pid = self.inspector_player_combo.currentData()
        scores = scores_map.get(inspected_pid, []) if inspected_pid is not None else []

        self.board_widget.set_snapshot(
            snap,
            agent_names=self._session.agent_names,
            overlay_scores=scores,
            overlay_player=inspected_pid,
        )

        top = scores[:12]
        self.score_table.setRowCount(len(top))
        for row, item in enumerate(top):
            comps = item.components
            vals = [
                _fmt_action(item.world_action),
                f"{item.score:.2f}",
                f"{comps.get('capture', 0.0):.1f}",
                f"{comps.get('risk', 0.0) + comps.get('last_queen_lock', 0.0):.1f}",
                f"{comps.get('escape', 0.0):.1f}",
                f"{comps.get('center', 0.0):.2f}",
            ]
            for col, text in enumerate(vals):
                cell = QTableWidgetItem(text)
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.score_table.setItem(row, col, cell)

    def save_replay_dialog(self) -> None:
        if self._session is None:
            return
        default_path = str(Path("replays") / f"match_seed_{self._session.seed}.jsonl")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Deterministic Replay (JSONL)",
            default_path,
            "JSONL Replays (*.jsonl);;All Files (*)",
        )
        if path:
            saved = self._session.save(path)
            QMessageBox.information(self, "Replay Saved", f"Saved deterministic replay to:\n{saved}")

    def load_replay_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Deterministic Replay (JSONL)",
            str(Path("replays")),
            "JSONL Replays (*.jsonl);;All Files (*)",
        )
        if path:
            try:
                self.load_replay_file(path, autoplay=False)
            except Exception as exc:
                QMessageBox.critical(self, "Failed to Load Replay", str(exc))
