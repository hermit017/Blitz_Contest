"""Custom 2D Qt widget rendering the 8x8 Blitz Contest board, events, and agent overlays."""

from __future__ import annotations

import math
from typing import Sequence

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from blitz_contest._core import BOARD_SIZE, decode_action
from blitz_contest.agents import ActionScore, BISHOP, PAWN, QUEEN, ROOK, VOID_SQUARES
from blitz_contest.logging_io import TurnSnapshot

PLAYER_COLORS: dict[int, QColor] = {
    0: QColor("#00d2ff"),  # P1 Blue (Bottom)
    1: QColor("#ff2a6d"),  # P2 Red (Left)
    2: QColor("#05ffa1"),  # P3 Green (Top)
    3: QColor("#ffcc00"),  # P4 Yellow (Right)
    -1: QColor("#94a3b8"),  # Neutral Obstacle Pawn
}

PLAYER_COLOR_HEX: dict[int, str] = {
    0: "#00d2ff",
    1: "#ff2a6d",
    2: "#05ffa1",
    3: "#ffcc00",
    -1: "#94a3b8",
}

PIECE_GLYPHS: dict[int, str] = {
    ROOK: "♖",
    BISHOP: "♗",
    QUEEN: "♕",
    PAWN: "♙",
}

PIECE_LETTERS: dict[int, str] = {
    ROOK: "R",
    BISHOP: "B",
    QUEEN: "Q",
    PAWN: "P",
}


class BoardWidget(QWidget):
    """High-contrast 8x8 Blitz Contest board canvas with move arrows and score overlays."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._snapshot: TurnSnapshot | None = None
        self._overlay_scores: list[ActionScore] = []
        self._overlay_player: int | None = None
        self._show_overlay: bool = True
        self._show_moves: bool = True
        self._agent_names: tuple[str, str, str, str] = ("P1", "P2", "P3", "P4")
        self.setMinimumSize(460, 460)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_snapshot(
        self,
        snapshot: TurnSnapshot | None,
        *,
        agent_names: tuple[str, str, str, str] | None = None,
        overlay_scores: Sequence[ActionScore] | None = None,
        overlay_player: int | None = None,
    ) -> None:
        self._snapshot = snapshot
        if agent_names is not None:
            self._agent_names = agent_names
        self._overlay_scores = list(overlay_scores) if overlay_scores else []
        self._overlay_player = overlay_player
        self.update()

    def set_show_overlay(self, enabled: bool) -> None:
        self._show_overlay = bool(enabled)
        self.update()

    def set_show_moves(self, enabled: bool) -> None:
        self._show_moves = bool(enabled)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)

        w = self.width()
        h = self.height()
        painter.fillRect(0, 0, w, h, QColor("#0b0d17"))

        margin = 36
        board_px = max(120, min(w, h) - 2 * margin)
        cell_px = board_px / BOARD_SIZE
        origin_x = (w - board_px) / 2.0
        origin_y = (h - board_px) / 2.0

        self._draw_board_grid(painter, origin_x, origin_y, cell_px)
        self._draw_seat_labels(painter, origin_x, origin_y, board_px)

        if self._snapshot is None:
            painter.end()
            return

        if self._show_overlay and self._overlay_scores:
            self._draw_score_overlay(painter, origin_x, origin_y, cell_px)

        if self._show_moves and self._snapshot.submitted_moves:
            self._draw_submitted_moves(painter, origin_x, origin_y, cell_px)

        self._draw_events(painter, origin_x, origin_y, cell_px)
        self._draw_pieces(painter, origin_x, origin_y, cell_px)

        painter.end()

    def _cell_rect(self, ox: float, oy: float, cell_px: float, sq: int) -> QRectF:
        x = sq & 7
        y = sq >> 3
        return QRectF(ox + x * cell_px, oy + y * cell_px, cell_px, cell_px)

    def _cell_center(self, ox: float, oy: float, cell_px: float, sq: int) -> QPointF:
        r = self._cell_rect(ox, oy, cell_px, sq)
        return r.center()

    def _draw_board_grid(self, painter: QPainter, ox: float, oy: float, cell_px: float) -> None:
        dark = QColor("#15192b")
        light = QColor("#1f2540")
        void_bg = QColor("#090b12")
        grid_pen = QPen(QColor("#2b3354"), 1.0)
        void_pen = QPen(QColor("#252a3f"), 1.0, Qt.PenStyle.DashLine)

        for y in range(BOARD_SIZE):
            for x in range(BOARD_SIZE):
                sq = y * BOARD_SIZE + x
                rect = QRectF(ox + x * cell_px, oy + y * cell_px, cell_px, cell_px)
                if sq in VOID_SQUARES:
                    painter.fillRect(rect, void_bg)
                    painter.setPen(void_pen)
                    painter.drawLine(rect.topLeft(), rect.bottomRight())
                    painter.drawLine(rect.topRight(), rect.bottomLeft())
                else:
                    painter.fillRect(rect, light if (x + y) % 2 == 0 else dark)
                    painter.setPen(grid_pen)
                    painter.drawRect(rect)

        # Subtle coordinate ticks (0..7)
        coord_font = QFont("Monospace", max(7, int(cell_px * 0.16)))
        painter.setFont(coord_font)
        painter.setPen(QColor("#59658a"))
        for i in range(BOARD_SIZE):
            painter.drawText(
                QRectF(ox + i * cell_px, oy - 16, cell_px, 14),
                Qt.AlignmentFlag.AlignCenter,
                str(i),
            )
            painter.drawText(
                QRectF(ox - 18, oy + i * cell_px, 14, cell_px),
                Qt.AlignmentFlag.AlignCenter,
                str(i),
            )

        # Outer frame
        painter.setPen(QPen(QColor("#384470"), 2.0))
        painter.drawRect(QRectF(ox, oy, cell_px * BOARD_SIZE, cell_px * BOARD_SIZE))

    def _draw_seat_labels(self, painter: QPainter, ox: float, oy: float, board_px: float) -> None:
        snap = self._snapshot
        active_set = set(snap.next_active_players) if (snap and snap.next_active_players) else set()
        alive_set = set(snap.alive_players) if snap else {0, 1, 2, 3}

        label_font = QFont("Sans", 9, QFont.Weight.Bold)
        painter.setFont(label_font)

        # Seat 0 = Bottom, 1 = Left, 2 = Top, 3 = Right
        specs = [
            (0, QRectF(ox, oy + board_px + 14, board_px, 20), 0.0),
            (2, QRectF(ox, oy - 34, board_px, 18), 0.0),
        ]
        for pid, rect, _ in specs:
            color = QColor(PLAYER_COLORS[pid])
            if pid not in alive_set:
                color.setAlpha(75)
            prefix = "▶ " if pid in active_set else ""
            painter.setPen(color)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, f"{prefix}P{pid + 1}: {self._agent_names[pid]}")

        # Left (P2) & Right (P4) rotated labels
        for pid, tx, ty, rot in (
            (1, ox - 26, oy + board_px / 2.0, -90.0),
            (3, ox + board_px + 26, oy + board_px / 2.0, 90.0),
        ):
            painter.save()
            painter.translate(tx, ty)
            painter.rotate(rot)
            color = QColor(PLAYER_COLORS[pid])
            if pid not in alive_set:
                color.setAlpha(75)
            prefix = "▶ " if pid in active_set else ""
            painter.setPen(color)
            painter.drawText(
                QRectF(-board_px / 2.0, -10, board_px, 20),
                Qt.AlignmentFlag.AlignCenter,
                f"{prefix}P{pid + 1}: {self._agent_names[pid]}",
            )
            painter.restore()

    def _draw_score_overlay(self, painter: QPainter, ox: float, oy: float, cell_px: float) -> None:
        best_by_dest: dict[int, float] = {}
        for item in self._overlay_scores:
            if item.to_sq is None:
                continue
            prev = best_by_dest.get(item.to_sq)
            if prev is None or item.score > prev:
                best_by_dest[item.to_sq] = item.score

        if not best_by_dest:
            return

        vals = list(best_by_dest.values())
        vmin = min(vals)
        vmax = max(vals)
        span = vmax - vmin if vmax > vmin else 1.0

        base_color = PLAYER_COLORS.get(self._overlay_player if self._overlay_player is not None else 0, QColor("#38bdf8"))
        score_font = QFont("Monospace", max(7, int(cell_px * 0.16)), QFont.Weight.Bold)
        painter.setFont(score_font)

        for sq, val in best_by_dest.items():
            norm = (val - vmin) / span if vmax > vmin else 0.7
            fill = QColor(base_color)
            if val < -1000.0:
                fill = QColor("#ef4444")
                fill.setAlpha(90)
            else:
                fill.setAlpha(int(28 + norm * 110))
            rect = self._cell_rect(ox, oy, cell_px, sq).adjusted(2, 2, -2, -2)
            painter.fillRect(rect, fill)

            # Label top scores subtly in corner of square
            if norm >= 0.72 or val == vmax:
                painter.setPen(QColor("#f8fafc"))
                label = f"{val:.1f}" if abs(val) < 100 else f"{val:.0f}"
                painter.drawText(rect.adjusted(2, 1, -2, -1), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight, label)

    def _draw_submitted_moves(self, painter: QPainter, ox: float, oy: float, cell_px: float) -> None:
        assert self._snapshot is not None
        for pid, act in self._snapshot.submitted_moves.items():
            decoded = decode_action(act)
            if decoded is None:
                continue
            from_sq, to_sq = decoded
            p1 = self._cell_center(ox, oy, cell_px, from_sq)
            p2 = self._cell_center(ox, oy, cell_px, to_sq)
            color = QColor(PLAYER_COLORS.get(pid, QColor("#ffffff")))
            color.setAlpha(210)

            # Origin highlight
            origin_rect = self._cell_rect(ox, oy, cell_px, from_sq).adjusted(3, 3, -3, -3)
            painter.setPen(QPen(color, 1.8, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(origin_rect, 4, 4)

            # Arrow shaft
            dx = p2.x() - p1.x()
            dy = p2.y() - p1.y()
            dist = math.hypot(dx, dy)
            if dist < 1.0:
                continue
            ux, uy = dx / dist, dy / dist
            start = QPointF(p1.x() + ux * cell_px * 0.18, p1.y() + uy * cell_px * 0.18)
            end = QPointF(p2.x() - ux * cell_px * 0.24, p2.y() - uy * cell_px * 0.24)

            painter.setPen(QPen(color, max(2.2, cell_px * 0.06), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(start, end)

            # Arrowhead
            head_len = max(8.0, cell_px * 0.22)
            head_w = head_len * 0.52
            left = QPointF(
                end.x() - ux * head_len - uy * head_w,
                end.y() - uy * head_len + ux * head_w,
            )
            right = QPointF(
                end.x() - ux * head_len + uy * head_w,
                end.y() - uy * head_len - ux * head_w,
            )
            painter.setBrush(QBrush(color))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPolygon(QPolygonF([end, left, right]))

    def _draw_events(self, painter: QPainter, ox: float, oy: float, cell_px: float) -> None:
        assert self._snapshot is not None
        for ev in self._snapshot.events:
            etype = ev.get("type")
            if etype == "collision":
                sq = int(ev["square"])
                rect = self._cell_rect(ox, oy, cell_px, sq).adjusted(4, 4, -4, -4)
                painter.setPen(QPen(QColor("#fb923c"), 3.0))
                painter.setBrush(QColor(251, 146, 60, 60))
                painter.drawEllipse(rect)
            elif etype == "duel":
                for sq in ev["squares"]:
                    rect = self._cell_rect(ox, oy, cell_px, int(sq)).adjusted(4, 4, -4, -4)
                    painter.setPen(QPen(QColor("#e879f9"), 3.0))
                    painter.setBrush(QColor(232, 121, 249, 60))
                    painter.drawEllipse(rect)
            elif etype == "capture":
                sq = int(ev["square"])
                rect = self._cell_rect(ox, oy, cell_px, sq).adjusted(4, 4, -4, -4)
                painter.setPen(QPen(QColor("#f43f5e"), 2.5))
                painter.setBrush(QColor(244, 63, 94, 45))
                painter.drawRoundedRect(rect, 6, 6)

    def _draw_pieces(self, painter: QPainter, ox: float, oy: float, cell_px: float) -> None:
        assert self._snapshot is not None
        next_active = set(self._snapshot.next_active_players or ())
        next_pt = self._snapshot.next_piece_type

        glyph_font = QFont("DejaVu Sans", max(12, int(cell_px * 0.44)), QFont.Weight.Bold)
        badge_font = QFont("Monospace", max(7, int(cell_px * 0.16)), QFont.Weight.Bold)

        for sq, cell in enumerate(self._snapshot.cells):
            if cell is None:
                continue
            owner, piece_type = cell
            rect = self._cell_rect(ox, oy, cell_px, sq)
            color = PLAYER_COLORS.get(owner, QColor("#e2e8f0"))

            # Highlight pieces eligible to move in the upcoming slot roll
            is_ready = owner in next_active and piece_type == next_pt and not self._snapshot.done
            if is_ready:
                glow_rect = rect.adjusted(3, 3, -3, -3)
                glow_color = QColor(color)
                glow_color.setAlpha(70)
                painter.setPen(QPen(color, 2.2))
                painter.setBrush(QBrush(glow_color))
                painter.drawRoundedRect(glow_rect, 8, 8)

            # Piece token circle
            pad = cell_px * 0.13
            token_rect = rect.adjusted(pad, pad, -pad, -pad)
            fill = QColor(color)
            fill.setAlpha(45 if owner >= 0 else 55)
            painter.setBrush(QBrush(fill))
            painter.setPen(QPen(color, 2.4 if piece_type == QUEEN else 1.8))
            painter.drawEllipse(token_rect)

            # Inner crown ring for Queens so they stand out immediately
            if piece_type == QUEEN:
                inner = token_rect.adjusted(3.5, 3.5, -3.5, -3.5)
                inner_pen = QPen(QColor("#ffffff"), 1.1, Qt.PenStyle.DotLine)
                painter.setPen(inner_pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(inner)

            # Glyph
            painter.setFont(glyph_font)
            painter.setPen(color.lighter(125) if owner >= 0 else QColor("#cbd5e1"))
            painter.drawText(token_rect, Qt.AlignmentFlag.AlignCenter, PIECE_GLYPHS.get(piece_type, "?"))

            # Tiny corner letter for unambiguous reading regardless of font
            painter.setFont(badge_font)
            painter.setPen(QColor("#e2e8f0"))
            painter.drawText(
                rect.adjusted(3, 0, -4, -2),
                Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight,
                PIECE_LETTERS.get(piece_type, ""),
            )
