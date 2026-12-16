"""Native desktop research workbench (PySide6 + pyqtgraph) for Blitz Contest."""

from __future__ import annotations

from typing import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Launch the Blitz Contest native desktop workbench."""
    try:
        from blitz_contest.workbench.app import launch_workbench
    except ImportError as exc:
        raise SystemExit(
            "Blitz Contest GUI dependencies are not installed.\n"
            "Install the optional 'gui' extra first:\n"
            "    uv sync --extra gui\n"
            f"(Original import error: {exc})"
        ) from exc
    return launch_workbench(argv)


__all__ = ["main"]
