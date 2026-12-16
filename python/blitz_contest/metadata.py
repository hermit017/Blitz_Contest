"""Experiment metadata logging for reproducible Blitz Contest runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tomllib
from typing import Any


@dataclass(frozen=True)
class ExperimentMetadata:
    """Immutable metadata record capturing everything needed to reproduce a run."""

    experiment_name: str
    master_seed: int
    git_commit_sha: str | None
    git_dirty: bool | None
    config_path: str | None
    config_sha256: str | None
    config: dict[str, Any] = field(default_factory=dict)
    timestamp_utc: str = ""
    python_version: str = ""
    platform: str = ""
    package_version: str = "0.1.0"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    def save(self, output_path: str | Path) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")
        return path


def _run_git(args: list[str], cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def get_git_state(repo_dir: str | Path | None = None) -> tuple[str | None, bool | None]:
    """Return ``(commit_sha, is_dirty)`` for the repository, or ``(None, None)``."""
    cwd = Path(repo_dir) if repo_dir is not None else Path.cwd()
    sha = _run_git(["rev-parse", "HEAD"], cwd)
    if sha is None:
        return None, None
    status = _run_git(["status", "--porcelain"], cwd)
    dirty = bool(status) if status is not None else None
    return sha, dirty


def load_config_file(config_path: str | Path) -> tuple[dict[str, Any], str]:
    """Load a TOML or JSON config file and return ``(parsed_dict, sha256_hex)``."""
    path = Path(config_path)
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()

    suffix = path.suffix.lower()
    if suffix == ".toml":
        parsed = tomllib.loads(raw_bytes.decode("utf-8"))
    elif suffix == ".json":
        parsed = json.loads(raw_bytes.decode("utf-8"))
    else:
        raise ValueError(f"Unsupported config format '{suffix}'; expected .toml or .json")

    return parsed, digest


def record_experiment_metadata(
    master_seed: int,
    config_path: str | Path | None = None,
    experiment_name: str | None = None,
    output_path: str | Path | None = None,
    repo_dir: str | Path | None = None,
    extra: dict[str, Any] | None = None,
) -> ExperimentMetadata:
    """Capture git commit, config contents/hash, master seed, and runtime info.

    If ``output_path`` is provided, writes the metadata JSON file to disk.
    """
    config: dict[str, Any] = {}
    config_sha256: str | None = None
    resolved_config_path: str | None = None

    if config_path is not None:
        p = Path(config_path)
        config, config_sha256 = load_config_file(p)
        resolved_config_path = str(p)

    name = (
        experiment_name
        or config.get("experiment", {}).get("name")
        or "unnamed-experiment"
    )
    sha, dirty = get_git_state(repo_dir)

    meta = ExperimentMetadata(
        experiment_name=str(name),
        master_seed=int(master_seed),
        git_commit_sha=sha,
        git_dirty=dirty,
        config_path=resolved_config_path,
        config_sha256=config_sha256,
        config=config,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        extra=dict(extra) if extra else {},
    )

    if output_path is not None:
        meta.save(output_path)

    return meta
