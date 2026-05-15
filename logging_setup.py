"""Centralized logging configuration.

All entry points (`app.py`, `mcp_server.py`, agent worker thread) call
``configure_logging`` once at startup. Logs land in three places:

* console (INFO and above) — for live tail in the terminal,
* ``logs/<role>.log`` — per-role rolling file (5 MB × 5 backups) capturing the
  full history across runs at DEBUG level. Each role uses a distinct filename
  so concurrent processes (Streamlit app + MCP subprocess) never contend on the
  same handle on Windows,
* ``logs/run-<UTC timestamp>-<role>-<pid>.log`` — per-process file so a single
  session can be inspected without grep-spelunking the rolled archive.

Helper :func:`log_event` is used by ``agent.py`` to mirror every
``AgentActivityRecord`` (tool starts/finishes, LLM calls, errors,
phase changes) into the persistent log alongside its structured detail.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"

_CONFIGURED = False
_RUN_LOG_PATH: Path | None = None

_KIND_LEVEL: dict[str, int] = {
    "phase": logging.INFO,
    "llm_started": logging.INFO,
    "llm_finished": logging.INFO,
    "decision": logging.INFO,
    "tool_started": logging.INFO,
    "tool_finished": logging.INFO,
    "tool_error": logging.WARNING,
    "knowledge": logging.DEBUG,
    "gap": logging.DEBUG,
    "confidence": logging.DEBUG,
    "fallback": logging.WARNING,
    "synthesis": logging.INFO,
    "complete": logging.INFO,
    "error": logging.ERROR,
}


def _ensure_log_dir() -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    return LOG_DIR


def _build_formatter() -> logging.Formatter:
    return logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )


def configure_logging(role: str = "app") -> Path:
    """Configure root logging once. Safe to call from every entry point.

    Args:
        role: short tag (``"app"``, ``"mcp"``, ``"agent"``) used to name the
            per-run log file so concurrent subprocesses don't fight over a file.

    Returns:
        The path of the per-run log file for this process.
    """
    global _CONFIGURED, _RUN_LOG_PATH

    if _CONFIGURED and _RUN_LOG_PATH is not None:
        return _RUN_LOG_PATH

    _ensure_log_dir()
    formatter = _build_formatter()
    root = logging.getLogger()

    desired_level_name = (os.getenv("LOG_LEVEL", "DEBUG") or "DEBUG").upper()
    root.setLevel(getattr(logging, desired_level_name, logging.DEBUG))

    # Drop pre-existing handlers (e.g. from logging.basicConfig calls).
    for handler in list(root.handlers):
        root.removeHandler(handler)

    console = logging.StreamHandler(stream=sys.stderr)
    console.setLevel(
        getattr(logging, (os.getenv("LOG_CONSOLE_LEVEL", "INFO") or "INFO").upper(), logging.INFO)
    )
    console.setFormatter(formatter)
    root.addHandler(console)

    rolling_path = LOG_DIR / f"{role}.log"
    rolling = logging.handlers.RotatingFileHandler(
        rolling_path,
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    rolling.setLevel(logging.DEBUG)
    rolling.setFormatter(formatter)
    root.addHandler(rolling)

    stamp = datetime.utcnow().strftime("%Y%m%d-%H%M%SZ")
    pid = os.getpid()
    run_path = LOG_DIR / f"run-{stamp}-{role}-{pid}.log"
    run = logging.FileHandler(run_path, encoding="utf-8")
    run.setLevel(logging.DEBUG)
    run.setFormatter(formatter)
    root.addHandler(run)

    # Tame chatty third-party libs so signal is preserved on console.
    for noisy in ("httpx", "httpcore", "urllib3", "openai", "google", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True
    _RUN_LOG_PATH = run_path

    root.info(
        "Logging initialized — role=%s pid=%s rolling=%s run=%s",
        role,
        pid,
        rolling_path,
        run_path,
    )
    return run_path


def get_logger(name: str) -> logging.Logger:
    """Lazy accessor so callers don't have to remember to call configure first."""
    if not _CONFIGURED:
        configure_logging(role=os.getenv("LOG_ROLE", "lib"))
    return logging.getLogger(name)


def current_run_log() -> Path | None:
    return _RUN_LOG_PATH


def log_event(
    logger: logging.Logger,
    *,
    kind: str,
    turn: int,
    title: str,
    summary: str,
    detail: dict[str, Any] | None = None,
) -> None:
    """Persist an ``AgentActivityRecord`` to the log file at a kind-appropriate level."""
    level = _KIND_LEVEL.get(kind, logging.INFO)
    detail_blob = ""
    if detail:
        try:
            detail_blob = " | detail=" + json.dumps(detail, default=str, ensure_ascii=False)
        except (TypeError, ValueError):
            detail_blob = f" | detail={detail!r}"
    logger.log(
        level,
        "[t%02d] %-15s %s — %s%s",
        turn,
        kind,
        title,
        summary,
        detail_blob,
    )
