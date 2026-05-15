"""Async stdio MCP client used by the agent process."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from logging_setup import get_logger

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

logger = get_logger(__name__)


def python_exec() -> str:
    return sys.executable


def server_params(env_extra: dict[str, str] | None = None) -> StdioServerParameters:
    py = os.environ.get("PYTHON", python_exec())
    merged = dict(os.environ)
    sep = os.pathsep
    pp = ROOT.as_posix()
    merged["PYTHONPATH"] = pp + sep + merged.get("PYTHONPATH", "").lstrip(sep)
    if env_extra:
        merged.update(env_extra)
    return StdioServerParameters(
        command=py,
        args=["-u", str(ROOT / "mcp_server.py")],
        env=merged,
        cwd=str(ROOT),
    )


async def call_tool_json(session: ClientSession, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Invoke MCP tool; returns parsed JSON plus timing metadata."""
    logger.debug("mcp call → %s args_keys=%s", name, sorted(arguments.keys()))
    t0 = time.perf_counter()
    result = await session.call_tool(name, arguments=arguments)
    latency_ms = int((time.perf_counter() - t0) * 1000)
    is_error = bool(getattr(result, "isError", False))
    structured = getattr(result, "structuredContent", None)
    if structured:
        payload = dict(structured)
        payload["_meta_latency_ms"] = latency_ms
        payload["_meta_is_error"] = is_error
        logger.log(
            logging.WARNING if is_error else logging.DEBUG,
            "mcp done ← %s latency_ms=%s structured_keys=%s error=%s",
            name,
            latency_ms,
            sorted(payload.keys())[:12],
            is_error,
        )
        return payload

    chunks: list[str] = []
    for block in result.content:
        if getattr(block, "type", "") == "text" and getattr(block, "text", None):
            chunks.append(block.text)
    blob = "".join(chunks).strip()
    base: dict[str, Any]
    try:
        base = json.loads(blob) if blob else {}
    except json.JSONDecodeError:
        base = {"raw_text": blob, "parse_error": True}
    base["_meta_latency_ms"] = latency_ms
    base["_meta_is_error"] = is_error
    logger.log(
        logging.WARNING if is_error else logging.DEBUG,
        "mcp done ← %s latency_ms=%s text_keys=%s error=%s",
        name,
        latency_ms,
        sorted(base.keys())[:12],
        is_error,
    )
    return base


def stdio_stack():
    return stdio_client(server_params())
