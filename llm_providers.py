"""Unified structured LLM access (OpenAI + Gemini) with traces and retries."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Literal, Protocol, TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from pydantic_models import AgentTrace

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def _missing_field_hint(model_cls: type[BaseModel], err: ValidationError) -> str:
    missing = sorted(
        {".".join(str(p) for p in e.get("loc", ())) for e in err.errors() if e.get("type") == "missing"}
    )
    keys = sorted(model_cls.model_json_schema().get("properties", {}).keys())
    return (
        "Your previous response was rejected because it was missing required fields: "
        f"{missing or '[unspecified]'}. "
        "Re-emit ONE complete JSON object that contains EVERY top-level key from the schema "
        f"({keys}). Do not nest, do not omit fields, do not include prose outside JSON."
    )

def _resolved_openai_model(explicit: str | None) -> str:
    if explicit:
        return explicit
    return (os.getenv("OPENAI_MODEL", "gpt-4o-mini") or "gpt-4o-mini").strip()


def _resolved_gemini_model(explicit: str | None) -> str:
    if explicit:
        return explicit
    return (
        os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite").strip() or "gemini-3.1-flash-lite"
    )


class GeminiRateLimitWindowExceeded(Exception):
    """Local RPM budget exhausted for Gemini; callers should fall back to OpenAI if available."""


def _gemini_max_rpm() -> int:
    raw = os.getenv("GEMINI_MAX_RPM", "15").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 15


def _gemini_rpm_window_sec() -> float:
    raw = os.getenv("GEMINI_RPM_WINDOW_SEC", "60").strip()
    try:
        return max(1.0, float(raw))
    except ValueError:
        return 60.0


def _gemini_rpm_sqlite_path() -> Path:
    raw = os.getenv("GEMINI_RPM_SQLITE_PATH", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path(tempfile.gettempdir()) / "school_ai_assignment5_gemini_rpm.sqlite3"


def try_reserve_gemini_slot() -> bool:
    """Reserve one Gemini request slot for the rolling window (SQLite, shared across processes).

    Returns False when GEMINI_MAX_RPM requests are already recorded in the window.
    On sqlite failure, logs and returns True (fail-open) so the app keeps working.
    """
    max_rpm = _gemini_max_rpm()
    window = _gemini_rpm_window_sec()
    db_path = _gemini_rpm_sqlite_path()
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), timeout=15.0)
    except sqlite3.Error as e:
        logger.warning("Gemini RPM tracker could not open sqlite (%s); skipping RPM gate", e)
        return True
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS gemini_req (ts REAL NOT NULL)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_gemini_req_ts ON gemini_req(ts)")
        cutoff = time.time() - window
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DELETE FROM gemini_req WHERE ts < ?", (cutoff,))
        row = conn.execute("SELECT COUNT(*) FROM gemini_req").fetchone()
        n = int(row[0]) if row else 0
        if n >= max_rpm:
            conn.rollback()
            return False
        conn.execute("INSERT INTO gemini_req(ts) VALUES (?)", (time.time(),))
        conn.commit()
        return True
    except sqlite3.Error as e:
        logger.warning("Gemini RPM tracker sqlite error (%s); skipping RPM gate", e)
        try:
            conn.rollback()
        except sqlite3.Error:
            pass
        return True
    finally:
        conn.close()


def _is_gemini_http_429(exc: BaseException) -> bool:
    try:
        from google.genai import errors as genai_errors
    except ImportError:
        return False
    return isinstance(exc, genai_errors.ClientError) and getattr(exc, "code", None) == 429


class LLMProvider(Protocol):
    name: Literal["gemini", "openai"]

    def structured_call(
        self,
        response_model: type[T],
        system: str,
        user: str,
        purpose: str,
        turn: int,
        tools_schema_note: str | None = None,
    ) -> tuple[T, AgentTrace]: ...


class OpenAIProvider(LLMProvider):
    name: Literal["openai"] = "openai"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY is not set.")
        self._client = OpenAI(api_key=key)
        self._model = _resolved_openai_model(model)

    def structured_call(
        self,
        response_model: type[T],
        system: str,
        user: str,
        purpose: str,
        turn: int,
        tools_schema_note: str | None = None,
    ) -> tuple[T, AgentTrace]:
        import datetime as dt_mod

        schema = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        extra = f"\n\nRespond with ONLY valid JSON satisfying this schema:\n{schema}"
        if tools_schema_note:
            extra += f"\n\n{tools_schema_note}"
        t0 = time.perf_counter()
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system + extra},
            {"role": "user", "content": user},
        ]
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content or "{}"
        try:
            parsed = response_model.model_validate_json(raw)
        except ValidationError as ve:
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": _missing_field_hint(response_model, ve)})
            resp = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content or "{}"
            parsed = response_model.model_validate_json(raw)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        usage = getattr(resp, "usage", None)
        pt = getattr(usage, "prompt_tokens", None) if usage else None
        ct = getattr(usage, "completion_tokens", None) if usage else None
        trace = AgentTrace(
            turn=turn,
            provider="openai",
            model=self._model,
            purpose=purpose,
            latency_ms=latency_ms,
            prompt_tokens=int(pt) if pt is not None else None,
            completion_tokens=int(ct) if ct is not None else None,
            timestamp=dt_mod.datetime.utcnow(),
        )
        return parsed, trace


class GeminiProvider(LLMProvider):
    name: Literal["gemini"] = "gemini"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        from google import genai
        from google.genai import types as genai_types

        key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("GOOGLE_API_KEY/GEMINI_API_KEY is not set.")
        self._client = genai.Client(api_key=key)
        self._model = _resolved_gemini_model(model)
        self._types = genai_types

    def structured_call(
        self,
        response_model: type[T],
        system: str,
        user: str,
        purpose: str,
        turn: int,
        tools_schema_note: str | None = None,
    ) -> tuple[T, AgentTrace]:
        import datetime as dt_mod

        schema_txt = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        full_system = (
            system
            + "\nRespond with ONLY valid JSON that satisfies this JSON Schema "
            "(no prose outside JSON):\n"
            + schema_txt
        )
        cfg = self._types.GenerateContentConfig(
            temperature=0.2,
            system_instruction=full_system,
            response_mime_type="application/json",
        )
        if not try_reserve_gemini_slot():
            raise GeminiRateLimitWindowExceeded(
                f"Gemini RPM limit ({_gemini_max_rpm()} requests per {_gemini_rpm_window_sec():.0f}s) reached."
            )
        t0 = time.perf_counter()
        combined_user = user + (("\n\n" + tools_schema_note) if tools_schema_note else "")
        resp = self._client.models.generate_content(
            model=self._model,
            contents=combined_user,
            config=cfg,
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)
        text = getattr(resp, "text", None) or "{}"
        um = getattr(resp, "usage_metadata", None)
        pt = getattr(um, "prompt_token_count", None) if um else None
        ct = getattr(um, "candidates_token_count", None) if um else None
        try:
            parsed = response_model.model_validate_json(text.strip())
        except ValidationError as ve:
            if not try_reserve_gemini_slot():
                raise GeminiRateLimitWindowExceeded(
                    f"Gemini RPM limit ({_gemini_max_rpm()} requests per {_gemini_rpm_window_sec():.0f}s) reached."
                )
            retry_user = (
                combined_user
                + "\n\nYour previous reply was: "
                + text.strip()[:1500]
                + "\n\n"
                + _missing_field_hint(response_model, ve)
            )
            resp = self._client.models.generate_content(
                model=self._model,
                contents=retry_user,
                config=cfg,
            )
            text = getattr(resp, "text", None) or "{}"
            parsed = response_model.model_validate_json(text.strip())
        trace = AgentTrace(
            turn=turn,
            provider="gemini",
            model=self._model,
            purpose=purpose,
            latency_ms=latency_ms,
            prompt_tokens=int(pt) if pt is not None else None,
            completion_tokens=int(ct) if ct is not None else None,
            timestamp=dt_mod.datetime.utcnow(),
        )
        return parsed, trace


def _fallback_trace(
    turn: int, provider_name: Literal["gemini", "openai"], model: str, purpose: str
) -> AgentTrace:
    import datetime as dt_mod

    return AgentTrace(
        turn=turn,
        provider=provider_name,
        model=model,
        purpose=f"{purpose}:fallback",
        latency_ms=0,
        prompt_tokens=None,
        completion_tokens=None,
        timestamp=dt_mod.datetime.utcnow(),
    )


class ResilientProvider:
    """Primary provider chosen by AgentDecision.provider_choice with cross-fallback."""

    def __init__(self, gemini: GeminiProvider | None, openai: OpenAIProvider | None):
        self._gemini = gemini
        self._openai = openai

    def _pick(
        self,
        pref: Literal["gemini", "openai"],
    ) -> tuple[LLMProvider, LLMProvider | None]:
        primary: LLMProvider | None = self._gemini if pref == "gemini" else self._openai
        secondary: LLMProvider | None = self._openai if pref == "gemini" else self._gemini
        if primary is None:
            primary, secondary = secondary, None
        if primary is None:
            raise RuntimeError("No LLM providers configured — set OPENAI_API_KEY or GOOGLE_API_KEY.")
        return primary, secondary

    def structured_call(
        self,
        response_model: type[T],
        system: str,
        user: str,
        purpose: str,
        turn: int,
        pref: Literal["gemini", "openai"],
        tools_schema_note: str | None = None,
    ) -> tuple[T, AgentTrace, list[AgentTrace]]:
        primary, secondary = self._pick(pref)
        traces: list[AgentTrace] = []

        def _retry_primary(exc: BaseException) -> bool:
            if primary.name != "gemini":
                return True
            if isinstance(exc, GeminiRateLimitWindowExceeded):
                return False
            if _is_gemini_http_429(exc):
                return False
            return True

        try:
            @retry(
                stop=stop_after_attempt(2),
                wait=wait_exponential(multiplier=1, min=1, max=8),
                retry=retry_if_exception(_retry_primary),
                reraise=True,
            )
            def _prim() -> tuple[T, AgentTrace]:
                return primary.structured_call(
                    response_model, system, user, purpose, turn, tools_schema_note
                )

            out, tr = _prim()
            traces.append(tr)
            return out, tr, traces
        except Exception as e:
            if primary.name == "gemini" and _is_gemini_http_429(e):
                logger.warning(
                    "Gemini returned HTTP 429; routing to OpenAI if configured (%s)", e
                )
            elif isinstance(e, GeminiRateLimitWindowExceeded):
                logger.warning(
                    "Gemini skipped (local RPM cap %s/%ss); routing to OpenAI if configured",
                    _gemini_max_rpm(),
                    int(_gemini_rpm_window_sec()),
                )
            else:
                logger.warning("Primary provider failed (%s): %s", primary.name, e)
            traces.append(_fallback_trace(turn, primary.name, getattr(primary, "_model", "?"), purpose))
            if secondary is None:
                raise
            out2, tr2 = secondary.structured_call(
                response_model, system, user, purpose, turn, tools_schema_note
            )
            traces.append(tr2)
            return out2, tr2, traces


def build_resilient_provider() -> ResilientProvider:
    gemini: GeminiProvider | None = None
    openai: OpenAIProvider | None = None
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        try:
            gemini = GeminiProvider()
        except ValueError:
            gemini = None
    if os.getenv("OPENAI_API_KEY"):
        try:
            openai = OpenAIProvider()
        except ValueError:
            openai = None
    return ResilientProvider(gemini=gemini, openai=openai)


def get_tool_llm() -> ResilientProvider:
    """Shared provider for MCP tool implementations (server subprocess)."""
    return build_resilient_provider()
