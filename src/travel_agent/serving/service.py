"""One chat turn, shared by the API and the UI.

- Sessions expire lazily: before each turn, sessions idle for more than
  `serving.session_idle_minutes` are dropped, and the least recently used ones beyond
  `serving.max_sessions` (no background task).
- One lock per session: two messages of the same conversation never run at the same time;
  different conversations run concurrently.
- Graceful errors: the pipeline already turns a failing or slow stage into the polite
  "service unavailable" reply; anything that still escapes is caught here the same way, so a
  turn never fails.
- Turn log: each turn (session_id, message, reply, language, trace) is appended to
  `serving.turn_log.path` when `serving.turn_log.enabled`.
"""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from pathlib import Path

from travel_agent.core.config import PROJECT_ROOT, ServingSettings
from travel_agent.core.jsonl import append_jsonl
from travel_agent.core.logging_setup import get_logger
from travel_agent.pipeline.context import StageTrace, TurnResponse
from travel_agent.pipeline.pipeline import Pipeline, new_session_id

logger = get_logger("serving")


class ChatService:
    def __init__(
        self, pipeline: Pipeline, settings: ServingSettings, root: Path = PROJECT_ROOT
    ) -> None:
        self.pipeline = pipeline
        self.settings = settings
        self._locks: dict[str, asyncio.Lock] = {}
        log = settings.turn_log
        self.turn_log_path: Path | None = root / log.path if log.enabled else None

    @staticmethod
    def new_session() -> str:
        return new_session_id()

    @property
    def session_count(self) -> int:
        return len(self.pipeline.deps.store)

    async def chat(self, session_id: str, message: str) -> TurnResponse:
        self._expire(session_id)
        lock = self._locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            start = time.perf_counter()
            try:
                response = await self.pipeline.run_turn(session_id, message)
            except Exception as error:  # last resort: run_turn already catches stage errors
                logger.exception("turn_failed", extra={"stage": "pipeline", "status": "error"})
                response = self._error_response(session_id, error, start)
            self._log_turn(session_id, message, response)
        return response

    def reset(self, session_id: str) -> None:
        self.pipeline.reset(session_id)
        lock = self._locks.get(session_id)
        if lock is not None and not lock.locked():
            del self._locks[session_id]

    def _expire(self, incoming: str) -> None:
        busy = {sid for sid, lock in self._locks.items() if lock.locked()}
        store = self.pipeline.deps.store
        dropped = store.prune(
            self.settings.session_idle_minutes * 60,
            self.settings.max_sessions,
            incoming=incoming,
            keep=busy,
        )
        if dropped:
            logger.info("sessions_expired", extra={"status": f"dropped {len(dropped)}"})
        for sid in list(self._locks):  # locks of sessions that no longer exist
            if sid != incoming and sid not in busy and sid not in store:
                del self._locks[sid]

    def _error_response(self, session_id: str, error: Exception, start: float) -> TurnResponse:
        deps = self.pipeline.deps
        lang = deps.store.load(session_id).lang or "en"
        entry = StageTrace(
            stage="pipeline",
            status="error",
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
            details={"error": f"{type(error).__name__}: {error}"},
        )
        return TurnResponse(
            answer=deps.templates.service_unavailable[lang], language=lang, trace=[entry]
        )

    def _log_turn(self, session_id: str, message: str, response: TurnResponse) -> None:
        if self.turn_log_path is None:
            return
        row = {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "session_id": session_id,
            "message": message,
            "reply": response.answer,
            "language": response.language,
            "trace": [entry.model_dump(mode="json") for entry in response.trace],
        }
        try:
            append_jsonl(self.turn_log_path, row)
        except OSError as error:  # the log must never break a turn
            logger.warning("turn_log_failed", extra={"status": str(error)})
