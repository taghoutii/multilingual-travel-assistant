"""Shared fixtures. Tests run offline: outbound socket connections are blocked."""

from __future__ import annotations

import socket
from collections.abc import Iterator
from typing import Any

import pytest

_LOOPBACK = {"127.0.0.1", "::1", "localhost"}
_real_connect = socket.socket.connect


def _guarded_connect(self: socket.socket, address: Any) -> None:
    host = address[0] if isinstance(address, tuple) else address
    if host not in _LOOPBACK:  # asyncio's self-pipe uses loopback on Windows
        raise RuntimeError(f"network access blocked in tests: {address!r}")
    _real_connect(self, address)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
    yield


@pytest.fixture(autouse=True)
def _fresh_pacers(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Each test gets new provider pacers seeded from an empty API log folder."""
    from travel_agent.core import rate_limit

    monkeypatch.setattr(rate_limit, "_PACERS", {})
    empty = tmp_path_factory.mktemp("api_calls")
    monkeypatch.setattr(rate_limit, "api_log_dir", lambda: empty)
