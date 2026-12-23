"""Detect a shared public host, where one visitor's documents must never be visible to another."""

from __future__ import annotations

import config


def host_is_public(host: str) -> bool:
    h = (host or "").lower().split(":")[0]
    return any(h.endswith(suffix) for suffix in config.PUBLIC_HOST_SUFFIXES)
