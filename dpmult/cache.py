"""Tiny JSON-file disk cache for dataset-level quantities such as mean L2 norm."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Optional


def stable_hash(obj: Any) -> str:
    """Deterministic short SHA-256 hash of a JSON-serializable descriptor."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


class DiskCache:
    """File-backed cache storing one JSON record per (kind, key) under ``cache_dir``."""

    def __init__(self, cache_dir: str | Path | None, enabled: bool = True) -> None:
        self.enabled = bool(enabled) and cache_dir is not None
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None

    def _path(self, kind: str, key: Any) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / kind / f"{stable_hash(key)}.json"

    def get(self, kind: str, key: Any) -> Optional[Any]:
        if not self.enabled:
            return None
        path = self._path(kind, key)
        if not path.exists():
            return None
        try:
            with path.open("r", encoding="utf-8") as f:
                record = json.load(f)
        except (json.JSONDecodeError, OSError):
            return None
        if not isinstance(record, dict) or "value" not in record:
            return None
        return record["value"]

    def put(self, kind: str, key: Any, value: Any) -> None:
        if not self.enabled:
            return
        path = self._path(kind, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump({"key": key, "value": value}, f)
        tmp.replace(path)

    def get_or_compute(self, kind: str, key: Any, compute: Callable[[], Any]) -> tuple[Any, bool]:
        """Return ``(value, cache_hit)``."""
        cached = self.get(kind, key)
        if cached is not None:
            return cached, True
        value = compute()
        self.put(kind, key, value)
        return value, False
