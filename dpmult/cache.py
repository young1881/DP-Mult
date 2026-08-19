"""Tiny JSON-file disk cache for expensive, target-independent quantities.

The DP-Mult calibration recomputes, for every (epsilon, delta) run, the same data
statistics and the same f(W) draw curve:

- the L2 radius (a dataset scan),
- the per-coordinate residual variance ``sigma_X_diag`` (a dataset scan),
- the f(W) quantile curve over the sigma grid (many random W draws).

None of these depend on (epsilon, delta) -- only the final feasibility
threshold ``target_f`` does. This cache memoizes them keyed by a descriptor of
their inputs, so a sweep over many budgets pays the cost once and then just
looks up the table. Values must be JSON-serializable (floats / lists).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Optional


def stable_hash(obj: Any) -> str:
    """Deterministic short hash of a JSON-serializable descriptor."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


class DiskCache:
    """File-backed cache. One JSON file per (kind, key) under ``cache_dir``."""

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
            # Corrupt or partially written cache file: treat as a miss.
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
        tmp.replace(path)  # atomic on the same filesystem

    def get_or_compute(
        self, kind: str, key: Any, compute: Callable[[], Any]
    ) -> tuple[Any, bool]:
        """Return (value, hit). On miss, run ``compute``, store, and return it."""
        cached = self.get(kind, key)
        if cached is not None:
            return cached, True
        value = compute()
        self.put(kind, key, value)
        return value, False
