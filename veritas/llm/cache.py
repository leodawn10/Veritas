"""Content-addressed disk cache for LLM calls.

Every call is keyed by `sha256(model + prompt + params)`, so re-running an eval
costs nothing and returns byte-identical text. This is what makes the extraction
stage reproducible: without it, the same corpus yields a slightly different
claim set on every run and no metric is comparable to the one before it.
"""

import hashlib
import json
from pathlib import Path
from typing import Any


def cache_key(model: str, prompt: str, params: dict[str, Any]) -> str:
    """Stable key over the full request. `params` is canonicalized before hashing."""
    payload = json.dumps(
        {"model": model, "prompt": prompt, "params": params},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class DiskCache:
    """A sharded JSON file store. Sharding keeps directory listings usable at 100k+ entries."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            # A truncated entry (interrupted write) is a miss, not a crash.
            return None
        return loaded

    def put(self, key: str, value: dict[str, Any]) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write-then-rename so a crash mid-write cannot leave a partial entry
        # that a later run would read as a valid response.
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(value, sort_keys=True, ensure_ascii=False), encoding="utf-8"
        )
        tmp.replace(path)


__all__ = ["DiskCache", "cache_key"]
