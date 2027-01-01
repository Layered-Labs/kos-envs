"""Simple local disk cache for reproducible offline runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class DiskCache:
    def __init__(self, root: Path | str = ".cache/kos_envs") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, namespace: str, key: str, ext: str = "json") -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        ns_dir = self.root / namespace
        ns_dir.mkdir(parents=True, exist_ok=True)
        return ns_dir / f"{digest}.{ext}"

    def get_json(self, namespace: str, key: str) -> Any | None:
        p = self._path(namespace, key, "json")
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    def set_json(self, namespace: str, key: str, value: Any) -> None:
        p = self._path(namespace, key, "json")
        p.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")

    def get_text(self, namespace: str, key: str, ext: str = "xml") -> str | None:
        p = self._path(namespace, key, ext)
        if p.exists():
            return p.read_text(encoding="utf-8")
        return None

    def set_text(self, namespace: str, key: str, text: str, ext: str = "xml") -> None:
        p = self._path(namespace, key, ext)
        p.write_text(text, encoding="utf-8")
